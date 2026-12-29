"""v0.30 greedy and random sampling contracts in the MTP path.

Execute the pinned native dispatcher and a single-lane CPU model of its
Triton bodies. Check addresses, outputs and later draft metadata without
claiming NPU execution.
"""
import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from oscar_ascend import plugin
from test_first_draft_padded_native import Common
from test_later_draft_slots import _prepare_status
from test_native_discard_pipeline import _Buffer, _later_drafts, _native
from reference_paths import ASCEND
from test_runtime_native import definitions


ROOT = Path(__file__).resolve().parents[1]
NAME = "rejection_greedy_sample_with_triton"
MODULES = ("vllm_ascend.ops.triton.reject_sample", "vllm_ascend.sample.rejection_sampler")


def _inputs(counts, rejection, mixed=False):
    cu = torch.tensor(counts, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    drafts = torch.arange(sum(counts), dtype=torch.int32) + 10
    targets = drafts.clone()
    offset = 0
    for count in counts:
        if rejection is not None and rejection < count:
            targets[offset + rejection] = 999
        offset += count
    bonus = torch.arange(len(counts), dtype=torch.int32).unsqueeze(1) + 1000
    mask = torch.arange(len(counts)) % 2 == 0 if mixed else None
    return cu, drafts, targets, bonus, mask


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("rejection", [None, 0, 1, 2])
def test_matches_pinned_native_greedy_for_variable_drafts_and_shrink(monkeypatch, greedy, mixed, rejection):
    native = definitions(
        ASCEND + "sample/rejection_sampler.py", "safe_greedy_oracle",
        {"rejection_greedy_sample_pytorch"}, {"torch": torch}, monkeypatch)
    # Reuse one output allocation across B32 -> B12; random rows have data
    # owned by their writer, and must remain byte-for-byte unchanged.
    storage = torch.full((32, 4), -1, dtype=torch.int32)
    for batch in (32, 12):
        counts = ([0, 1, 2, 3] * 8)[:batch]
        cu, drafts, targets, bonus, mask = _inputs(counts, rejection, mixed)
        actual = storage[:batch]
        actual.fill_(-1)
        if mask is not None:
            actual[~mask] = 777
        expected = actual.clone()
        native.rejection_greedy_sample_pytorch(
            expected, cu, drafts, targets, bonus, counts, 3, mask)
        assert greedy(actual, counts, cu, drafts, targets, bonus, mask, 3, batch, 1) is None
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("counts", [[0, 0], [1, 1], [2, 2], [3, 3]])
def test_homogeneous_counts_and_empty_flat_input(monkeypatch, greedy, counts):
    native = definitions(
        ASCEND + "sample/rejection_sampler.py", "safe_greedy_homogeneous",
        {"rejection_greedy_sample_pytorch"}, {"torch": torch}, monkeypatch)
    cu, drafts, targets, bonus, mask = _inputs(counts, None)
    width = max(counts) + 1
    actual = torch.full((len(counts), width), -1, dtype=torch.int32)
    expected = actual.clone()
    native.rejection_greedy_sample_pytorch(expected, cu, drafts, targets, bonus, counts, width - 1, mask)
    greedy(actual, counts, cu, drafts, targets, bonus, mask, width - 1, len(counts), 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("counts", [[0, 0], [3, 1]])
def test_native_dispatch_forwards_tensor_views_and_synthetic_inputs_without_readback(monkeypatch, counts):
    cu, drafts, targets, bonus, mask = _inputs(counts, 0, mixed=True)
    output = torch.full((2, max(counts) + 1), -1, dtype=torch.int32)
    uniform = torch.rand(sum(counts))
    rates = torch.ones(max(counts))
    launches = []

    class Launch:
        def __getitem__(self, grid):
            return lambda *args, **kw: launches.append((grid, args, kw))

    dispatch = definitions(ASCEND + "ops/triton/reject_sample.py", "native_dispatch_no_readback",
                           {NAME}, {"rejection_greedy_sample_triton": Launch()}, monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("host readback or data-dependent output shape")

    with monkeypatch.context() as patch:
        for name in ("cpu", "item", "tolist", "numpy", "__bool__", "nonzero", "masked_select"):
            patch.setattr(torch.Tensor, name, forbidden)
        for name in ("nonzero", "masked_select", "repeat_interleave"):
            patch.setattr(torch, name, forbidden)
        dispatch.rejection_greedy_sample_with_triton(
            output, counts, cu, drafts, targets, bonus, mask, max(counts), 2, 1,
            uniform_probs=uniform, synthetic_conditional_rates=rates, synthetic_mode=True)

    (grid, args, kw), = launches
    assert grid == (2,) and kw == {"SYNTHETIC_MODE": True, "BLOCK_SIZE": 1}
    assert all(actual is expected for actual, expected in zip(
        args[:6], (output, cu, drafts, targets, bonus, mask), strict=True))
    assert args[-2] is uniform and args[-1] is rates


def _source_scalar_kernels():
    """Single-lane CPU address model of unchanged Triton function bodies."""
    class Pointer:
        def __init__(self, name, values, offset=0):
            self.name, self.values, self.offset = name, values, offset
        def __add__(self, value):
            return Pointer(self.name, self.values, self.offset + value)
        def __sub__(self, value):
            return self + (-value)

    class Language:
        constexpr = int
        pid = 0
        @staticmethod
        def arange(start, end):
            assert (start, end) == (0, 1)
            return 0
        range = staticmethod(range)
        @staticmethod
        def where(condition, left, right):
            return left if condition else right
        def program_id(self, axis):
            return self.pid
        def load(self, ptr, mask=True, other=None):
            if not mask:
                assert other is not None, "masked lanes need a defined value"
                return other
            assert 0 <= ptr.offset < len(ptr.values), (ptr.name, ptr.offset)
            value = ptr.values[ptr.offset]
            return value.item() if isinstance(value, torch.Tensor) else value
        @staticmethod
        def store(ptr, value, mask=True):
            if mask:
                assert 0 <= ptr.offset < len(ptr.values), (ptr.name, ptr.offset)
                ptr.values[ptr.offset] = value

    language = Language()
    path = ROOT / (ASCEND + "ops/triton/reject_sample.py")
    names = {"bonus_renew", "rejection_greedy_sample_triton", "rejection_random_sample_kernel",
             "rejection_greedy_sample_spec_len_1_triton"}
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    for node in nodes:
        node.decorator_list = []
    namespace = {"tl": language, "get_element": lambda value, position: value}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), "exec"), namespace)
    return Pointer, language, namespace


@pytest.fixture
def greedy(monkeypatch):
    """Keep the v0.30 launch dispatch, execute one scalar lane per row."""
    pointer, language, kernels = _source_scalar_kernels()

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kw):
                assert kw["BLOCK_SIZE"] == 1
                params = [pointer(f"arg{i}", arg.view(-1)) if torch.is_tensor(arg) else arg
                          for i, arg in enumerate(args)]
                for row in range(grid[0]):
                    language.pid = row
                    kernels[self.name](*params, **kw)
            return launch

    dispatch = definitions(ASCEND + "ops/triton/reject_sample.py", "native_greedy_dispatch", {NAME},
                           {name: Kernel(name) for name in kernels if name.startswith("rejection_greedy_")},
                           monkeypatch)
    return dispatch.rejection_greedy_sample_with_triton


def _run_random_source(pointer, language, namespace, values, greedy_mask=(1, 0)):
    # Original random writer: row 1 rejects its only draft, writing column 0.
    for row in range(2):
        language.pid = row
        namespace["rejection_random_sample_kernel"](
            pointer("out", values), pointer("cu", [3, 4]), pointer("draft", [10, 11, 12, 13]),
            None, pointer("probs", [0.0] * 4 * 64), pointer("bonus", [20, 21]),
            pointer("recovered", [30] * 4), pointer("uniform", [0.5] * 4),
            pointer("greedy", list(greedy_mask)), 3, 64, 64, 2,
            ori_target_probs_ptr=None, synthetic_conditional_rates_ptr=None, NO_ORI_TARGET_PROBS=True,
            NO_DRAFT_PROBS=True, SYNTHETIC_MODE=False, ENTROPY_VERIFY=False, BLOCK_SIZE=1)


def _later_native_status(monkeypatch, sampled):
    native, states, modes = _native(monkeypatch)
    lengths = torch.tensor([104, 102], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 6], dtype=torch.int32)
    positions = torch.tensor([100, 101, 102, 103, 100, 101, 200, 200], dtype=torch.int64)
    batch = SimpleNamespace(num_reqs=2, req_ids=["a", "b"], num_tokens_no_spec=lengths,
                            vocab_size=64)
    requests = {name: SimpleNamespace(get_token_id=lambda pos: 10) for name in batch.req_ids}
    runner = SimpleNamespace(input_batch=batch, dcp_manager=None, actual_seq_lengths_q=[4, 6],
                             discard_request_mask=_Buffer(torch.zeros(2, dtype=torch.bool)),
                             attn_state=states.SpecDecoding, decode_token_per_req=4)
    proposer = SimpleNamespace(runner=runner, pcp_size=1, dcp_size=1, method="mtp",
        arange=torch.arange(8, dtype=torch.int32), token_arange_np=np.arange(8, dtype=np.int32),
        backup_next_token_ids=_Buffer(torch.zeros(2, dtype=torch.int64)), uses_mrope=False,
        has_gdn=True, kernel_block_size=128, max_model_len=262144, use_compress=False,
        slot_mapping_group=[torch.full((8,), -1, dtype=torch.int32) for _ in range(3)],
        seq_lens_group=[torch.zeros(2, dtype=torch.int32) for _ in range(3)],
        query_start_loc_group=[torch.zeros(3, dtype=torch.int32) for _ in range(3)])
    _, counts = native.prepare_next_token_ids_padded(proposer, sampled, requests, batch,
                                                    torch.empty(0, dtype=torch.int64), 0)
    common = Common(query_start_loc=qsl, query_start_loc_cpu=qsl.clone(), seq_lens=lengths.clone(),
        seq_lens_cpu=lengths.clone(), _seq_lens_cpu=lengths.clone(), seq_lens_cpu_upper_bound=lengths,
        num_reqs=2, num_actual_tokens=6, num_input_tokens=6, max_query_len=4,
        num_computed_tokens_cpu=None, _num_computed_tokens_cpu=None,
        block_table_tensor=torch.tensor([[10, 11], [20, 21]], dtype=torch.int32),
        slot_mapping=proposer.slot_mapping_group[0], positions=positions,
        positions_cpu=None, attn_state=states.SpecDecoding, decode_token_per_req=4,
        is_prefilling=torch.zeros(2, dtype=torch.bool), max_seq_len=104)
    spec = SimpleNamespace(cu_num_draft_tokens=torch.tensor([3, 4], dtype=torch.int32))
    prepared, _, anchors, rejected = native.prepare_inputs_padded(proposer, common, spec, counts)
    group = SimpleNamespace(get_metadata_builder=lambda: SimpleNamespace(build_for_drafting=lambda meta, index: meta))
    with _later_drafts(native, proposer, prepared, rejected) as previous:
        updated, _ = native.attn_update_stack_num_spec_norm(
            proposer, 1, previous, 2, 6, positions[anchors], modes.NONE, attn_group=group)
        assert torch.equal(updated.seq_lens, lengths - rejected + 1)
    status = [_prepare_status(int(updated.slot_mapping[row]), int(updated.seq_lens[row]),
                              updated.block_table_tensor[row].tolist()) for row in range(2)]
    return counts.tolist(), rejected.tolist(), anchors.tolist(), status


def test_native_mixed_greedy_random_writers_keep_anchors_in_bounds(monkeypatch, greedy):
    pointer, language, namespace = _source_scalar_kernels()
    actual = torch.full((2, 4), -1, dtype=torch.int32)
    ids = torch.tensor([10, 11, 12, 13], dtype=torch.int32)
    greedy(actual, [3, 1], torch.tensor([3, 4]), ids, ids,
           torch.tensor([[20], [21]]), torch.tensor([True, False]), 3, 2, 1)
    assert actual.tolist() == [[10, 11, 12, 20], [-1, -1, -1, -1]]
    _run_random_source(pointer, language, namespace, actual.view(-1))
    assert actual.tolist() == [[10, 11, 12, 20], [30, -1, -1, -1]]
    assert _later_native_status(monkeypatch, actual) == (
        [4, 1], [0, 1], [3, 4], [0, 0])


def test_native_random_first_row_masks_previous_cumulative_read():
    pointer, language, namespace = _source_scalar_kernels()
    output = [-1] * 8
    _run_random_source(pointer, language, namespace, output, greedy_mask=(0, 0))
    assert output == [30, -1, -1, -1, 30, -1, -1, -1]


@pytest.mark.parametrize("deferred", [False, True])
def test_plugin_keeps_both_v030_native_aliases_and_outer_sampler(monkeypatch, deferred):
    native = definitions(ASCEND + "ops/triton/reject_sample.py", MODULES[0], {NAME}, {}, monkeypatch)
    sampler = definitions(ASCEND + "sample/rejection_sampler.py", MODULES[1],
                          {"rejection_sample"}, {}, monkeypatch)
    writer = native.rejection_greedy_sample_with_triton
    outer = sampler.rejection_sample
    sampler.rejection_greedy_sample_with_triton = writer
    monkeypatch.setenv("OSCAR_ENABLED", "1")
    plugin.unregister()
    try:
        if deferred:
            for name in MODULES:
                monkeypatch.delitem(sys.modules, name)
        plugin.register()
        if deferred:
            for module in (native, sampler):
                monkeypatch.setitem(sys.modules, module.__name__, module)
                plugin._apply_callback(plugin._callbacks[module.__name__], module)
        assert native.rejection_greedy_sample_with_triton is writer
        assert sampler.rejection_greedy_sample_with_triton is writer
        assert sampler.rejection_sample is outer
        assert not any(p.owner in (native, sampler) for p in plugin._patches)
    finally:
        plugin.unregister()
    assert sampler.rejection_sample is outer


@pytest.mark.parametrize("passive", [False, True])
def test_disabled_or_passive_native_service_does_not_patch_sampling(monkeypatch, passive):
    modules = [ModuleType(name) for name in MODULES]
    native = lambda: None
    for module in modules:
        setattr(module, NAME, native)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    modules[1].rejection_sample = native
    monkeypatch.setenv("OSCAR_ENABLED", "0")
    monkeypatch.setenv("OSCAR_PASSIVE_TIMING_CONTROL", "/tmp/greedy-sampling-passive-test.json")
    plugin.unregister()
    try:
        if passive:
            plugin.register_passive_observer()
        else:
            plugin.register()
        assert all(getattr(module, NAME) is native for module in modules)
        assert modules[1].rejection_sample is native
    finally:
        plugin.unregister()


def test_native_without_triton_needs_no_triton_seams(monkeypatch):
    module = ModuleType(MODULES[1])
    module.HAS_TRITON = False
    native = lambda *args, **kwargs: "native PyTorch sampling"
    module.rejection_sample = native
    monkeypatch.setenv("OSCAR_ENABLED", "1")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    plugin.unregister()
    try:
        plugin.register()
        assert module.rejection_sample is native
        assert not hasattr(module, NAME)
        assert not any(patch.owner is module for patch in plugin._patches)
    finally:
        plugin.unregister()


def test_triton_enabled_missing_greedy_seam_fails_closed(monkeypatch):
    module = ModuleType(MODULES[1])
    module.HAS_TRITON = True
    module.rejection_sample = lambda *args, **kwargs: None
    monkeypatch.setenv("OSCAR_ENABLED", "1")
    plugin.unregister()
    try:
        with pytest.raises(plugin.OscarHookConflictError, match=NAME):
            plugin._apply_callback(plugin._callbacks[module.__name__], module)
    finally:
        plugin.unregister()
