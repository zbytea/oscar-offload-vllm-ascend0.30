"""Host execution of the v0.30.0 runner, metadata and sampling interfaces."""
from abc import ABC, abstractmethod
import copy
from enum import Enum
import functools
import inspect
from types import MethodType, SimpleNamespace as NS
from typing import ClassVar, Generic, TypeVar

import numpy as np
import pytest
import torch

from oscar_ascend import plugin
from oscar_ascend.integration import draft_discard
from oscar_ascend.integration.greedy_sampling import rejection_greedy_sample_with_triton
from reference_paths import ASCEND, VLLM
from test_first_draft_current_only import AscendAttentionState, common as prefill_common, config
from test_greedy_sampling import _inputs
from test_mtp_logical_slots import _case, _later_common
from test_plugin import Provider, runner_module
from test_prefill_state_contract_hooks import Descriptor, Mode, _invoke, _runner
from test_runtime_native import definitions, load_our_module


@pytest.fixture(autouse=True)
def isolated_hooks(monkeypatch):
    monkeypatch.setattr(plugin, "_patches", [])


@pytest.mark.parametrize("mode", ["align", "none"])
def test_release_native_graph_and_cache_hooks(monkeypatch, mode):
    from oscar_ascend.integration import cache_release
    targets = [("NPUModelRunner", "_determine_batch_execution_and_padding"),
               ("NPUModelRunner", "_reshape_kv_cache_tensors")]
    native = definitions(ASCEND + "worker/model_runner_v1.py", "v030_native_runner", set(),
                         {"np": NS(all=lambda values: bool(values.all())),
                          "is_pd_decode_recompute_scheduler_enabled": lambda _: False,
                          "CUDAGraphMode": Mode, "BatchDescriptor": Descriptor,
                          "enable_sp": lambda _: False}, monkeypatch, methods=targets)
    module = runner_module()
    cls = module.NPUModelRunner
    cls._determine_batch_execution_and_padding = native._determine_batch_execution_and_padding

    @functools.wraps(native._reshape_kv_cache_tensors)
    def reshape(self, kv_cache_config, kv_cache_raw_tensors, kernel_block_sizes=None):
        assert not self.hybrid_with_attn_and_mamba
        return (kv_cache_raw_tensors, kernel_block_sizes)

    cls._reshape_kv_cache_tensors = reshape
    calls = []
    cls._update_states = lambda runner, step: calls.append(("update", step))
    provider = Provider()
    def prepare_copies(runner, step):
        calls.append(("copy", step))
        return NS(kv_cache_block_copies=[])
    monkeypatch.setattr(cache_release, "prepare_cache_block_copies", prepare_copies)
    def allocate(runner, config, owner):
        assert owner is provider
        return "release", config
    monkeypatch.setattr(cache_release, "allocate_release_cache", allocate)
    monkeypatch.setattr(plugin, "require_runtime", lambda: provider)
    plugin._patch_runner(module)
    runner, _ = _runner(cls, prefix=mode == "align", mode=mode)
    runner.vllm_config.kv_transfer_config = None
    runner.use_dcp = False
    runner.hybrid_with_attn_and_mamba = True
    assert cls._determine_batch_execution_and_padding is native._determine_batch_execution_and_padding
    assert _invoke(runner)[0] is Mode.NONE
    assert _invoke(runner, force_uniform_decode=True)[0] is Mode.FULL
    runner.input_batch.num_computed_tokens_cpu[0] = 32768
    assert _invoke(runner)[0] is Mode.FULL
    cache_plan = NS(kv_cache_groups=[NS(kv_cache_spec=NS(mamba_cache_mode=mode))])
    assert runner._allocate_kv_cache_tensors(cache_plan) == ("release", cache_plan)
    assert runner._reshape_kv_cache_tensors(cache_plan, "raw", kernel_block_sizes=[128]) == {"oscar": ("raw", [128])}
    assert runner.hybrid_with_attn_and_mamba
    step = NS(kv_cache_block_copies=[(2, 3)])
    runner._update_states(step)
    assert calls[0] == ("copy", step)
    assert calls[1][0] == "update" and not calls[1][1].kv_cache_block_copies


def test_release_gdn_keeps_native_stable_sort(monkeypatch):
    module = definitions(ASCEND + "ops/gdn_attn_builder.py", "v030_native_gdn",
                         {"_stable_argsort_for_npu"}, {"torch": torch}, monkeypatch)
    module.AscendGDNAttentionMetadataBuilder = type("Builder", (), {})
    original = module._stable_argsort_for_npu
    plugin._patch_gdn_prefill_classification(module)
    assert original is module._stable_argsort_for_npu
    assert original(torch.tensor([True, False, False, True])).tolist() == [1, 2, 0, 3]


@pytest.mark.parametrize("mode", ["align", "none"])
def test_release_mixed_gdn_state_comes_from_committed_page(monkeypatch, mode):
    utils = definitions(VLLM + "v1/attention/backends/utils.py",
                        "v030_native_mamba_table", {"mamba_get_block_table_tensor"},
                        {"torch": torch, "MambaSpec": NS}, monkeypatch)
    builder_type = "AscendGDNAttentionMetadataBuilder"
    methods = [(builder_type, name) for name in
               ("build", "_copy_sequence_indices_to_device", "_build_prefill_has_initial_state")]
    native = definitions(ASCEND + "ops/gdn_attn_builder.py", "v030_native_gdn_mixed",
                         {"_stable_argsort_for_npu", "_treat_single_token_prefills_with_state_as_decodes"},
                         {"torch": torch, "GDNAttentionMetadata": NS,
                          "mamba_get_block_table_tensor": utils.mamba_get_block_table_tensor},
                         monkeypatch, methods=methods)
    offsets = torch.tensor([0, 4, 8], dtype=torch.int32)
    lens = torch.tensor([2048, 2052], dtype=torch.int32)
    table = torch.arange(12).view(2, 6)
    common = NS(num_reqs=2, num_actual_tokens=8, is_prefilling=torch.tensor([True, False]),
                query_start_loc=offsets, query_start_loc_cpu=offsets, seq_lens=lens,
                seq_lens_cpu_upper_bound=lens, block_table_tensor=table,
                compute_num_computed_tokens=lambda: lens - 4)
    builder = NS(use_spec_decode=True, use_full_cuda_graph=False, _USE_COMMON_KERNEL_METADATA=False,
                 num_spec=3, vllm_config=NS(cache_config=NS(mamba_cache_mode=mode)),
                 kv_cache_spec=NS(block_size=1536, num_speculative_blocks=3))
    for name in ("spec_sequence_masks", "spec_sequence_masks_cpu"):
        setattr(builder, name, torch.empty(2, dtype=torch.bool))
    for name in ("spec_sequence_indices", "spec_sequence_indices_cpu",
                 "non_spec_sequence_indices", "non_spec_sequence_indices_cpu"):
        setattr(builder, name, torch.empty(2, dtype=torch.int64))
    for _, name in methods[1:]:
        setattr(builder, name, MethodType(getattr(native, name), builder))
    for name in ("_attach_non_spec_prefill_metadata", "_attach_spec_decode_metadata",
                 "_attach_non_spec_decode_metadata"):
        setattr(builder, name, lambda *args: None)
    accepted = torch.tensor([1, 2], dtype=torch.int32)
    result = native.build(builder, 0, common, num_accepted_tokens=accepted,
                          num_decode_draft_tokens_cpu=torch.tensor([-1, 3]))
    base = 1 if mode == "align" else 0
    assert (result.num_prefills, result.num_prefill_tokens, result.num_spec_decodes) == (1, 4, 1)
    assert result.prefill_state_indices.tolist() == [base]    # committed column
    assert result.prefill_has_initial_state.tolist() == [True]
    assert result.spec_state_indices_tensor.tolist() == table[1:2, base:base + 4].tolist()
    assert result.num_accepted_tokens.tolist() == [2] and accepted.tolist() == [1, 2]


@pytest.mark.parametrize("mixed", [False, True])
def test_release_sampling_delegates_and_matches_perf(monkeypatch, mixed):
    native = definitions(ASCEND + "ops/triton/reject_sample.py", "vllm_ascend.ops.triton.reject_sample",
                         {"rejection_greedy_sample_with_triton"}, {}, monkeypatch)
    sampler = definitions(ASCEND + "sample/rejection_sampler.py", "vllm_ascend.sample.rejection_sampler",
                          {"rejection_sample", "rejection_greedy_sample_pytorch"}, {"torch": torch}, monkeypatch)
    writer = native.rejection_greedy_sample_with_triton
    sampler.rejection_greedy_sample_with_triton = writer
    outer = sampler.rejection_sample
    monkeypatch.setenv("OSCAR_ENABLED", "1")
    for module in (native, sampler):
        plugin._patch_native_greedy_sampling(module)
        assert module.rejection_greedy_sample_with_triton is writer
    assert sampler.rejection_sample is outer
    assert "target_logits" in inspect.signature(outer).parameters
    counts = [0, 1, 3, 2]
    cu, drafts, targets, bonus, mask = _inputs(counts, rejection=1, mixed=mixed)
    expected = torch.full((4, 4), -1, dtype=torch.int32)
    if mask is not None:
        expected[~mask] = 99
    actual = expected.clone()
    rejection_greedy_sample_with_triton(expected, counts, cu, drafts, targets, bonus, mask, 3, 4, 1)
    sampler.rejection_greedy_sample_pytorch(actual, cu, drafts, targets, bonus, counts, 3, mask)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("positional", [False, True])
def test_release_proposer_keeps_corrected_lengths_and_logical_slots(monkeypatch, positional):
    native = definitions(ASCEND + "spec_decode/llm_base_proposer.py", "v030_proposer", set(),
                         {}, monkeypatch, methods=[("AscendSpecDecodeBaseProposer", "_propose")])
    class Proposer:
        @functools.wraps(native._propose)
        def _propose(self, *args, **kwargs):
            later = _later_common(self, common)
            # v0.30 excludes three rejected tokens before advancing draft 1.
            later.seq_lens[0] = 126
            slots = draft_discard.later_draft_slot_copy(later, draft_index=1)
            lengths = draft_discard.later_draft_lengths_copy(later, slots, draft_index=1)
            return slots.tolist(), lengths.tolist()

        def dummy_run(self):
            pass
    base, common = _case()
    proposer = Proposer()
    proposer.__dict__.update(vars(base))
    plugin._patch_mtp_proposer(NS(AscendSpecDecodeBaseProposer=Proposer))
    arguments = dict.fromkeys(list(inspect.signature(native._propose).parameters)[1:])
    arguments.update(num_speculative_tokens=3, common_attn_metadata=common,
                     num_rejected_tokens_gpu=torch.tensor([3], dtype=torch.int32))
    result = proposer._propose(*arguments.values()) if positional else proposer._propose(**arguments)
    assert result == ([10 * 128 + 125, -1, -1, -1], [126])


@pytest.mark.parametrize("async_counts", [False, True])
def test_native_fia_uses_accepted_lengths_across_page_and_model_limits(monkeypatch, async_counts):
    runner_api = definitions(VLLM + "v1/worker/gpu_model_runner.py", "runner_counts", set(), {},
                             monkeypatch, methods=[("GPUModelRunner", "_get_valid_sampled_token_count")])
    select = definitions(ASCEND + "attention/utils.py", "native_select_lengths", {"_select_seq_lens"},
                         {"CrossAttentionSpec": type("CrossAttentionSpec", (), {})}, monkeypatch)
    waits = []
    runner = NS(input_batch=NS(num_reqs=3, req_ids=["b", "prefill", "a"],
                               prev_sampled_token_ids=torch.zeros(3, 1)),
                discard_request_mask=NS(gpu=torch.tensor([False, True, False])),
                valid_sampled_token_count_cpu=torch.tensor([2, 0, 1, 99], dtype=torch.int64),
                valid_sampled_token_count_event=NS(synchronize=lambda: waits.append(1)) if async_counts else None)
    runner._get_valid_sampled_token_count = MethodType(runner_api._get_valid_sampled_token_count, runner)
    proposer = NS(runner=runner, max_model_len=256)
    scheduled = NS(scheduled_spec_decode_tokens={"a": [4], "b": [1, 2, 3]})
    # Input order differs from the scheduler dictionary. The middle row is
    # discarded prefill, with no speculative tokens. Row a wraps at draft 2.
    base = torch.tensor([128, 23, 256], dtype=torch.int32)
    common = NS(seq_lens=base, query_start_loc=torch.tensor([0, 4, 14, 16], dtype=torch.int32))
    rejected = torch.tensor([2, 0, 1], dtype=torch.int32)
    with draft_discard.native_draft_scope(proposer, common=common, rejected_tokens=rejected,
                                          native_corrects_lengths=True, scheduler_output=scheduled):
        assert draft_discard.native_fia_draft_view(common, 0) is common
        assert waits == []
        for index, expected in [(1, [127, 24, 256]), (2, [128, 25, 1])]:
            optimistic = (base + index - 1) % 256 + 1
            later = NS(num_reqs=3, _seq_lens_cpu=optimistic, seq_lens_cpu=None if async_counts else optimistic,
                       seq_lens=torch.tensor(expected, dtype=torch.int32))
            view = draft_discard.native_fia_draft_view(later, index)
            actual = select._select_seq_lens(view, None, None, NS(model_config=NS()))
            assert actual.tolist() == expected
            assert torch.equal(later._seq_lens_cpu, (base + index - 1) % 256 + 1)
            assert view.seq_lens is later.seq_lens
    assert waits == ([1] if async_counts else [])
    assert draft_discard.native_fia_draft_view(later, 1) is later


def test_release_builder_main_draft_capture_and_virtual_block_boundary(monkeypatch):
    definitions(VLLM + "v1/attention/backend.py", "vllm.v1.attention.backend",
                {"AttentionType", "MultipleOf", "AttentionBackend", "AttentionCGSupport", "AttentionMetadataBuilder"},
                {"ABC": ABC, "abstractmethod": abstractmethod, "Enum": Enum, "Generic": Generic,
                 "M": TypeVar("M"), "ClassVar": ClassVar, "torch": torch}, monkeypatch)
    native_layout = definitions(VLLM + "v1/kv_cache_layout.py", "vllm.v1.kv_cache_layout",
                                {"KVCacheLayout"}, {"Enum": Enum}, monkeypatch)
    backend = load_our_module("oscar_ascend.integration.backend", monkeypatch)
    monkeypatch.setattr(backend, "require_runtime", lambda: NS(config={"experimental_current_only": True}))
    assert backend.OscarAttentionBackend.supported_kv_cache_layouts() == (
        native_layout.KVCacheLayout.LBNHC, native_layout.KVCacheLayout.LBHNC)
    builder = backend.OscarMetadataBuilder(object(), ["mtp"], config(), "cpu")
    builder.set_kernel_block_size(128)
    native = definitions(ASCEND + "spec_decode/llm_base_proposer.py", "v030_native_mtp", set(),
                         {"copy": copy, "torch": torch, "CUDAGraphMode": Mode, "PADDING_SLOT_ID": -1,
                          "AscendAttentionState": AscendAttentionState}, monkeypatch,
                         methods=[("AscendSpecDecodeBaseProposer", name) for name in
                                  ("build_draft_attn_metadata", "attn_update_stack_num_spec_norm",
                                   "_common_attn_metadata_for_draft_group", "shallow_copy_metadata")])
    proposer, base = _case()
    group = NS(layer_names=["mtp"], get_metadata_builder=lambda: builder)
    proposer.draft_attn_groups = [group]
    proposer._get_primary_draft_attn_group = lambda: group
    proposer.runner.get_model = lambda: object()
    proposer.token_arange_np = np.arange(4, dtype=np.int32)
    proposer.sliding_window = None
    for name in ("shallow_copy_metadata", "_common_attn_metadata_for_draft_group"):
        setattr(proposer, name, MethodType(getattr(native, name), proposer))
    prefill = prefill_common()
    assert not builder.build(0, prefill).is_draft
    by_layer, first = native.build_draft_attn_metadata(proposer, prefill, 11, 11)
    assert first is by_layer[0]["mtp"]
    assert first.is_draft and first.first_draft_current_only and first.current_only_plan.fresh_tokens == 7
    positions = torch.full((3, 1), 144, dtype=torch.int64)  # mRoPE deliberately differs from KV
    with draft_discard.native_draft_scope(proposer, common=base, rejected_tokens=torch.tensor([1]),
                                          native_corrects_lengths=True):
        previous = copy.copy(base)
        previous.seq_lens = base.seq_lens - 1
        for i in (1, 2):
            previous, metadata = native.attn_update_stack_num_spec_norm(
                proposer, i, previous, 1, 1, positions, Mode.NONE, attn_group=group)
            ordinal = 126 + i
            assert metadata.slot_mapping[0].item() == base.block_table_tensor[0, ordinal // 128] * 128 + ordinal % 128
            assert metadata.seq_lens.tolist() == [ordinal + 1]
            assert metadata.is_draft and metadata.draft_index == i
    captured = builder.build_for_cudagraph_capture(base)
    assert captured.capture_origin and captured.slot_mapping.data_ptr() == base.slot_mapping.data_ptr()
    assert captured.slot_mapping.tolist() == [-1] * 4
