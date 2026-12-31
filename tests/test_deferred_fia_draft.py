"""v0.30 MTP metadata is built for all rounds before the first forward."""
from dataclasses import replace
from types import MethodType, SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration import draft_discard as draft
from oscar_ascend.integration.mixed_attention import compact, dispatch
from oscar_ascend.integration.runtime_api import OscarReadinessError
from reference_paths import ASCEND, VLLM
from test_first_draft_current_only import builder as make_builder
from test_mixed_length import metadata
from test_runtime_native import definitions


def _case(monkeypatch, flags, *, graph=False, asynchronous=True, incomplete=False):
    # The v0.30 accessor synchronizes the D2H copy and returns counts in
    # runner order, independent of the scheduler dictionary's order.
    api = definitions(VLLM + "v1/worker/gpu_model_runner.py", "deferred_counts", set(), {},
                      monkeypatch, methods=[("GPUModelRunner", "_get_valid_sampled_token_count")])
    select = definitions(ASCEND + "attention/utils.py", "deferred_select", {"_select_seq_lens"},
                         {"CrossAttentionSpec": type("CrossAttentionSpec", (), {})}, monkeypatch)
    waits = []
    ids = ["b", "prefill", "a"]
    batch = NS(num_reqs=3, req_ids=ids, prev_sampled_token_ids=torch.zeros(2 if incomplete else 3, 1))
    runner = NS(input_batch=batch, discard_request_mask=NS(gpu=torch.tensor([False, True, False])),
                valid_sampled_token_count_cpu=torch.tensor([2, 0, 1, 99], dtype=torch.int64),
                valid_sampled_token_count_event=NS(synchronize=lambda: waits.append(1)) if asynchronous else None)
    runner._get_valid_sampled_token_count = MethodType(api._get_valid_sampled_token_count, runner)
    proposer = NS(runner=runner, method="mtp", max_model_len=256, use_cuda_graph=graph)
    scheduled = NS(scheduled_spec_decode_tokens={"a": [4], "b": [1, 2, 3]})
    base = torch.tensor([128, 23, 256], dtype=torch.int32)
    first = NS(seq_lens=base, query_start_loc=torch.tensor([0, 4, 14, 16], dtype=torch.int32))
    rejected = torch.tensor([2, 0, 1], dtype=torch.int32)
    scope = draft.native_draft_scope(proposer, common=first, rejected_tokens=rejected,
                                     native_corrects_lengths=True, scheduler_output=scheduled,
                                     native_only=all(flags))
    builder = make_builder(monkeypatch)
    builder._mixed = True
    builder._provider = NS(mixed_batch=batch, mixed_routes=dict(zip(ids, flags)))
    template, oscar = metadata(monkeypatch, [1, 2, 3], draft=1)

    # Execute the release's builder with a host-only query_start_loc copy.
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda t: t)
    build_api = definitions(ASCEND + "attention/attention_v1.py", "deferred_build", set(),
                            vars(select), monkeypatch, methods=[("AscendAttentionMetadataBuilder", "build")])
    native = NS(pcp_enabled=False, device="cpu", kv_cache_spec=None, speculative_config=None,
                vllm_config=NS(model_config=NS()), model_config=NS(runner_type="generate"),
                _split_decodes_and_prefills=lambda _: (3, 0, 3, 0), _build_backend_metadata=lambda *a, **kw: {},
                metadata_cls=type(template), attn_mask_builder=NS(get_attention_mask=lambda *_: None))
    builder._native = NS(build_for_drafting=lambda cm, i: build_api.build(native, 0, cm, fast_build=True))

    def build(index):
        mirror = (base + index - 1) % 256 + 1
        correct = (base + index - rejected - 1) % 256 + 1
        common = NS(num_reqs=3, num_actual_tokens=3, max_query_len=1, num_input_tokens=16,
                    query_start_loc_cpu=oscar.query_start_loc, query_start_loc=oscar.query_start_loc,
                    block_table_tensor=oscar.block_tables, slot_mapping=oscar.slot_mapping, causal=True,
                    attn_state=template.attn_state,
                    _seq_lens_cpu=mirror, seq_lens_cpu=None, seq_lens=correct)
        native, actual = builder._native_metadata(common, draft_index=index)
        assert tuple(actual) == flags
        if not all(flags):
            compact(native, replace(oscar, draft_index=index, seq_lens=correct), flags)
        return native, mirror, correct

    return scope, build, waits


@pytest.mark.parametrize("flags", [(True, True, True), (True, False, True), (False, True, True)])
@pytest.mark.parametrize("incomplete", [False, True])
def test_wait_after_first_draft_and_reuse_counts(monkeypatch, flags, incomplete):
    scope, build, waits = _case(monkeypatch, flags, incomplete=incomplete)
    with scope:
        rounds = [build(i) for i in (1, 2)]
        # Only a complete count buffer can be consumed lazily. An incomplete
        # copy keeps v0.30's immediate device length selection.
        assert waits == ([1] if incomplete else [])
        assert all(hasattr(item[0], "_oscar_pending_fia") != incomplete for item in rounds)
        for native, mirror, correct in rounds:
            original = mirror.clone()
            assert not torch.equal(mirror, correct)
            rows = [i for i, f in enumerate(flags) if f]

            def short(layer, q, k, v, aliases, part, output):
                assert waits == [1]
                assert part.seq_lens_list == correct[rows].tolist()
                for field in (part.seq_lens, part.seq_lens_cpu, part.seq_lens_gpu):
                    assert torch.equal(field, correct[rows])
                return output.fill_(2)

            def long(layer, q, k, v, aliases, part, output):
                assert torch.equal(part.seq_lens, correct[[i for i in range(3) if i not in rows]])
                return output.fill_(3)

            impl = NS(native_impl=NS(use_bnsd_kv_cache=False, forward=short), forward=long)
            q = torch.ones((3, 1))
            for _ in range(2):  # A second layer cannot apply the same rejection twice.
                dispatch(impl, NS(native_kv=()), None, q, q, q, (), native, torch.empty_like(q))
                assert native.seq_lens_list == correct.tolist()
                assert torch.equal(native.seq_lens_cpu, correct)
                assert torch.equal(mirror, original)
                assert native.seq_lens_gpu is correct
        assert waits == [1]


@pytest.mark.parametrize("graph,asynchronous", [(True, True), (False, False)])
def test_graph_and_no_event_keep_immediate_length_correction(monkeypatch, graph, asynchronous):
    scope, build, waits = _case(monkeypatch, (True, True, True), graph=graph, asynchronous=asynchronous)
    with scope:
        for i in (1, 2):
            native, _, correct = build(i)
            assert native.seq_lens_list == correct.tolist()
            assert not hasattr(native, "_oscar_pending_fia")
        assert waits == ([1] if asynchronous else [])


def test_deferred_counts_never_convert_device_lengths(monkeypatch):
    scope, build, waits = _case(monkeypatch, (True, True, True))
    with scope:
        native, _, _ = build(1)
        native.seq_lens = torch.empty(3, device="meta")
        with pytest.raises(OscarReadinessError, match="CPU length mirror"):
            draft.finish_native_draft_metadata(native)
        assert waits == []


def test_deferred_count_cannot_read_another_proposal(monkeypatch):
    scope, build, waits = _case(monkeypatch, (True, True, True))
    with scope:
        native, _, _ = build(1)
    with pytest.raises(OscarReadinessError, match="escaped"):
        draft.finish_native_draft_metadata(native)
    assert waits == []


@pytest.mark.parametrize("padded", [False, True])
def test_all_native_scope_does_not_prepare_oscar_device_slots(monkeypatch, padded):
    base = torch.tensor([128, 256], dtype=torch.int32)
    common = NS(seq_lens=base, query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32))
    rejected = torch.tensor([2, 0], dtype=torch.int32) if padded else None
    runner = NS(input_batch=NS(num_reqs=2), discard_request_mask=NS(gpu=torch.tensor([False, True])))
    proposer = NS(runner=runner, slot_mapping_group=[torch.zeros(2, dtype=torch.int32) for _ in range(2)])
    common.slot_mapping = proposer.slot_mapping_group[1]

    def forbidden(*args, **kwargs):
        pytest.fail("all-native MTP should not compute OSCAR acceptance endpoints")

    for obj, name in ((torch, "zeros_like"), (torch.Tensor, "to"), (torch.Tensor, "__sub__")):
        monkeypatch.setattr(obj, name, forbidden)
    with draft.native_draft_scope(proposer, common=common, rejected_tokens=rejected, native_only=True):
        with pytest.raises(OscarReadinessError, match="all-native"):
            draft.later_draft_slot_copy(common, draft_index=1)
