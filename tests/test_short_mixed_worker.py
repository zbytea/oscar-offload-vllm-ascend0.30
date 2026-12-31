"""Worker order, MTP scope and rank-local evidence in v0.30 mixed mode."""
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend import plugin
from oscar_ascend.integration import compact_later_mtp as compact
from oscar_ascend.integration import draft_discard, mixed_attention
from oscar_ascend.integration.mixed_length import log_worker_config, prepare_worker
from test_compact_later_mtp import FLAGS, _routed_metadata, _small_public_case


def test_step_routes_follow_live_ids_and_reused_request_names(monkeypatch):
    monkeypatch.setattr(mixed_attention, "is_native_dummy_run", lambda: False)
    batch = NS(req_ids=["a", "b"], num_reqs=2, block_table=NS(block_tables=[]))
    runner = NS(input_batch=batch, discard_request_mask=NS(gpu=torch.zeros(2, dtype=torch.bool)))
    provider = NS(mixed_routes={}, mixed_length=True, mixed_length_threshold=16384)
    output = NS(finished_req_ids=set(), scheduled_cached_reqs=NS(req_ids=[], new_block_ids=[]),
                scheduled_new_reqs=[NS(req_id=rid, prompt_len=10500) for rid in batch.req_ids],
                scheduled_spec_decode_tokens={}, new_block_ids_to_zero=[1])
    common = NS(num_reqs=2, query_start_loc=torch.tensor([0, 4, 8]), seq_lens=torch.tensor([10, 12]))
    rejected = torch.tensor([1, 2])

    class Proposer:
        method = "mtp"

        def _propose(self, num_speculative_tokens, common_attn_metadata, num_rejected_tokens_gpu, scheduler_output):
            return draft_discard._scope.get()

        def dummy_run(self):
            return draft_discard._scope.get()

    proposer = Proposer()
    proposer.runner = runner
    plugin._patch_mtp_proposer(NS(AscendSpecDecodeBaseProposer=Proposer))
    try:
        def propose(native):
            scope = proposer._propose(3, common, rejected, scheduler_output=output)
            assert scope.native_only is native
            assert (scope.accepted_end is None) is native
            assert (scope.invalid_counts is None) is native
            assert draft_discard._scope.get() is None

        prepare_worker(runner, provider, output)
        assert runner._oscar_native_zero == ()
        propose(False)  # No target order established yet.
        selected = mixed_attention.route(provider, common)
        assert selected == ("native", (True, True))
        assert mixed_attention.route(provider, common) is selected
        propose(True)
        assert not proposer.dummy_run().native_only
        batch.req_ids.reverse()
        propose(False)
        reordered = mixed_attention.route(provider, common)
        assert reordered == selected and reordered is not selected
        propose(True)

        # Recycle the same ID at the threshold. The batch order is unchanged.
        output.finished_req_ids = {"a"}
        output.scheduled_new_reqs = [NS(req_id="a", prompt_len=16384)]
        output.scheduled_cached_reqs = NS(req_ids=["b"], new_block_ids=[None])
        prepare_worker(runner, provider, output)
        assert mixed_attention.route(provider, common) == ("mixed", (True, False))
        propose(False)
        batch.req_ids.reverse()
        assert mixed_attention.route(provider, common) == ("mixed", (False, True))
        propose(False)
    finally:
        plugin.unregister()


@pytest.mark.parametrize("tp_rank", [0, 2])
@pytest.mark.parametrize("route", ["mixed", "native"])
def test_eager_mtp_compaction_report_follows_actual_forward(monkeypatch, capsys, tp_rank, route):
    model, ctx, values, _, _ = _small_public_case(monkeypatch, 128, 32)
    flags = (True, route == "native") * 16
    ctx.attn_metadata = {"mtp": _routed_metadata(monkeypatch, ctx.attn_metadata["mtp"], flags)}
    provider = NS(config={"experimental_compact_all_later_mtp": True}, mixed_length=True)
    log_worker_config(NS(tp_rank=tp_rank), provider)
    monkeypatch.setattr(compact, "_native_facts", lambda: (FLAGS, (1, 1, 4)))

    def forward(model, **kwargs):
        return kwargs["hidden_states"]

    def fail(model, **kwargs):
        raise RuntimeError("failed before completing forward")

    with pytest.raises(RuntimeError, match="failed before"):
        compact.compact_later_mtp_call(fail, model, (), values, provider)
    assert "MTP_COMPACT" not in capsys.readouterr().out
    for _ in range(2):
        for lora in (object(), None):
            model.vllm_config.lora_config = lora
            result = compact.compact_later_mtp_call(forward, model, (), values, provider)
            assert result.shape[0] == (128 if lora else 32)
            assert ctx.num_tokens == 128
    logs = capsys.readouterr().out
    if tp_rank:
        assert not logs
    else:
        assert logs.count(f"MTP_COMPACT route={route} result=applied") == 1
        assert logs.count(f"MTP_COMPACT route={route} result=kept_padded") == 1
        assert "input_rows=128 live_rows=32" in logs and "reason=" in logs
