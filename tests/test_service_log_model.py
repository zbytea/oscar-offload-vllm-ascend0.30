"""Regression checks for sampled log accounting; archive #137/#152/#155."""


import pytest

from tools.analyze_service_log import analyze
from tools.whole_run_model import (
    counterfactual, model, previous_projection_backtest, required_fraction,
)


def synthetic_log(tmp_path, name, windows):
    path = tmp_path / f"{name}.log"
    lines = []
    for i, (prompt, drafted, accepted) in enumerate(windows):
        stamp = f"INFO 12-01 10:00:{i*10:02d}"
        generated = accepted + drafted / 3
        lines.append(
            f"{stamp} Engine 000: Avg prompt throughput: {prompt} tokens/s, "
            f"Avg generation throughput: {generated/10} tokens/s, "
            f"Running: {1 if drafted else 0} reqs, Waiting: 0 reqs, NPU KV cache usage: 4.0%, "
            "Prefix cache hit rate: 0.0%")
        if drafted:
            lines.append(
                f"{stamp} SpecDecoding metrics: Mean acceptance length: {3*generated/drafted:.2f}, "
                f"Accepted throughput: {accepted/10} tokens/s, Drafted throughput: {drafted/10} tokens/s, "
                f"Accepted: {accepted} tokens, Drafted: {drafted} tokens, "
                f"Avg Draft acceptance rate: {100*accepted/drafted:.1f}%")
    path.write_text("\n".join(lines) + "\n")
    return analyze(path)


def test_mtp_accounting_and_unequal_windows(tmp_path):
    candidate = synthetic_log(tmp_path, "candidate", [(200, 30, 24), (0, 30, 18), (0, 0, 0)])
    native = synthetic_log(tmp_path, "native", [(200, 24, 15), (0, 0, 0)])
    assert (candidate["groups"]["all"]["samples"], native["groups"]["all"]["samples"]) == (3, 2)
    assert candidate["spans"]["sample_timestamp_span_seconds"] == 20
    assert native["spans"]["sample_timestamp_span_seconds"] == 10
    assert candidate["groups"]["all"]["drafted_tokens_spec_sum"] == 60
    assert native["groups"]["all"]["drafted_tokens_spec_sum"] == 24
    assert candidate["groups"]["all"]["generation_rate_minus_mtp_count"] == 0
    assert candidate["groups"]["after_last_prompt_until_last_active"]["samples"] == 1


def test_two_anchors_do_not_identify_speedup_share(tmp_path):
    candidate = synthetic_log(tmp_path, "candidate", [(200, 30, 24), (0, 30, 18), (0, 0, 0)])
    native = synthetic_log(tmp_path, "native", [(200, 27, 21), (0, 27, 23), (0, 0, 0)])
    result = model(candidate, native)
    assert result["prediction_status"] == "not_supported"
    assert "prefill" in result["prompt_timing_caveat"]
    assert "if_prefill_only_fraction_of_prompt_visible_time_required" not in result
    assert result["conditional_additive_simplex"]["candidate_specific_residual_seconds_range"][0] < 360
    assert required_fraction(840, 480, 2) == pytest.approx(6 / 7)
    assert required_fraction(840, 480, 1.5) > 1
    assert counterfactual(840, 0, 2) == 840
    assert counterfactual(840, 1, 2) == 420
    with pytest.raises(ValueError):
        counterfactual(840, 1.1, 2)


def test_previous_simulator_projection_is_falsified_not_reused_as_a_profile():
    result = previous_projection_backtest(960, 840, 2.0954974660993666)
    assert result["observed_whole_run_speedup"] == pytest.approx(8 / 7)
    assert result["rejected_naive_whole_run_prediction_seconds"] < 480
    assert result["naive_prediction_error_seconds"] > 380
    assert result["conditional_effective_affected_share"] == pytest.approx(0.2391034139)
    assert result["conditional_share_is_measured"] is False
    assert result["transfer_share_to_next_candidate"] is False
