"""Archive #34/#36/#127-129/#142/#153/#155: one-key research routing contracts.

Explicit research config is exercised without enabling the default preset or
claiming any device/graph evidence. Native A/B must share the omitted budget and unchanged native scheduler.
"""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from tools import install_serve, observe_serve
from tools.serving_variants import variant_config
from tools.target_cli import serve_argv


def configured():
    value=json.loads((Path(__file__).resolve().parents[1]/'configs/target.json').read_text())
    # Request windows use the striped reader without physical-page snapshots.
    value.pop("max_num_batched_tokens")
    value.update(use_native_token_budget=True, enable_prefix_caching=False,
                 kv_offload={"enabled": False}, experimental_history_reuse=True,
                 experimental_fast_unpack=True, experimental_mixed_cv=True,
                 experimental_striped_cache=True, experimental_decode_bundle=True,
                 experimental_request_windows=True, experimental_bounded_whole_prefill=True)
    return value


def test_request_windows_reject_physical_page_candidate_in_both_entries(tmp_path):
    raw=configured();before=deepcopy(raw)
    path=tmp_path/'research.json';path.write_text(json.dumps(raw))
    for entry in (install_serve, observe_serve):
        with pytest.raises(ValueError,match='BF16 attention requires physical-page storage'):
            entry.main(['--config',str(path),'--variant','candidate','--plan'])
    argv=serve_argv(variant_config(raw,None))
    assert '--max-num-batched-tokens' not in argv
    assert '--scheduler-cls' not in argv
    assert raw==before


def test_research_roundtrip_clears_every_owned_change_for_native_and_baseline():
    raw=configured()
    with pytest.raises(ValueError, match='offload requires the production physical-page windows'):
        variant_config({**raw, "kv_offload": {"enabled": True}}, None)
    with pytest.raises(ValueError, match='request-window MDL reader is not qualified'):
        variant_config({**raw, "experimental_mdl_decode": True}, None)
    candidate=variant_config(raw,None)
    assert variant_config(candidate,None)==candidate
    for variant in ('native','baseline'):
        restored=variant_config(candidate,variant)
        assert 'max_num_batched_tokens' not in restored
        assert 'history_token_capacity' not in restored and 'scheduler_cls' not in restored
        assert not restored['experimental_request_windows']
        assert not restored['experimental_bounded_whole_prefill']


def test_default_candidate_rejects_request_windows_before_build(monkeypatch, tmp_path):
    raw = configured()
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"]}))
    raw["model"] = str(model)
    path = tmp_path / "explicit-research.json"
    path.write_text(json.dumps(raw))
    before = path.read_bytes()
    logs = tmp_path / "launch"
    monkeypatch.setattr(install_serve, "run_phase", lambda *a, **kw: pytest.fail("unexpected build"))
    with pytest.raises(ValueError, match="BF16 attention requires physical-page storage"):
        install_serve.main(["--config", str(path), "--log-dir", str(logs)])
    status = json.loads((logs / "status.json").read_text())
    assert status["failed_phase"] == "config"
    assert path.read_bytes() == before


def test_legacy_whole_capacity_cannot_reenter_through_research_flags():
    raw=configured()
    raw.update(max_num_batched_tokens=66048, history_token_capacity=16896,
               scheduler_cls="oscar_ascend.integration.bounded_whole_prefill.BoundedWholePromptAsyncScheduler")
    selected=variant_config(raw,None)
    assert 'max_num_batched_tokens' not in selected
    assert 'history_token_capacity' not in selected
    assert 'scheduler_cls' not in selected
    assert not selected['experimental_bounded_whole_prefill']
    assert not selected['experimental_whole_prefill']
    assert selected['experimental_request_windows']
