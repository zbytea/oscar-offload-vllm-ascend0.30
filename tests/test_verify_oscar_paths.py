import json
from types import SimpleNamespace

import pytest

from tools import verify_oscar_paths as probe


def events(hit, ids=(12, 7)):
    empty = {"index": 0, "text": "", "logprobs": None}
    yield 1, b": heartbeat"
    yield 2, b"data: " + json.dumps({"choices": [empty]}).encode()
    choice = dict(empty, finish_reason="length", logprobs={
        "tokens": [f"token_id:{t}" for t in ids],
        "top_logprobs": [{f"token_id:{t}": -0.03, "token_id:101": -5.5} for t in ids],
    })
    yield 31.5, b"data: " + json.dumps({"choices": [choice]}).encode()
    usage = {"prompt_tokens": 5008, "completion_tokens": len(ids)}
    if hit is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": hit}
    yield 60, b"data: " + json.dumps({"usage": usage, "choices": []}).encode()
    yield 61, b"data: [DONE]"


def test_ttft_from_token_ids_not_text_or_metadata():
    row = probe.read_stream(events(4608), 5008)
    assert row["cached"] == 4608 and row["ttft_ms"] == 31.5
    assert row["ids"] == [12, 7] and row["logprobs"][1]["7"] == -0.03


def test_reject_unverified_streams():
    with pytest.raises(ValueError, match="cached_tokens"):
        probe.read_stream(events(None), 5008)
    with pytest.raises(ValueError, match="mismatch"):
        probe.read_stream(events(0), 5009)
    with pytest.raises(ValueError, match="truncated"):
        probe.read_stream(list(events(0))[:-1], 5008)
    with pytest.raises(ValueError, match="token_ids"):
        probe.token_id("not an ID")


def test_compare_through_first_divergence_only():
    a = probe.read_stream(events(0, [12, 7, 6]), 5008)
    b = probe.read_stream(events(4608, [12, 3, 8]), 5008)
    b["logprobs"][0]["12"] = -0.13
    b["logprobs"][2]["101"] = -190.0
    d = probe.differences(a, b)
    assert not d["equal_ids"] and d["first_diff_zero_based"] == 1
    assert d["matched_context_steps"] == 2
    assert d["max_abs_shared_logprob_delta"] == pytest.approx(0.1)
    assert d["mean_top_jaccard"] == pytest.approx((1 + 1/3) / 2)


def test_record_independent_cold_and_warm_trials():
    args = SimpleNamespace(token_ids=None, length=5008, hits=[4608], model="demo",
                           top_k=2, max_tokens=2, repeats=2, prefill_budget=2304, warmup=False)
    seen, queries = {}, []

    def fake_send(args, prompt, salt, limit):
        queries.append((prompt, salt, limit))
        if salt in seen:
            donor = seen[salt]
            assert donor[:-1] == prompt[:4608] and donor[-1] != prompt[4608]
            return probe.read_stream(events(4608), len(prompt))
        seen[salt] = prompt
        return probe.read_stream(events(0), 5008)

    report = probe.record(args, fake_send)
    assert len(seen) == 4
    assert [q[2] for q in queries] == [2, 1, 2, 1, 2, 2]
    assert [r["min_prefill_steps_for_declared_budget"] for r in report["rows"]] == [3, 1, 1, 3]
    assert report["cold_vs_warm"][0]["identical_outputs"] == 2
    assert probe.compare(report, report, 4608, 4608)["count"] == 2
    with pytest.raises(ValueError, match="unpaired"):
        probe.compare(report, {**report, "prompts": []}, 0, 0)
    with pytest.raises(ValueError, match="missing paired"):
        probe.compare(report, report, 0, 2304)
    with pytest.raises(ValueError, match="observed 0"):
        probe.sample(args, queries[0][0], 4608, lambda *_: {"cached": 0})
    with pytest.raises(ValueError, match="stale"):
        probe.sample(args, queries[0][0], 4608, lambda *_: {"cached": 1})


def test_wire_contract(monkeypatch):
    args = SimpleNamespace(model="q", top_k=2, base_url="http://127.0.0.1:8000/v1/", timeout=15)

    def open_request(request, timeout):
        from io import BytesIO
        assert timeout == 15 and request.full_url.endswith("/v1/completions")
        d = json.loads(request.data)
        assert d["temperature"] == 0 and d["logprobs"] == 2
        assert d["return_tokens_as_token_ids"] and d["stream_options"]["include_usage"]
        assert not d.get("echo") and "prompt_logprobs" not in d
        assert d["cache_salt"] == "salt" and not d["add_special_tokens"]
        return BytesIO(b"\n\n".join(line for _, line in events(0)))

    monkeypatch.setattr(probe.urllib.request, "urlopen", open_request)
    assert probe.complete(args, [2] * 5008, "salt", 2)["ids"] == [12, 7]


def test_prompt_validation(tmp_path):
    p = tmp_path / "tokens.json"
    p.write_text("[0, 1]")
    assert probe.prompts(p, 99) == [[0, 1]]
    p.write_text("[[0, 1], [2, 3]]")
    assert probe.prompts(p, 99) == [[0, 1], [2, 3]]
    for invalid in ("[]", "[true]", "[[-1]]", "[[3.0]]", "[[1],[]]"):
        p.write_text(invalid)
        with pytest.raises(ValueError, match="token IDs"):
            probe.prompts(p, 99)


def test_mtp_donor_covers_dropped_full_page():
    args = SimpleNamespace(max_tokens=8, donor_lookahead=2304, prefill_budget=None)
    prompt = list(range(6913))
    seen = []

    def send(args, row, salt, limit):
        seen.append(row)
        return {"cached": 4608 if len(seen) == 2 else 0}

    assert probe.sample(args, prompt, 4608, send)["cached"] == 4608
    assert seen[0][:-1] == prompt[:6912] and seen[0][-1] != prompt[-1]
    assert seen[1] == prompt
    with pytest.raises(ValueError, match="lookahead"):
        probe.sample(args, prompt[:-1], 4608, send)
