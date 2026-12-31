"""Exercise asynchronous V4 guard routing, diagnostic priority and old extensions."""
from types import SimpleNamespace

import pytest
import torch

from oscar_ascend.integration import flight_recorder, guard_diag
from oscar_ascend.integration.runtime_api import OscarReadinessError


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(guard_diag, "_ENABLED", None)
    monkeypatch.delenv("OSCAR_GUARD_HOST_SYNC", raising=False)
    monkeypatch.delenv("OSCAR_FLIGHT_LOG_DIR", raising=False)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        synchronize=lambda: pytest.fail("unexpected host sync")), raising=False)


def _statuses():
    return [("attention", torch.zeros((1152, 2), dtype=torch.int32)),
            ("rotate", torch.zeros((128, 6), dtype=torch.int32)),
            ("merge", torch.zeros((128, 6), dtype=torch.int32)),
            ("store", torch.zeros((128, 1), dtype=torch.int32))], torch.zeros(
                (128, 6), dtype=torch.int32)


@pytest.mark.parametrize("capture", [False, True])
def test_fused_once_on_existing_buffers_without_sync(monkeypatch, capture):
    if capture:
        monkeypatch.setenv("OSCAR_GUARD_HOST_SYNC", "1")
    segments, final = _statuses()
    calls = []
    ops = SimpleNamespace(status_guard_final=lambda *args: calls.append(args),
                          status_guard=lambda *args: pytest.fail("unexpected legacy launch"))
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected materialization or host read")
    for name in ("cpu", "item", "tolist", "numel"):
        monkeypatch.setattr(torch.Tensor, name, forbidden)
    monkeypatch.setattr(torch, "cat", forbidden)
    guard_diag.run_status_guard(ops, "forward:mtp", segments, capture=capture, final_status=final)
    assert len(calls) == 1
    assert [id(x) for x in calls[0]] == [id(t) for _, t in segments] + [id(final)]


def test_old_extension_still_checks_every_family_in_order():
    segments, final = _statuses()
    calls = []
    ops = SimpleNamespace(status_guard=lambda *args: calls.append(args))
    guard_diag.run_status_guard(ops, "forward:layer", segments, capture=True, final_status=final)
    assert len(calls) == 2
    assert [id(x) for x in calls[0]] == [id(t) for _, t in segments]
    assert calls[1][0] is final and all(x.numel() == 0 for x in calls[1][1:])


def test_fused_failure_never_retries_a_second_submission():
    segments, final = _statuses()
    def trap(*args):
        raise RuntimeError("device trap")
    ops = SimpleNamespace(status_guard_final=trap,
                          status_guard=lambda *args: pytest.fail("retry"))
    with pytest.raises(RuntimeError, match="device trap"):
        guard_diag.run_status_guard(ops, "forward:layer", segments, final_status=final)


@pytest.mark.parametrize("store_error,expected", [
    (4, "site=current_only.final family=store code=4"),
    (0, "site=official.final_inverse family=final_inverse code=unknown"),
])
def test_diagnostics_keep_errors_ordered_before_inverse(monkeypatch, store_error, expected):
    segments, final = _statuses()
    segments[-1][1][-1] = store_error
    final[-1, -1] = -(2**31)
    monkeypatch.setenv("OSCAR_GUARD_HOST_SYNC", "1")
    monkeypatch.setattr(torch.npu, "synchronize", lambda: None)
    def trap(predicate, *args):
        if predicate.ne(0).any():
            raise RuntimeError("device trap")
    ops = SimpleNamespace(status_guard=trap, status_guard_final=lambda *a: pytest.fail("fused"))
    with pytest.raises(OscarReadinessError, match=expected):
        guard_diag.run_status_guard(ops, "current_only.final", segments, final_status=final)
    assert segments[-1][1][-1] == store_error and final[-1, -1] == -(2**31)


def test_optional_fake_schema_declares_both_guard_writes():
    # Parse the actual C++ schemas, including the new optional fifth family.
    import json
    from pathlib import Path
    import re
    from oscar_ascend.ops.contracts import PRODUCTION_CAPABILITIES
    from oscar_ascend.ops.meta import register_meta
    assert "status_guard_final" not in PRODUCTION_CAPABILITIES
    root = Path(__file__).resolve().parents[1]
    ns = "oscar_explore_guard_contract"
    lib = torch.library.Library(ns, "DEF")
    for path in (root / "csrc").glob("*bindings.cpp"):
        for match in re.finditer(r'm\.def\(\s*((?:"(?:[^"\\]|\\.)*"\s*)+)\)', path.read_text()):
            schema = "".join(json.loads(s) for s in re.findall(r'"(?:[^"\\]|\\.)*"', match[1]))
            if schema.split("(")[0] in PRODUCTION_CAPABILITIES | {"status_guard_final"}:
                lib.define(schema)
    register_meta(ns)
    op = torch.ops.oscar_explore_guard_contract.status_guard_final.default
    assert [arg.name for arg in op._schema.arguments if arg.alias_info and arg.alias_info.is_write] == [
        "attention_status", "final_status"]
    segments, final = _statuses()
    buffers = [x.to("meta") for _, x in segments] + [final.to("meta")]
    assert op(*buffers) is None


def test_flight_event_covers_all_five_without_reporting_completion(monkeypatch):
    monkeypatch.setenv("OSCAR_FLIGHT_LOG_DIR", "unused")
    events = []
    monkeypatch.setattr(flight_recorder, "record", lambda event, **kw: events.append((event, kw)))
    segments, final = _statuses()
    ops = SimpleNamespace(status_guard_final=lambda *a: None)
    guard_diag.run_status_guard(ops, "forward:layer", segments, final_status=final)
    assert len(events) == 1 and events[0][0] == "guard_submit"
    assert not events[0][1]["device_completion"]
    assert [row["name"] for row in events[0][1]["families"]] == [
        "attention", "rotate", "merge", "store", "final_inverse"]
