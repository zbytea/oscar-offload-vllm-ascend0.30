"""Asynchronous status checks with optional eager per-family diagnostics."""
import os

import torch

from .runtime_api import OscarReadinessError

_ENABLED = None


def guard_diag_enabled() -> bool:
    global _ENABLED
    if _ENABLED is None:
        _ENABLED = os.environ.get("OSCAR_GUARD_HOST_SYNC") == "1"
    return _ENABLED


def _record_guard(site, capture, segments):
    from .flight_recorder import record
    record("guard_submit", site=site, capture=capture,
           families=[dict(name=name, shape=list(tensor.shape), numel=tensor.numel())
                     for name, tensor in segments], device_completion=False)


def run_status_guard(ops, site: str, segments, *, capture: bool = False,
                     final_status=None) -> None:
    """Check four independent status buffers and optionally the V4 final inverse.

    The fifth family shares the launch only at the post-store barrier where
    all five producers have finished on this stream. Older extensions retain
    both launches. Never retry a failed submission using the legacy guard.
    """
    (_, attention), (_, rotate), (_, merge), (_, store) = segments
    diagnose = not capture and guard_diag_enabled()
    recording = bool(os.environ.get("OSCAR_FLIGHT_LOG_DIR"))
    if final_status is not None and not diagnose:
        fused = getattr(ops, "status_guard_final", None)
        if fused is not None:
            if recording:
                _record_guard(site, capture, (*segments, ("final_inverse", final_status)))
            fused(attention, rotate, merge, store, final_status)
            return

    if recording:
        _record_guard(site, capture, segments)
    if diagnose:
        _diagnose(ops, site, segments)
    else:
        ops.status_guard(attention, rotate, merge, store)
    if final_status is not None:
        # Retain #157's original diagnostic sites and error priority. A bad
        # metadata row may also make the inverse non-finite.
        empty = final_status[:0]
        final = (("final_inverse", final_status), ("empty", empty),
                 ("empty", empty), ("empty", empty))
        if recording:
            _record_guard("official.final_inverse", capture, final)
        if diagnose:
            _diagnose(ops, "official.final_inverse", final)
        else:
            ops.status_guard(final_status, empty, empty, empty)


def _diagnose(ops, site, segments):
    # A captured target graph retains fused asynchronous guards. Its failure
    # can reach the next eager MTP guard unless earlier work is separated here.
    # Attribute only the following predicate checks to their family/code.
    try:
        torch.npu.synchronize()
    except Exception as error:
        raise OscarReadinessError(
            f"OSCAR device failure preceded status guard at site={site} "
            "family=prior_work code=unavailable") from error
    for name, tensor in segments:
        if tensor.numel() == 0:
            continue
        flat = tensor.reshape(-1)
        empty = flat[:0]
        # Keep all actual status bytes intact. The same frozen guard sees an
        # int32 0/1 predicate; only its failure tells host which predicate was
        # nonempty. No .item/.cpu, scalar bool, or exception-message parsing.
        # If several error codes coexist, this reports the first checked code,
        # not the earliest bad element or the chronological device root cause.
        for code in (1, 2, 3, 4, 5, "unknown"):
            predicate = ((flat != 0) & ((flat < 1) | (flat > 5))
                         if code == "unknown" else flat == code)
            probe = predicate.to(torch.int32)
            try:
                ops.status_guard(probe, empty, empty, empty)
                torch.npu.synchronize()
            except Exception as error:
                raise OscarReadinessError(
                    f"OSCAR status guard trapped at site={site} family={name} code={code}") from error
