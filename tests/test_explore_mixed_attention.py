"""Mixed MTP's compact rows must keep the draft identity optimization."""
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.mixed_attention import compact, dispatch
from oscar_ascend.integration.official_math import finalize_rounded_output, rotate_inputs
from test_mixed_length import metadata


@pytest.mark.parametrize("flags", [(False, True, False), (True, False, False)])
def test_draft_identity_through_compact_mixed_dispatch(monkeypatch, flags):
    # Long rows alternate between a gather and a slice. The slice keeps
    # strided QKV projections. The last long row was discarded by MTP.
    native, oscar = metadata(monkeypatch, [1, 2, 3], draft=2)
    oscar.slot_mapping[-1] = -1
    compact(native, oscar, flags)
    n, heads, dim = 4, 6, 256
    dtype = torch.bfloat16
    qkv = torch.randn(n, heads + 2, dim, generator=torch.Generator().manual_seed(2), dtype=dtype)
    q, k, v = qkv.split((heads, 1, 1), dim=1)
    original = qkv.clone()
    w = NS(query_input=torch.empty_like(q), query_rot=torch.empty_like(q),
           query_rot_bf16=torch.empty_like(q), key_rot_bf16=torch.empty_like(k),
           value_rot_bf16=torch.empty_like(v), geometry=NS(cube_cores=20),
           rotate_status=torch.full((n, heads), -1), final_status=torch.full((n, heads), -1),
           final_lse=torch.empty(n, heads))
    eye = torch.eye(dim, dtype=dtype)
    state = NS(native_kv=(), mtp_identity=True, workspace=w,
               rotation_k_bf16=eye, rotation_v_bf16=eye, key_mean_bf16=torch.zeros(dim, dtype=dtype))
    monkeypatch.setattr(torch, "matmul", lambda *_a, **_kw: pytest.fail("identity GEMM"))

    def validate_query(src, slots, out, status, cores):
        assert slots.tolist() == [flags.index(False) + 1, -1]
        out.copy_(src)
        out[slots < 0] = 0
        status.zero_()

    def validate_final(src, lse, out, out_lse, status):
        assert src.data_ptr() == w.query_input.data_ptr()
        out.copy_(src)
        out_lse.copy_(lse.squeeze(-1))
        status.zero_()

    ops = NS(copy_validate_bf16_query_out=validate_query, copy_validate_current_out=validate_final)

    def short(_layer, q, k, v, _cache, meta, output):
        output.fill_(7)

    def long(_layer, q, k, v, _cache, meta, output):
        assert meta.is_draft and meta.draft_index == 2
        qr, kr, vr = rotate_inputs(ops, state, q, k, v, meta.slot_mapping)
        assert torch.equal(kr, k) and torch.equal(vr, v)
        # Emulate the BF16 merge result in its actual workspace.
        merged = w.query_input[:len(q)].copy_(qr)
        finalize_rounded_output(ops, state, merged, torch.zeros(len(q), heads), output)

    impl = NS(native_impl=NS(use_bnsd_kv_cache=False, forward=short), forward=long)
    out = dispatch(impl, state, None, q, k, v, (), native, torch.empty_like(q))
    expected = q.clone()
    expected[flags.index(True)].fill_(7)
    expected[2:].zero_()  # discard, then padding
    assert torch.equal(out, expected)
    assert torch.equal(qkv, original)
    for status in (w.rotate_status, w.final_status):
        assert (status[:2] == 0).all() and (status[2:] == -1).all()
