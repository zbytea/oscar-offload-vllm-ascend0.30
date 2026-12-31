"""Check the fixed BF16 draft transform against the original dense identity."""
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.official_math import rotate_inputs, finalize_rounded_output


@pytest.mark.parametrize("current_only", [False, True])
@pytest.mark.parametrize("tokens", [1, 4, 32])
def test_draft_projection_elides_four_matmuls_without_changing_guards(monkeypatch, tokens, current_only):
    heads, dim = 6, 256
    dtype = torch.bfloat16
    qkv = torch.randn(tokens, heads + 2, dim, generator=torch.Generator().manual_seed(13), dtype=dtype)
    q, k, v = qkv.split((heads, 1, 1), dim=1)
    workspace = NS(
        query_input=torch.empty_like(q), query_rot=torch.empty_like(q),
        query_rot_bf16=torch.empty_like(q), key_rot_bf16=torch.empty_like(k),
        value_rot_bf16=torch.empty_like(v), centered_key_bf16=torch.empty_like(k),
        geometry=NS(cube_cores=24), rotate_status=torch.zeros(tokens, heads),
        final_status=torch.zeros(tokens, heads), final_lse=torch.empty(tokens, heads))
    state = NS(workspace=workspace, key_mean_bf16=torch.zeros(dim, dtype=dtype),
               rotation_k_bf16=torch.eye(dim, dtype=dtype), rotation_v_bf16=torch.eye(dim, dtype=dtype))
    guards = []

    def validate_query(value, slots, out, status, cores):
        guards.append("query")
        out.copy_(value)

    def validate_final(value, lse, out, out_lse, status):
        guards.append("result")
        out.copy_(value)
        out_lse.copy_(lse.squeeze(-1))

    ops = NS(copy_validate_bf16_query_out=validate_query, copy_validate_current_out=validate_final)

    def run():
        qr, kr, vr = rotate_inputs(ops, state, q, k, v, torch.arange(tokens), current_only=current_only)
        saved = [(t.data_ptr(), t.clone()) for t in (qr, kr, vr)]
        rounded = workspace.query_rot_bf16 if current_only else workspace.query_input
        rounded.copy_(q)
        result = torch.empty_like(q)
        finalize_rounded_output(ops, state, rounded, torch.zeros(tokens, heads), result,
                                inverse=workspace.query_input if current_only else None)
        return saved, result

    reference, expected = run()
    state.mtp_identity = True
    monkeypatch.setattr(torch, "matmul", lambda *_a, **_k: pytest.fail("identity GEMM"))
    monkeypatch.setattr(torch, "sub", lambda *_a, **_k: pytest.fail("subtracting zero"))
    actual, produced = run()
    for (old_addr, old), (addr, new) in zip(reference, actual, strict=True):
        assert addr == old_addr and torch.equal(new, old)
    assert torch.equal(expected, produced)
    assert guards == ["query", "result"] * 2


@pytest.mark.parametrize("layout", ["dense", "alias", "strided"])
def test_identity_query_keeps_validation_without_redundant_dense_copy(layout):
    n, h, d = 4, 6, 256
    def buf(heads):
        return torch.full((n, heads, d), float('nan'), dtype=torch.bfloat16)

    w = NS(query_input=buf(h), query_rot=buf(h), query_rot_bf16=buf(h),
           key_rot_bf16=buf(1), value_rot_bf16=buf(1), geometry=NS(cube_cores=20),
           rotate_status=torch.full((n, h), -1, dtype=torch.int32))
    eye = torch.eye(d, dtype=torch.bfloat16)
    state = NS(workspace=w, mtp_identity=True, rotation_k_bf16=eye, rotation_v_bf16=eye)
    q = w.query_input if layout == 'alias' else buf(h + (layout == 'strided'))[:, :h]
    q.fill_(0.125)
    slots = torch.tensor([2, -1, 4, 5])

    def validate(src, mapping, out, status, cores):
        assert src.is_contiguous() and src.data_ptr() != out.data_ptr()
        assert (src.data_ptr() == q.data_ptr()) == (layout == 'dense')
        assert mapping is slots and cores == 20
        out.copy_(src)
        out[mapping < 0] = 0
        status.zero_()

    result, _, _ = rotate_inputs(NS(copy_validate_bf16_query_out=validate), state, q,
                                 buf(1).zero_(), buf(1).zero_(), slots, current_only=True)
    assert result.data_ptr() == w.query_input.data_ptr()
    assert (result[slots < 0] == 0).all() and (result[slots >= 0] == 0.125).all()
    assert (w.rotate_status == 0).all()
    assert torch.isnan(w.query_rot_bf16).all().item() == (layout == 'dense')
