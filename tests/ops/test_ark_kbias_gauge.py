# -*- coding: utf-8 -*-
"""Unit tests for Ark k_bias exponential-branch log-mass gauge shift and RoPE guard."""

from __future__ import annotations

import math
import pytest
import torch

from fla.ops.ark.materialize import (
    RoPELinearBranchObstructionError,
    _blend_attention_weights,
    compute_kbias_log_mass_gauge_shift,
)


@pytest.mark.parametrize("bias_mode", ["1d", "2d_gqa", "4d_gqa"])
def test_kbias_log_mass_gauge_shift_recovers_exact_uncentered_blend(bias_mode):
    torch.manual_seed(17)
    B, T, Hq, Hkv, Dk, Dv = 2, 12, 4, 2, 16, 8
    scale = Dk ** -0.5

    q = torch.randn(B, T, Hq, Dk, dtype=torch.float32)
    k = torch.randn(B, T, Hkv, Dk, dtype=torch.float32)
    v = torch.randn(B, T, Hkv, Dv, dtype=torch.float32)

    if bias_mode == "1d":
        k_bias = torch.randn(Dk, dtype=torch.float32) * 3.0
        k_centered = k - k_bias.view(1, 1, 1, Dk)
    elif bias_mode == "2d_gqa":
        k_bias = torch.randn(Hkv, Dk, dtype=torch.float32) * 3.0
        k_centered = k - k_bias.view(1, 1, Hkv, Dk)
    else:
        k_bias = torch.randn(B, 1, Hkv, Dk, dtype=torch.float32) * 3.0
        k_centered = k - k_bias

    k_exp = k.repeat_interleave(Hq // Hkv, dim=2)
    kc_exp = k_centered.repeat_interleave(Hq // Hkv, dim=2)
    v_exp = v.repeat_interleave(Hq // Hkv, dim=2)

    # Causal exponential branch on uncentered vs centered keys
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    scores_raw = torch.einsum("bthd,bshd->bhts", q.double(), k_exp.double()) * scale
    scores_cen = torch.einsum("bthd,bshd->bhts", q.double(), kc_exp.double()) * scale
    scores_raw = scores_raw.masked_fill(~causal, float("-inf"))
    scores_cen = scores_cen.masked_fill(~causal, float("-inf"))

    # Make position 0 an empty exponential row (-inf) to test -inf preservation
    scores_raw[:, :, 0, :] = float("-inf")
    scores_cen[:, :, 0, :] = float("-inf")

    log_norm_raw = torch.logsumexp(scores_raw, dim=-1).permute(0, 2, 1).float()
    log_norm_cen = torch.logsumexp(scores_cen, dim=-1).permute(0, 2, 1).float()

    w_raw = torch.softmax(scores_raw, dim=-1).nan_to_num(0.0)
    w_cen = torch.softmax(scores_cen, dim=-1).nan_to_num(0.0)
    o_raw = torch.einsum("bhts,bshd->bthd", w_raw, v_exp.double()).float()
    o_cen = torch.einsum("bhts,bshd->bthd", w_cen, v_exp.double()).float()

    denom_lin = torch.rand(B, T, Hq, 1, dtype=torch.float32) + 0.5
    num_lin = torch.randn(B, T, Hq, Dv, dtype=torch.float32)

    ref = _blend_attention_weights(num_lin, o_raw, denom_lin, log_norm_raw)
    unshifted = _blend_attention_weights(num_lin, o_cen, denom_lin, log_norm_cen)
    shift = compute_kbias_log_mass_gauge_shift(q, k_bias, scale=scale)
    restored = _blend_attention_weights(
        num_lin, o_cen, denom_lin, log_norm_cen, kbias_log_mass_shift=shift,
    )

    # Unshifted centered keys drift sharply; gauge-shifted blend matches raw exactly.
    assert (unshifted - ref).abs().max().item() > 1e-2
    torch.testing.assert_close(restored, ref, rtol=1e-5, atol=1e-5)
    # Empty exponential rows at t=0 preserve linear-only fallback cleanly.
    torch.testing.assert_close(restored[:, 0], num_lin[:, 0] / denom_lin[:, 0], rtol=1e-6, atol=1e-6)


def test_kbias_gauge_shift_backward_matches_direct_log_norm():
    torch.manual_seed(23)
    B, T, Hq, Dv = 1, 6, 2, 4
    num_lin = torch.randn(B, T, Hq, Dv, requires_grad=True)
    o_fox = torch.randn(B, T, Hq, Dv, requires_grad=True)
    denom_lin = (torch.rand(B, T, Hq, 1) + 0.5).requires_grad_()
    log_norm = torch.randn(B, T, Hq, requires_grad=True)
    shift = torch.randn(B, T, Hq)

    out_shifted = _blend_attention_weights(
        num_lin, o_fox, denom_lin, log_norm, kbias_log_mass_shift=shift,
    )
    out_direct = _blend_attention_weights(num_lin, o_fox, denom_lin, log_norm + shift)
    torch.testing.assert_close(out_shifted, out_direct, rtol=1e-6, atol=1e-6)

    g_out = torch.randn_like(out_shifted)
    grads_s = torch.autograd.grad(out_shifted, (num_lin, o_fox, denom_lin, log_norm), g_out, retain_graph=True)
    grads_d = torch.autograd.grad(out_direct, (num_lin, o_fox, denom_lin, log_norm), g_out)
    for gs, gd in zip(grads_s, grads_d):
        torch.testing.assert_close(gs, gd, rtol=1e-5, atol=1e-5)


def test_rope_linear_branch_guards_and_validation():
    B, T, Hq, Dv = 1, 4, 2, 4
    num_lin = torch.randn(B, T, Hq, Dv)
    o_fox = torch.randn(B, T, Hq, Dv)
    denom_lin = torch.ones(B, T, Hq, 1)
    log_norm = torch.zeros(B, T, Hq)

    with pytest.raises(RoPELinearBranchObstructionError, match=r"SO\(2\) RoPE"):
        _blend_attention_weights(num_lin, o_fox, denom_lin, log_norm, linear_branch_uses_rope=True)

    with pytest.raises(RoPELinearBranchObstructionError, match="Negative linear-branch"):
        _blend_attention_weights(
            num_lin, o_fox, denom_lin, log_norm,
            linear_dot_products=torch.tensor([0.5, -0.1]),
        )

    with pytest.raises(ValueError, match="finite"):
        _blend_attention_weights(
            num_lin, o_fox, denom_lin, log_norm,
            kbias_log_mass_shift=torch.full((B, T, Hq), float("nan")),
        )

    with pytest.raises(ValueError, match="scale must be finite"):
        compute_kbias_log_mass_gauge_shift(torch.randn(B, T, Hq, 8), torch.randn(8), scale=math.inf)
