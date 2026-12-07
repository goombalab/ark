"""Logstate prefill readout."""

import pytest
import torch
from fla.ops.ark.log_state_recurrence.chunk_o import chunk_log_state_fwd_kernel_o
import triton
from fla.ops.ark.log_state_recurrence.chunk_o import chunk_log_state_fwd_A_kernel_intra_sub_intra
import math
from fla.ops.ark.log_state_recurrence.chunk_o import chunk_log_state_fwd_A_kernel_intra_sub_inter
from tests.ops.logstate_blend_reference import blend_log_fwd
from fla.ops.ark.log_state_recurrence.chunk import chunk_log_state_fwd_blend
from fla.ops.ark.log_state_recurrence.chunk_fwd import chunk_log_state_gla_fwd


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("source", ["within_chunk", "incoming_state"])
def test_readout_preserves_value_dtype(dtype, source, precision_policy):
    # Isolate both value contractions from QK and state preparation. A single
    # source must retain bits representable in V's dtype, including bits BF16
    # cannot represent. FP16 remains an internal readout-only control.
    q = torch.zeros(1, 64, 1, 16, device="cuda")
    decay = torch.zeros(1, 64, 1, device="cuda")
    epoch = torch.zeros(1, 64, 1, device="cuda", dtype=torch.int32)
    log_state = torch.full((1, 1, 1, 16), -torch.inf, device="cuda")
    pair = torch.full((1, 1, 1, 64, 64), -torch.inf, device="cuda")
    values = (1 + torch.arange(16, device="cuda").float() / 1024).to(dtype)
    value = values.expand(1, 64, 1, 16).contiguous()
    state = values.float().expand(1, 1, 1, 16, 16).contiguous()
    if source == "within_chunk":
        pair[..., 0] = 0
    else:
        log_state[..., 0] = 0
    output = torch.empty(1, 64, 1, 16, device="cuda")
    log_mass = torch.empty(1, 64, 1, device="cuda")
    chunk_log_state_fwd_kernel_o[(1, 1, 1)](
        q, decay, epoch, log_state, pair, state, value, output, log_mass,
        None, None, None,
        64, 1, 1, 16, 16, 64, 16, 16, 0.0,
        num_warps=4, num_stages=3,
    )
    expected = values.double().expand_as(output)
    # An eager single-source weighted mean has zero error in this construction.
    precision_policy.assert_close(
        output.double(), expected, kind="forward", baseline=expected,
    )
    precision_policy.assert_close(
        log_mass.double(), torch.zeros_like(log_mass).double(), kind="log",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("dimension", [1, 7, 16, 31, 64, 128, 129])
@pytest.mark.parametrize(
    "mode", ["normal", "resets", "empty", "absent", "extreme", "disjoint"]
)
@pytest.mark.parametrize("head_tile,pairs", [(1, 16), (4, 8)])
@pytest.mark.parametrize("query_heads,state_heads", [(4, 2), (16, 4), (20, 4)])
@torch.inference_mode()
def test_diagonal_pairs_against_independent_equation(
    dimension,
    mode,
    head_tile,
    pairs,
    query_heads,
    state_heads,
):
    torch.manual_seed(42)
    b, t, hq, hs = 2, 128, query_heads, state_heads
    q = torch.randn(b, t, hq, dimension, device="cuda")
    k = torch.randn(b, t, hs, dimension, device="cuda")
    route = torch.rand(b, t, hs, device="cuda") > 0.3
    p = -torch.rand(b, t, hs, device="cuda").cumsum(1)
    e = torch.zeros(b, t, hs, device="cuda", dtype=torch.int64)
    if mode == "resets":
        e.copy_((torch.arange(t, device="cuda") // 17)[None, :, None])
    elif mode == "empty":
        route.zero_()
    elif mode == "absent":
        q[:, ::3] = -torch.inf
        k[:, ::5] = -torch.inf
    elif mode == "extreme":
        q.mul_(1000)
        k.mul_(1000)
    elif mode == "disjoint":
        q.fill_(-1000)
        k.fill_(-1000)
        q[..., 0] = 0
        k[..., -1] = 0
    n = t // 64
    a = torch.full((b, n, hq, 64, 64), float("nan"), device="cuda")
    warps = 1
    args = (
        q,
        k,
        route,
        p,
        e,
        a,
        t,
        hq,
        hs,
        dimension,
        max(16, triton.next_power_of_2(dimension)),
        warps,
        pairs,
        head_tile,
    )
    chunk_log_state_fwd_A_kernel_intra_sub_intra[
        (4 * triton.cdiv(136, pairs), n, b * hs * triton.cdiv(hq // hs, head_tile))
    ](*args, num_warps=warps)
    for sub in range(4):
        indices = (
            torch.arange(n, device="cuda")[:, None] * 64
            + sub * 16
            + torch.arange(16, device="cuda")
        )
        qt = q[:, indices].permute(0, 1, 3, 2, 4)
        kt = k[:, indices].repeat_interleave(hq // hs, 3).permute(0, 1, 3, 2, 4)
        expected = torch.logsumexp(qt[..., :, None, :] + kt[..., None, :, :], -1)
        pt = p[:, indices].repeat_interleave(hq // hs, 3).permute(0, 1, 3, 2)
        et = e[:, indices].repeat_interleave(hq // hs, 3).permute(0, 1, 3, 2)
        rt = route[:, indices].repeat_interleave(hq // hs, 3).permute(0, 1, 3, 2)
        causal = (
            torch.arange(16, device="cuda")[:, None]
            >= torch.arange(16, device="cuda")[None, :]
        )
        expected = expected + (pt[..., :, None] - pt[..., None, :]).clamp(max=0)
        expected = torch.where(
            causal & (et[..., :, None] == et[..., None, :]) & rt[..., None, :],
            expected,
            -torch.inf,
        )
        actual = a[..., sub * 16 : (sub + 1) * 16, sub * 16 : (sub + 1) * 16]
        torch.testing.assert_close(actual, expected, atol=5e-4, rtol=2e-6)
    # No writes may leak from diagonal subtiles into the off-diagonal producer's area.
    diagonal = (
        torch.arange(64, device="cuda")[:, None] // 16
        == torch.arange(64, device="cuda")[None, :] // 16
    )
    assert torch.isnan(a[..., ~diagonal]).all()
    before = a.clone()
    chunk_log_state_fwd_A_kernel_intra_sub_intra[
        (4 * triton.cdiv(136, pairs), n, b * hs * triton.cdiv(hq // hs, head_tile))
    ](*args, num_warps=warps)
    torch.testing.assert_close(a, before, atol=0, rtol=0, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("input_precision", ["tf32", "tf32x3"])
@pytest.mark.parametrize("dimension", [1, 7, 16, 31, 64, 128, 129])
@pytest.mark.parametrize("mode", ["normal", "empty", "resets", "absent", "extreme"])
@torch.inference_mode()
def test_inter_tile_ownership_and_equation(dimension, mode, input_precision):
    b, t, hq, hs = 2, 128, 4, 2
    q = torch.zeros(b, t, hq, dimension, device="cuda")
    k = torch.zeros(b, t, hs, dimension, device="cuda")
    p = torch.zeros(b, t, hs, device="cuda")
    e = torch.zeros(b, t, hs, device="cuda", dtype=torch.int64)
    r = torch.ones(b, t, hs, device="cuda", dtype=torch.bool)
    if mode == "empty":
        r.zero_()
    if mode == "resets":
        e.copy_((torch.arange(t, device="cuda") // 17)[None, :, None])
    if mode == "absent":
        k[:, ::5] = -torch.inf
        q[:, ::3] = -torch.inf
    if mode == "extreme":
        q.fill_(1000)
        k.fill_(-1000)
    a = torch.full((b, t // 64, hq, 64, 64), float("nan"), device="cuda")
    idx = torch.arange(64, device="cuda")
    qt = q.reshape(b, t // 64, 64, hq, dimension).permute(0, 1, 3, 2, 4)
    kt = (
        k.repeat_interleave(hq // hs, 2)
        .reshape(b, t // 64, 64, hq, dimension)
        .permute(0, 1, 3, 2, 4)
    )
    et = (
        e.repeat_interleave(hq // hs, 2).reshape(b, t // 64, 64, hq).permute(0, 1, 3, 2)
    )
    rt = (
        r.repeat_interleave(hq // hs, 2).reshape(b, t // 64, 64, hq).permute(0, 1, 3, 2)
    )
    expected = qt[..., 0, None] + kt[..., None, :, 0] + math.log(dimension)
    valid = (
        (idx[:, None] > idx[None, :])
        & (et[..., :, None] == et[..., None, :])
        & rt[..., None, :]
    )
    expected = torch.where(valid, expected, -torch.inf)
    mask = idx[:, None] // 16 != idx[None, :] // 16
    for _ in range(2):
        a.fill_(float("nan"))
        chunk_log_state_fwd_A_kernel_intra_sub_inter[(6, t // 64, b * hq)](
            q,
            k,
            r,
            p,
            e,
            a,
            t,
            hq,
            hs,
            dimension,
            max(16, triton.next_power_of_2(dimension)),
            INPUT_PRECISION=input_precision,
            num_warps=4 if dimension >= 128 else 2,
            num_stages=3,
        )
        torch.testing.assert_close(
            a[..., mask], expected[..., mask], rtol=1e-5, atol=1e-6
        )
        assert torch.isnan(a[..., ~mask]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("features,values", [(16, 16), (128, 128)])
def test_matrix_output_blend_preserves_resets_and_extreme_branch_masses(features, values):
    generator = torch.Generator(device="cuda").manual_seed(837)
    batch, tokens, query_heads, state_heads = 1, 64, 4, 2
    q = torch.log(
        0.1
        + torch.rand(
            (batch, tokens, query_heads, features), device="cuda", generator=generator
        )
    )
    k = torch.log(
        0.1
        + torch.rand(
            (batch, tokens, state_heads, features), device="cuda", generator=generator
        )
    )
    v = torch.randn(
        (batch, tokens, state_heads, values), device="cuda", generator=generator
    ).to(torch.bfloat16)
    gate = torch.full((batch, tokens, state_heads), -0.1, device="cuda")
    gate[:, 32] = -float("inf")
    route = torch.rand((batch, tokens, state_heads), device="cuda", generator=generator) > 0.5
    attention_mean = torch.randn(
        (batch, tokens, query_heads, values), device="cuda", generator=generator
    )
    attention_log = torch.zeros((batch, tokens, query_heads), device="cuda")
    attention_log[:, ::4] = -float("inf")
    attention_log[:, 1::4] = -1200.0
    attention_log[:, 2::4] = 1200.0

    result = chunk_log_state_gla_fwd(
        q, k, v, gate, route, scale=0.25, retain_auxiliaries=False,
    )
    linear_mean = result.linear_mean
    linear_log = result.linear_log
    expected = blend_log_fwd(
        linear_mean, linear_log, attention_mean, attention_log, output_dtype=torch.bfloat16,
    )
    actual, fused_linear_mean, fused_linear_log, *_ = chunk_log_state_fwd_blend(
        q, k, v, gate, route, attention_mean, attention_log, scale=0.25,
        retain_auxiliaries=False, output_dtype=torch.bfloat16,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(fused_linear_mean, linear_mean, atol=0, rtol=0)
    torch.testing.assert_close(fused_linear_log, linear_log, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch,length", [(64, 16384), (256, 4096)])
def test_production_output_launcher_at_failed_table_shapes(batch, length):
    """Exercise the real launcher with cheap feature/value dimensions.

    Four state heads retain the failing table's 65,536 chunk programs.
    Constant values and unit masses give an independent analytic result.
    """
    shape = (batch, length, 4, 1)
    logs = torch.zeros(shape, device="cuda")
    value = torch.full(shape, 3., device="cuda", dtype=torch.bfloat16)
    gate = torch.zeros(shape[:-1], device="cuda")
    route = torch.ones_like(gate, dtype=torch.bool)
    result = chunk_log_state_gla_fwd(
        logs, logs, value, gate, route, scale=1.,
    )
    mean = result.linear_mean
    log_mass = result.linear_log
    torch.testing.assert_close(mean, torch.full_like(mean, 3.), rtol=0, atol=0)
    expected_log = torch.arange(1, length + 1, device="cuda", dtype=torch.float32).log()
    torch.testing.assert_close(
        log_mass, expected_log[None, :, None].expand_as(log_mass),
        rtol=1e-5, atol=1e-6,
    )
