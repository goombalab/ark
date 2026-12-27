"""End-to-end feature-map extremes for stable normalized Ark prefill.

The lower-level stable-kernel tests consume already-computed log features.  This module keeps the activation in the autograd graph
and compares both the fused forward and every returned gradient with an
independent FP64 causal-attention oracle.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import re
import pytest
import torch
from fla.modules.activations import NONNEG_ACT2FN
from fla.modules.activations import exp_log_feature
from fla.modules.activations import one_plus_elu_log_feature
from fla.modules.activations import relu_log_feature
from fla.ops.ark.log_state_recurrence.chunk import chunk_log_state_fwd_blend
from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill
from tests.ops.ark_log_feature_reference import structural_zero_log_prefill
from tests.precision_policy import PrecisionPolicy
from tests.ark_low_precision_baseline import low_precision_feature_reference


FEATURE_MAPS = ("relu", "exp", "1+elu")


SCENARIOS = (
    "ordinary_mixed_gqa",
    "tail_chunk_65",
    "activation_tails_sparse_routes",
    "empty_live_empty_chunks",
    "all_linear",
    "all_attention",
    "no_branch_mass_rows",
    "zero_or_tiny_features",
    "wide_kv_multitile",
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_relu_log_feature_has_exact_structural_zeros_and_vjp(
    dtype: torch.dtype,
):
    values = torch.tensor(
        [-1000.0, -1.0, -0.0, 0.0, 0.125, 1.0, 1000.0],
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )
    upstream = torch.tensor(
        [-3.0, 2.0, -1.5, 0.25, -0.5, 0.75, -2.0],
        device="cuda",
        dtype=torch.float32,
    )

    actual = relu_log_feature(values)
    finite = torch.isfinite(actual)
    (actual_gradient,) = torch.autograd.grad(
        torch.where(finite, actual * upstream, 0.0).sum(),
        values,
    )

    value32 = values.detach().float()
    positive = value32 > 0.0
    expected = torch.full_like(value32, -torch.inf)
    expected[positive] = torch.log(value32[positive])
    expected_gradient = torch.zeros_like(value32)
    expected_gradient[positive] = upstream[positive] / value32[positive]

    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        actual_gradient,
        expected_gradient.to(dtype),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
def test_relu_log_feature_propagates_nonfinite_preactivations():
    values = torch.tensor(
        [torch.nan, torch.inf, -torch.inf],
        device="cuda",
        dtype=torch.float32,
    )

    assert torch.isnan(relu_log_feature(values)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_one_plus_elu_log_feature_has_exact_piecewise_vjp(dtype: torch.dtype):
    values = torch.tensor(
        [-1000.0, -2.0, -1.0, -0.125, -0.0, 0.0, 0.125, 1.0, 1000.0],
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )
    upstream = torch.tensor(
        [-3.0, 2.0, -1.5, 0.25, -0.5, 0.75, -2.0, 1.25, 4.0],
        device="cuda",
        dtype=dtype,
    )

    actual = one_plus_elu_log_feature(values)
    (actual_gradient,) = torch.autograd.grad(
        torch.sum(actual * upstream),
        values,
    )

    value32 = values.detach().float()
    nonnegative = value32 >= 0.0
    expected = value32.clone()
    expected[nonnegative] = torch.log1p(value32[nonnegative])
    expected_gradient = upstream.float()
    expected_gradient[nonnegative] /= 1.0 + value32[nonnegative]

    expected_log_dtype = (
        torch.float64 if dtype == torch.float64 else torch.float32
    )
    assert actual.dtype == expected_log_dtype
    torch.testing.assert_close(
        actual,
        expected.to(expected_log_dtype),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        actual_gradient,
        expected_gradient.to(dtype),
        rtol=0.0,
        atol=0.0,
    )
    assert torch.isfinite(actual).all()
    assert torch.isfinite(actual_gradient).all()


@torch.no_grad()
def _surviving_routed_prefix_mask(
    route: torch.Tensor,
    raw_gate: torch.Tensor,
) -> torch.Tensor:
    """Test oracle for routed sources that survive structural resets."""

    _, length, _ = route.shape
    position = torch.arange(length, device=route.device).reshape(1, length, 1)
    absent_position = torch.full(
        (),
        -1,
        device=route.device,
        dtype=position.dtype,
    )
    last_route = torch.cummax(
        torch.where(route, position, absent_position),
        dim=1,
    ).values
    last_zero_decay = torch.cummax(
        torch.where(torch.isneginf(raw_gate), position, absent_position),
        dim=1,
    ).values
    return (last_route >= 0) & (last_route >= last_zero_decay)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("T", [1, 64, 65, 2048])
def test_routed_prefix_parallel_layout_matches_exact_int64_oracle(T: int):
    route = torch.zeros((3, T, 4), device="cuda", dtype=torch.bool)
    if T > 1:
        starts = (0, T // 3, T // 2, T - 1)
        for head, start in enumerate(starts):
            route[head % route.shape[0], start:: max(head + 1, 1), head] = True
    route[2, :, 3] = torch.arange(T, device="cuda") % 5 == 0

    expected = route.to(torch.int64).cumsum(dim=1) > 0
    raw_gate = torch.zeros(
        route.shape,
        device=route.device,
        dtype=torch.float32,
    )
    actual = _surviving_routed_prefix_mask(route, raw_gate)

    assert actual.dtype == torch.bool
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def _reference_feature_map(name: str, value: torch.Tensor) -> torch.Tensor:
    if name == "relu":
        return torch.relu(value)
    if name == "exp":
        return torch.exp(value)
    if name == "1+elu":
        negative_exp = torch.exp(torch.minimum(value, torch.zeros_like(value)))
        return torch.where(value >= 0.0, 1.0 + value, negative_exp)
    raise AssertionError(f"unknown feature map {name!r}")


def _pattern(values: list[float], shape: tuple[int, ...], offset: int) -> torch.Tensor:
    table = torch.tensor(values, dtype=torch.float32)
    index = torch.arange(math.prod(shape)).reshape(shape)
    return table[(index + offset) % table.numel()]


def _tail_values(feature_map: str) -> list[float]:
    if feature_map == "relu":
        return [-1000.0, -1.0, 0.0, 0.25, 1.0, 20.0, 1000.0, -20.0]
    if feature_map == "exp":
        # exp(-100) is FP32-subnormal, exp(-120) underflows to exact zero,
        # and exp(10)^2 remains representable.
        return [-120.0, -100.0, -40.0, -10.0, 0.0, 1.0, 5.0, 10.0]
    if feature_map == "1+elu":
        # The negative branch is exponential; the positive branch is linear.
        # Its tails include FP32-subnormal and exact-underflow outputs. +1000
        # also verifies that inactive-branch overflow cannot poison the result.
        return [-120.0, -100.0, -40.0, -1.0, 0.0, 1.0, 20.0, 1000.0]
    raise AssertionError(f"unknown feature map {feature_map!r}")


def _make_case(feature_map: str, scenario: str) -> dict[str, object]:
    if scenario == "ordinary_mixed_gqa":
        B, T, HS, HQ, K, V = 2, 128, 2, 4, 8, 8
    elif scenario == "tail_chunk_65":
        B, T, HS, HQ, K, V = 1, 65, 2, 4, 8, 8
    elif scenario in (
        "activation_tails_sparse_routes",
        "empty_live_empty_chunks",
    ):
        B, T, HS, HQ, K, V = 1, 192, 2, 4, 8, 8
    elif scenario == "wide_kv_multitile":
        B, T, HS, HQ, K, V = 1, 128, 1, 2, 128, 128
    else:
        B, T, HS, HQ, K, V = 1, 64, 1, 2, 8, 8

    generator = torch.Generator().manual_seed(
        31000 + FEATURE_MAPS.index(feature_map) * 100 + SCENARIOS.index(scenario)
    )
    q_shape = (B, T, HQ, K)
    k_shape = (B, T, HS, K)

    if scenario == "activation_tails_sparse_routes":
        tails = _tail_values(feature_map)
        q_pre = _pattern(tails, q_shape, offset=0)
        k_pre = _pattern(tails, k_shape, offset=3)
    elif scenario == "empty_live_empty_chunks" and feature_map == "relu":
        # Every query has exactly one live lane.  Even tokens overlap the only
        # live key lane while odd tokens are structurally disjoint, so the
        # attention branch must cover both routed-empty and zero-score rows.
        q_pre = -torch.ones(q_shape)
        k_pre = -torch.ones(k_shape)
        even = torch.arange(T) % 2 == 0
        q_pre[:, even, :, 0] = 0.5
        q_pre[:, ~even, :, 2] = 0.5
        k_pre[..., 0] = 0.75
    elif scenario == "empty_live_empty_chunks":
        q_pre = 0.75 * torch.randn(q_shape, generator=generator)
        k_pre = 0.75 * torch.randn(k_shape, generator=generator)
    elif scenario == "wide_kv_multitile":
        q_pre = 0.75 * torch.randn(q_shape, generator=generator)
        k_pre = 0.75 * torch.randn(k_shape, generator=generator)
        if feature_map == "exp":
            q_pre.clamp_(-3.0, 3.0)
            k_pre.clamp_(-3.0, 3.0)
    elif scenario == "all_linear":
        q_pre = torch.randn(q_shape, generator=generator).abs() + 0.25
        k_pre = torch.randn(k_shape, generator=generator).abs() + 0.25
    elif scenario == "zero_or_tiny_features":
        if feature_map == "relu":
            q_pre = -torch.ones(q_shape)
            k_pre = -torch.ones(k_shape)
            # Include the ReLU kink while keeping every produced feature zero.
            q_pre[..., ::2] = 0.0
            k_pre[..., 1::2] = 0.0
        else:
            q_pre = _pattern([-40.0, -35.0, -30.0, -25.0], q_shape, 0)
            k_pre = _pattern([-40.0, -35.0, -30.0, -25.0], k_shape, 1)
    else:
        q_pre = 1.25 * torch.randn(q_shape, generator=generator)
        k_pre = 1.25 * torch.randn(k_shape, generator=generator)

    value = torch.randn((B, T, HS, V), generator=generator)
    attention_mean = torch.randn((B, T, HQ, V), generator=generator)
    upstream = torch.randn((B, T, HQ, V), generator=generator)

    if scenario in ("ordinary_mixed_gqa", "tail_chunk_65"):
        raw_gate = -0.05 * torch.rand((B, T, HS), generator=generator)
        route = torch.rand((B, T, HS), generator=generator) > 0.4
        route[:, 0] = True
        route[:, 63:65] = True
        attention_log = torch.randn((B, T, HQ), generator=generator)
        scale = 0.25
    elif scenario == "activation_tails_sparse_routes":
        gate_values = torch.tensor([0.0, -0.01, -0.5, -2.0])
        gate_index = torch.arange(T)[None, :, None] + torch.arange(HS)[None, None, :]
        raw_gate = gate_values[gate_index % gate_values.numel()].expand(B, -1, -1).clone()
        raw_gate[:, 0] = 0.0
        route = torch.zeros((B, T, HS), dtype=torch.bool)
        positions = (0, 1, 63, 64, 65, 127, 128, 129, 191)
        for head in range(HS):
            route[:, [position for position in positions if position < T], head] = (
                torch.arange(len([p for p in positions if p < T])) + head
            ) % 2 == 0
        route[:, 0] = True
        log_values = torch.tensor([-80.0, 0.0, 80.0])
        log_index = torch.arange(T)[None, :, None] + torch.arange(HQ)[None, None, :]
        attention_log = log_values[log_index % log_values.numel()].expand(B, -1, -1).clone()
        scale = 1e-4
    elif scenario == "empty_live_empty_chunks":
        raw_gate = -0.2 * torch.ones((B, T, HS))
        raw_gate[:, 0] = 0.0
        route = torch.zeros((B, T, HS), dtype=torch.bool)
        live = torch.arange(64, 128)
        for head in range(HS):
            route[:, live[(live + head) % 3 != 0], head] = True
        route[:, 64] = True
        route[:, 127] = True
        attention_log = _pattern(
            [-80.0, 0.0, 80.0],
            (B, T, HQ),
            offset=2,
        )
        scale = 0.125
    elif scenario == "all_linear":
        raw_gate = torch.zeros((B, T, HS))
        route = torch.ones((B, T, HS), dtype=torch.bool)
        attention_log = torch.full((B, T, HQ), -torch.inf)
        scale = 16.0
    elif scenario == "all_attention":
        raw_gate = -2.0 * torch.ones((B, T, HS))
        raw_gate[:, 0] = 0.0
        route = torch.zeros((B, T, HS), dtype=torch.bool)
        attention_log = torch.randn((B, T, HQ), generator=generator)
        scale = 0.5
    elif scenario == "no_branch_mass_rows":
        raw_gate = -0.1 * torch.ones((B, T, HS))
        raw_gate[:, 0] = 0.0
        # With no routed linear keys, alternating -inf attention rows have no mass
        # in either branch.  Finite attention rows verify the neighboring one-branch
        # case in the same launch.
        route = torch.zeros((B, T, HS), dtype=torch.bool)
        attention_log = torch.full((B, T, HQ), -torch.inf)
        attention_log[:, 1::2] = _pattern(
            [-80.0, 0.0, 80.0],
            attention_log[:, 1::2].shape,
            offset=1,
        )
        scale = 1.0
    elif scenario == "zero_or_tiny_features":
        raw_gate = -2.0 * torch.ones((B, T, HS))
        raw_gate[:, 0] = 0.0
        route = torch.ones((B, T, HS), dtype=torch.bool)
        attention_log = (
            torch.zeros((B, T, HQ))
            if feature_map == "relu"
            else torch.full((B, T, HQ), -torch.inf)
        )
        scale = 1.0
    elif scenario == "wide_kv_multitile":
        raw_gate = -0.1 * torch.rand((B, T, HS), generator=generator)
        raw_gate[:, 0] = 0.0
        route = torch.rand((B, T, HS), generator=generator) > 0.35
        route[:, 0] = True
        route[:, 63:65] = True
        route[:, -1] = True
        attention_log = 2.0 * torch.randn((B, T, HQ), generator=generator)
        scale = 0.125
    else:
        raise AssertionError(f"unknown scenario {scenario!r}")

    return {
        "shape": (B, T, HS, HQ, K, V),
        "q_pre": q_pre,
        "k_pre": k_pre,
        "value": value,
        "raw_gate": raw_gate,
        "route": route,
        "attention_mean": attention_mean,
        "attention_log": attention_log,
        "upstream": upstream,
        "scale": scale,
    }


def _activated_baseline(feature_map, q, k, v, gate, route, mean, log, upstream, scale):
    """Apply the same activation storage boundary before eager recurrent math."""
    from tests.ark_low_precision_baseline import eager_log_feature_prefill

    leaves = tuple(x.detach().clone().requires_grad_() for x in (q, k, v, gate, mean, log))
    q_low, k_low = (_activation_with_storage_policy(feature_map, x) for x in leaves[:2])
    output = eager_log_feature_prefill(
        relu_log_feature(q_low), relu_log_feature(k_low), *leaves[2:4],
        route, *leaves[4:], scale=scale,
    )
    grads = torch.autograd.grad(output, (*leaves, q_low, k_low), upstream)
    return output, grads[:6], grads[6:]


def _check_policy(policy, output, gradients, reference, expected, low, low_grads):
    policy.assert_close(output, reference, baseline=low, kind="forward")
    for got, ref, base in zip(gradients, expected, low_grads, strict=True):
        policy.assert_close(got, ref, baseline=base, kind="backward")


def _fp64_reference(
    feature_map: str,
    q_pre: torch.Tensor,
    k_pre: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log: torch.Tensor,
    upstream: torch.Tensor,
    *,
    scale: float,
    features_are_activated: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    B, T, HQ, K = q_pre.shape
    HS = k_pre.shape[2]
    V = value.shape[-1]
    group = HQ // HS

    q_input64 = q_pre.detach().double().requires_grad_(True)
    k_input64 = k_pre.detach().double().requires_grad_(True)
    value64 = value.detach().double().requires_grad_(True)
    gate64 = raw_gate.detach().double().requires_grad_(True)
    attention_mean64 = attention_mean.detach().double().requires_grad_(True)
    attention_log64 = attention_log.detach().double().requires_grad_(True)

    route64 = route.double()
    # A routed-out key is structurally absent, so do not even evaluate its
    # feature map.  Evaluating EXP first would let an irrelevant extreme such
    # as +10000 create inf and poison its nominally zero VJP via 0 * inf.
    routed_k_input64 = torch.where(
        route[..., None],
        k_input64,
        torch.zeros_like(k_input64),
    )
    if features_are_activated:
        q64 = q_input64
        k64 = routed_k_input64
    else:
        q64 = _reference_feature_map(feature_map, q_input64)
        k64 = _reference_feature_map(feature_map, routed_k_input64)
    routed_k = torch.where(
        route[..., None],
        k64,
        torch.zeros_like(k64),
    )
    routed_value = value64 * route64[..., None]
    grouped_q = q64.reshape(B, T, HS, group, K)
    score = torch.einsum("btsgk,busk->btsgu", grouped_q, routed_k)

    index = torch.arange(T, device=q_pre.device)
    causal = index[:, None] >= index[None, :]
    present = causal[None, :, None, None, :] & (score > 0)
    safe_score = torch.where(present, score, torch.ones_like(score))
    global_gate = torch.cumsum(gate64, dim=1)
    log_weight = (
        torch.log(safe_score)
        + global_gate[:, :, :, None, None]
        - global_gate.permute(0, 2, 1)[:, None, :, None, :]
        + math.log(float(scale))
    )
    log_weight = torch.where(
        present, log_weight, torch.full_like(log_weight, -torch.inf)
    )
    linear_present = present.any(dim=-1)
    linear_log_grouped = torch.logsumexp(log_weight, dim=-1)
    linear_log_grouped = torch.where(
        linear_present,
        linear_log_grouped,
        torch.full_like(linear_log_grouped, -torch.inf),
    )
    safe_linear_log = torch.where(
        linear_present, linear_log_grouped, torch.zeros_like(linear_log_grouped)
    )
    probability = torch.where(
        present,
        torch.exp(log_weight - safe_linear_log[..., None]),
        torch.zeros_like(log_weight),
    )
    linear_mean = torch.einsum(
        "btsgu,busv->btsgv", probability, routed_value
    ).reshape(B, T, HQ, V)
    linear_log = linear_log_grouped.reshape(B, T, HQ)
    has_linear = torch.isfinite(linear_log)
    has_attention = torch.isfinite(attention_log64)
    both = has_linear & has_attention
    # Do not evaluate logaddexp(-inf, -inf) in the differentiable oracle:
    # although its value is -inf, its two partial derivatives are undefined.
    both_total_log = torch.logaddexp(
        torch.where(has_linear, linear_log, torch.zeros_like(linear_log)),
        torch.where(has_attention, attention_log64, torch.zeros_like(attention_log64)),
    )
    safe_total_log = torch.where(
        both,
        both_total_log,
        torch.where(
            has_linear,
            linear_log,
            torch.where(has_attention, attention_log64, torch.zeros_like(attention_log64)),
        ),
    )
    linear_weight = torch.where(
        has_linear,
        torch.exp(linear_log - safe_total_log),
        torch.zeros_like(linear_log),
    )
    attention_weight = torch.where(
        has_attention,
        torch.exp(attention_log64 - safe_total_log),
        torch.zeros_like(attention_log64),
    )
    output = (
        linear_weight[..., None] * linear_mean
        + attention_weight[..., None] * attention_mean64
    )
    loss = torch.sum(output * upstream.double())
    gradients = torch.autograd.grad(
        loss,
        (q_input64, k_input64, value64, gate64, attention_mean64, attention_log64),
    )
    return output, gradients


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_stable_feature_map_extreme_forward_backward_matches_fp64(
    feature_map: str,
    scenario: str,
    precision_policy,
):
    case = _make_case(feature_map, scenario)
    q_pre = case["q_pre"].cuda().requires_grad_(True)
    k_pre = case["k_pre"].cuda().requires_grad_(True)
    value = case["value"].to(device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    raw_gate = case["raw_gate"].cuda().requires_grad_(True)
    route = case["route"].cuda()
    attention_mean = case["attention_mean"].to(device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    attention_log = case["attention_log"].cuda().requires_grad_(True)
    upstream = case["upstream"].to(device="cuda", dtype=torch.bfloat16)
    scale = float(case["scale"])

    q = NONNEG_ACT2FN[feature_map](q_pre)
    k = NONNEG_ACT2FN[feature_map](k_pre)
    assert torch.isfinite(q).all() and torch.isfinite(k).all()
    assert (q >= 0).all() and (k >= 0).all()
    if feature_map == "relu" and scenario == "activation_tails_sparse_routes":
        assert bool((q == 0).any()) and bool((q > 0).any())
        assert bool((k == 0).any()) and bool((k > 0).any())
    if feature_map in ("exp", "1+elu") and scenario == "activation_tails_sparse_routes":
        fp32_tiny = torch.finfo(torch.float32).tiny
        assert bool((q == 0).any()) and bool((k == 0).any())
        assert bool(((q > 0) & (q < fp32_tiny)).any())
        assert bool(((k > 0) & (k < fp32_tiny)).any())
    if feature_map == "relu" and scenario == "zero_or_tiny_features":
        assert torch.count_nonzero(q) == 0
        assert torch.count_nonzero(k) == 0

    output = structural_zero_log_prefill(
        q,
        k,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=scale,
    )
    actual_gradients = torch.autograd.grad(
        torch.sum(output * upstream),
        (q_pre, k_pre, value, raw_gate, attention_mean, attention_log),
    )
    reference, expected_gradients = _fp64_reference(
        feature_map,
        q_pre,
        k_pre,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        upstream,
        scale=scale,
    )

    assert torch.isfinite(output).all() and torch.isfinite(reference).all()
    torch.testing.assert_close(
        output.double(), reference, rtol=2e-2, atol=5e-3
    )
    low, low_grads, _ = _activated_baseline(
        feature_map, q_pre, k_pre, value, raw_gate, route, attention_mean, attention_log, upstream, scale,
    )
    _check_policy(precision_policy, output, actual_gradients, reference, expected_gradients, low, low_grads)
    names = ("dq_pre", "dk_pre", "dv", "dgate", "dattention_mean", "dattention_log")
    tolerances = (
        (3e-2, 8e-3),
        (3e-2, 8e-3),
        (2e-2, 5e-3),
        (3e-2, 8e-3),
        (2e-2, 5e-3),
        (3e-2, 8e-3),
    )
    for name, actual, expected, (rtol, atol) in zip(
        names, actual_gradients, expected_gradients, tolerances
    ):
        assert torch.isfinite(actual).all(), f"{name} is non-finite"
        assert torch.isfinite(expected).all(), f"reference {name} is non-finite"
        try:
            torch.testing.assert_close(
                actual.double(),
                expected,
                rtol=rtol,
                atol=atol,
                msg=lambda message: f"{feature_map}/{scenario}/{name}: {message}",
            )
        except AssertionError as error:
            difference = torch.abs(actual.double() - expected)
            index = tuple(
                int(lane)
                for lane in torch.unravel_index(
                    torch.argmax(difference), difference.shape
                )
            )
            raise AssertionError(
                f"{feature_map}/{scenario}/{name} max-error index={index}, "
                f"actual={actual[index].item():.9e}, "
                f"expected={expected[index].item():.9e}, "
                f"absolute_error={difference[index].item():.9e}"
            ) from error

    assert torch.count_nonzero(actual_gradients[1][~route]) == 0
    assert torch.count_nonzero(actual_gradients[2][~route]) == 0
    if feature_map == "relu":
        assert torch.count_nonzero(actual_gradients[0][q_pre <= 0]) == 0
        assert torch.count_nonzero(actual_gradients[1][k_pre <= 0]) == 0
    if feature_map in ("exp", "1+elu") and scenario == "activation_tails_sparse_routes":
        assert torch.count_nonzero(actual_gradients[0][q_pre == -120.0]) == 0
        assert torch.count_nonzero(actual_gradients[1][k_pre == -120.0]) == 0

    if scenario == "all_attention":
        torch.testing.assert_close(output, attention_mean, rtol=0, atol=0)
        for gradient in actual_gradients[:4]:
            assert torch.count_nonzero(gradient) == 0
        torch.testing.assert_close(actual_gradients[4], upstream, rtol=0, atol=0)
        assert torch.count_nonzero(actual_gradients[5]) == 0
    if scenario == "all_linear":
        assert torch.count_nonzero(actual_gradients[4]) == 0
        assert torch.count_nonzero(actual_gradients[5]) == 0
    if scenario == "no_branch_mass_rows":
        no_mass = torch.zeros_like(attention_log, dtype=torch.bool)
        no_mass[:, ::2] = True
        torch.testing.assert_close(
            output[no_mass], torch.zeros_like(output[no_mass]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            output[~no_mass], attention_mean[~no_mass], rtol=0, atol=0
        )
        for gradient in actual_gradients[:4]:
            assert torch.count_nonzero(gradient) == 0
        torch.testing.assert_close(
            actual_gradients[4][no_mass],
            torch.zeros_like(actual_gradients[4][no_mass]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            actual_gradients[4][~no_mass], upstream[~no_mass], rtol=0, atol=0
        )
        assert torch.count_nonzero(actual_gradients[5]) == 0
    if feature_map == "relu" and scenario == "zero_or_tiny_features":
        torch.testing.assert_close(output, attention_mean, rtol=0, atol=0)
        for gradient in actual_gradients[:4]:
            assert torch.count_nonzero(gradient) == 0
    if feature_map != "relu" and scenario == "zero_or_tiny_features":
        assert torch.count_nonzero(actual_gradients[4]) == 0
        assert torch.count_nonzero(actual_gradients[5]) == 0
    if scenario == "empty_live_empty_chunks":
        assert torch.count_nonzero(actual_gradients[0][:, :64]) == 0


def _assert_strict_log_feature_all_linear_case(
    *,
    feature_map: str,
    q_values: tuple[float, float],
    k_values: tuple[float, float],
    expected_dk_lane_factors: tuple[float, float] = (0.5, 0.5),
    prefill,
    precision_policy,
) -> None:
    """Compare a numerically erased positive dot with its exact FP64 VJP."""

    B, T, H, D, V = 1, 64, 1, 2, 1
    q_preactivation = (
        torch.tensor(
            q_values,
            device="cuda",
            dtype=torch.bfloat16,
        )
        .reshape(1, 1, 1, D)
        .expand(B, T, H, D)
        .clone()
        .requires_grad_(True)
    )
    k_preactivation = (
        torch.tensor(
            k_values,
            device="cuda",
            dtype=torch.bfloat16,
        )
        .reshape(1, 1, 1, D)
        .expand(B, T, H, D)
        .clone()
        .requires_grad_(True)
    )
    if feature_map == "1+elu":
        q_log = one_plus_elu_log_feature(q_preactivation)
        k_log = one_plus_elu_log_feature(k_preactivation)
    else:
        q_log = q_preactivation
        k_log = k_preactivation
    value = torch.arange(
        T,
        device="cuda",
        dtype=torch.bfloat16,
    ).reshape(B, T, H, V).requires_grad_(True)
    raw_gate = torch.zeros(
        (B, T, H),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    route = torch.ones((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = torch.zeros(
        (B, T, H, V),
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    attention_log = torch.full(
        (B, T, H),
        -torch.inf,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    upstream = torch.zeros(
        (B, T, H, V),
        device="cuda",
        dtype=torch.bfloat16,
    )
    upstream[:, -1] = 1.0

    if feature_map == "exp":
        lossy_q = torch.exp(
            q_preactivation.float()
            - q_preactivation.float().amax(dim=-1, keepdim=True)
        ).to(q_preactivation.dtype)
        lossy_k = torch.exp(
            k_preactivation.float()
            - k_preactivation.float().amax(dim=-1, keepdim=True)
        ).to(k_preactivation.dtype)
    else:
        lossy_q = NONNEG_ACT2FN[feature_map](q_preactivation)
        lossy_k = NONNEG_ACT2FN[feature_map](k_preactivation)
    assert torch.count_nonzero(lossy_q * lossy_k) == 0

    output = prefill(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=1.0,
    )
    actual_gradients = torch.autograd.grad(
        output,
        (
            q_preactivation,
            k_preactivation,
            value,
            raw_gate,
            attention_mean,
            attention_log,
        ),
        grad_outputs=upstream,
    )
    reference, expected_gradients = _fp64_reference(
        feature_map,
        q_preactivation,
        k_preactivation,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        upstream,
        scale=1.0,
    )

    expected_output = (
        torch.arange(T, device="cuda", dtype=torch.float64) / 2.0
    ).reshape(B, T, H, V)
    low, low_grads = low_precision_feature_reference(
        feature_map, q_preactivation, k_preactivation, value, raw_gate, route,
        attention_mean, attention_log, upstream, scale=1.0,
    )
    _check_policy(precision_policy, output, actual_gradients, reference, expected_gradients, low, low_grads)
    torch.testing.assert_close(reference, expected_output, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(
        reference[:, -1],
        torch.full_like(reference[:, -1], 31.5),
        rtol=0.0,
        atol=1e-12,
    )
    torch.testing.assert_close(
        expected_gradients[2],
        torch.full_like(expected_gradients[2], 1.0 / T),
        rtol=0.0,
        atol=1e-12,
    )
    expected_dk = (
        (torch.arange(T, device="cuda", dtype=torch.float64) - 31.5)
        / T
    ).reshape(B, T, H, 1) * torch.tensor(
        expected_dk_lane_factors,
        device="cuda",
        dtype=torch.float64,
    ).reshape(1, 1, 1, D)
    torch.testing.assert_close(
        expected_gradients[1],
        expected_dk,
        rtol=0.0,
        atol=1e-12,
    )
    torch.testing.assert_close(
        expected_gradients[0],
        torch.zeros_like(expected_gradients[0]),
        rtol=0.0,
        atol=1e-12,
    )

    assert torch.isfinite(output).all()
    torch.testing.assert_close(
        output.double(),
        reference,
        rtol=2e-2,
        atol=5e-3,
    )
    tolerances = (
        (3e-2, 8e-3),
        (3e-2, 8e-3),
        (2e-2, 5e-3),
        (3e-2, 8e-3),
        (2e-2, 5e-3),
        (3e-2, 8e-3),
    )
    names = (
        "dq_preactivation",
        "dk_preactivation",
        "dv",
        "dgate",
        "dattention_mean",
        "dattention_log",
    )
    for name, actual, expected, (rtol, atol) in zip(
        names,
        actual_gradients,
        expected_gradients,
        tolerances,
    ):
        assert torch.isfinite(actual).all(), f"{name} is non-finite"
        torch.testing.assert_close(
            actual.double(),
            expected,
            rtol=rtol,
            atol=atol,
            msg=lambda message, gradient_name=name: (
                f"{feature_map}/{gradient_name}: {message}"
            ),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
def test_exp_disjoint_extrema_keep_strictly_positive_linear_mass_and_vjp(precision_policy):
    """Independent q/k maxima must not erase their finite EXP overlap."""

    _assert_strict_log_feature_all_linear_case(
        precision_policy=precision_policy,
        feature_map="exp",
        q_values=(100.0, -100.0),
        k_values=(-100.0, 100.0),
        prefill=normalized_ark_log_feature_prefill,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
def test_one_plus_elu_all_underflow_keeps_strictly_positive_linear_mass_and_vjp(precision_policy):
    """Finite negative 1+ELU tails remain live in log-feature coordinates."""

    _assert_strict_log_feature_all_linear_case(
        precision_policy=precision_policy,
        feature_map="1+elu",
        q_values=(-120.0, -120.0),
        k_values=(-120.0, -120.0),
        prefill=normalized_ark_log_feature_prefill,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
def test_one_plus_elu_mixed_branches_keep_disjoint_positive_mass_and_vjp(precision_policy):
    """Negative EXP tails and positive log1p lanes share one stable dot."""

    _assert_strict_log_feature_all_linear_case(
        precision_policy=precision_policy,
        feature_map="1+elu",
        q_values=(-120.0, 3.0),
        k_values=(2.0, -120.0),
        expected_dk_lane_factors=(1.0 / 7.0, 4.0 / 7.0),
        prefill=normalized_ark_log_feature_prefill,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("feature_map", ["exp", "1+elu"])
def test_strict_log_feature_balance_gqa_routes_gate_and_packed_attention_match_fp64(
    feature_map: str,
    precision_policy: PrecisionPolicy,
):
    """Balance must ignore unrouted extrema and preserve gate-corrected GQA."""

    B, T, HS, G, D, V = 1, 128, 2, 2, 2, 3
    HQ = HS * G
    dtype = torch.bfloat16
    if feature_map == "exp":
        q_pairs = ((100.0, -100.0), (-100.0, 100.0))
        k_pairs = ((-100.0, 100.0), (100.0, -100.0))
        unrouted_pair = (10000.0, -10000.0)
    else:
        q_pairs = ((-100.0, 1.0e30), (1.0e30, -100.0))
        k_pairs = ((1.0e30, -100.0), (-100.0, 1.0e30))
        unrouted_pair = (1.0e35, -120.0)

    q_pre = torch.empty((B, T, HS, G, D), device="cuda", dtype=dtype)
    k_pre = torch.empty((B, T, HS, D), device="cuda", dtype=dtype)
    for state_head in range(HS):
        q_pre[:, :, state_head] = torch.tensor(
            q_pairs[state_head],
            device="cuda",
            dtype=dtype,
        )
        k_pre[:, :, state_head] = torch.tensor(
            k_pairs[state_head],
            device="cuda",
            dtype=dtype,
        )
    q_pre = q_pre.reshape(B, T, HQ, D).requires_grad_(True)
    k_pre[:, 5, 0] = torch.tensor(
        unrouted_pair,
        device="cuda",
        dtype=dtype,
    )
    k_pre = k_pre.requires_grad_(True)

    route = torch.zeros((B, T, HS), device="cuda", dtype=torch.bool)
    route[:, ::4] = True
    route[:, [0, 63, 64, 127]] = True
    route[:, 5] = False
    raw_gate = _pattern(
        [0.0, -0.01, -0.2, -1.0],
        (B, T, HS),
        offset=1,
    ).cuda()
    raw_gate[:, 0] = 0.0
    raw_gate.requires_grad_(True)
    generator = torch.Generator(device="cuda").manual_seed(
        31800 + int(feature_map == "1+elu")
    )
    value = torch.randn(
        (B, T, HS, V),
        device="cuda",
        dtype=dtype,
        generator=generator,
    ).requires_grad_(True)
    attention_mean = torch.randn(
        (B, T, HQ, V),
        device="cuda",
        dtype=dtype,
        generator=generator,
    ).requires_grad_(True)
    attention_log = _pattern(
        [-8.0, 0.0, 8.0],
        (B, T, HQ),
        offset=2,
    ).cuda().requires_grad_(True)
    upstream = torch.randn(
        (B, T, HQ, V),
        device="cuda",
        dtype=dtype,
        generator=generator,
    )

    q_log = _strict_log_feature_with_storage_policy(feature_map, q_pre)
    k_log = _strict_log_feature_with_storage_policy(feature_map, k_pre)
    shifted_q = torch.exp(
        q_log.float() - q_log.float().amax(dim=-1, keepdim=True)
    ).to(dtype)
    shifted_k = torch.exp(
        k_log.float() - k_log.float().amax(dim=-1, keepdim=True)
    ).to(dtype)
    first_score = torch.einsum(
        "bsgd,bsd->bsg",
        shifted_q[:, 0].reshape(B, HS, G, D),
        shifted_k[:, 0],
    )
    assert torch.count_nonzero(first_score) == 0

    output = normalized_ark_log_feature_prefill(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=0.125,
    )
    actual_gradients = torch.autograd.grad(
        torch.sum(output.float() * upstream.float()),
        (q_pre, k_pre, value, raw_gate, attention_mean, attention_log),
    )
    reference, expected_gradients = _fp64_reference(
        feature_map,
        q_pre,
        k_pre,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        upstream,
        scale=0.125,
    )
    baseline = None
    baseline_gradients: tuple[torch.Tensor | None, ...] = (None,) * 6
    if precision_policy.requires_baseline("forward"):
        baseline, computed_baseline_gradients = (
            low_precision_feature_reference(
                feature_map,
                q_pre,
                k_pre,
                value,
                raw_gate,
                route,
                attention_mean,
                attention_log,
                upstream,
                scale=0.125,
            )
        )
        assert computed_baseline_gradients is not None
        baseline_gradients = computed_baseline_gradients

    assert torch.isfinite(output).all()
    precision_policy.assert_close(
        output.double(),
        reference,
        kind="forward",
        baseline=baseline,
    )
    for name, actual, expected, baseline_gradient in zip(
        ("dq", "dk", "dv", "dgate", "dattention_mean", "dattention_log"),
        actual_gradients,
        expected_gradients,
        baseline_gradients,
    ):
        assert torch.isfinite(actual).all(), f"{name} is non-finite"
        precision_policy.assert_close(
            actual.double(),
            expected,
            kind="backward",
            baseline=baseline_gradient,
            msg=lambda message, gradient_name=name: (
                f"{feature_map}/{gradient_name}: {message}"
            ),
        )
    assert torch.count_nonzero(actual_gradients[1][~route]) == 0
    assert torch.count_nonzero(actual_gradients[2][~route]) == 0
    assert torch.count_nonzero(actual_gradients[1][:, 5]) == 0


def _make_strict_causal_prefix_future_extrema_case():
    """Production-shaped EXP logs whose early positive dot is storage-erased.

    The first routed key and the second query have disjoint row maxima.  A later
    routed token supplies the same per-coordinate maxima to Q and K, so the
    sequence-wide reciprocal balance is the identity.  The early exact EXP dot
    remains finite and strictly positive, but independently shifted BF16 Q/K
    retain disjoint coordinate support.
    """

    B, T, HS, G, D, V = 1, 64, 4, 8, 128, 4
    HQ = HS * G
    dtype = torch.bfloat16
    focus_state_head = HS - 1
    focus_query_heads = slice(focus_state_head * G, (focus_state_head + 1) * G)
    low, high = -100.0, 100.0

    q_log = torch.zeros((B, T, HQ, D), device="cuda", dtype=dtype)
    k_log = torch.zeros((B, T, HS, D), device="cuda", dtype=dtype)

    # Keep the first routed target live, then make the next causal query's
    # retained coordinate disjoint from its only routed source.
    q_log[:, 0, focus_query_heads] = low
    q_log[:, 0, focus_query_heads, 1] = high
    q_log[:, 1, focus_query_heads] = low
    q_log[:, 1, focus_query_heads, 0] = high
    k_log[:, 0, focus_state_head] = low
    k_log[:, 0, focus_state_head, 1] = high

    # These future extrema make the full-sequence per-coordinate Q/K maxima
    # equal.  They must not determine whether the earlier causal prefix lives.
    q_log[:, -1, focus_query_heads] = high
    k_log[:, -1, focus_state_head] = high
    q_log.requires_grad_(True)
    k_log.requires_grad_(True)

    route = torch.zeros((B, T, HS), device="cuda", dtype=torch.bool)
    route[:, 0, focus_state_head] = True
    route[:, -1, focus_state_head] = True
    raw_gate = torch.zeros(
        (B, T, HS), device="cuda", dtype=torch.float32, requires_grad=True
    )
    value = (
        torch.linspace(-1.0, 1.0, T * HS * V, device="cuda")
        .reshape(B, T, HS, V)
        .to(dtype)
        .requires_grad_(True)
    )
    attention_mean = torch.zeros(
        (B, T, HQ, V), device="cuda", dtype=dtype, requires_grad=True
    )
    attention_log = torch.full(
        (B, T, HQ),
        -torch.inf,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    upstream = (
        torch.linspace(1.0, -1.0, T * HQ * V, device="cuda")
        .reshape(B, T, HQ, V)
        .to(dtype)
    )
    return {
        "q_log": q_log,
        "k_log": k_log,
        "value": value,
        "raw_gate": raw_gate,
        "route": route,
        "attention_mean": attention_mean,
        "attention_log": attention_log,
        "upstream": upstream,
        "scale": D**-0.5,
        "focus_state_head": focus_state_head,
        "focus_query_heads": tuple(
            range(focus_state_head * G, (focus_state_head + 1) * G)
        ),
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
def test_strict_log_feature_d128_causal_prefix_ignores_future_extrema(
    precision_policy: PrecisionPolicy,
):
    """Every finite strict-positive causal dot must retain finite log mass."""

    case = _make_strict_causal_prefix_future_extrema_case()
    parts = chunk_log_state_fwd_blend(
        case["q_log"],
        case["k_log"],
        case["value"],
        case["raw_gate"],
        case["route"],
        case["attention_mean"],
        case["attention_log"],
        case["scale"],
    )

    target = 1
    query_heads = list(case["focus_query_heads"])
    state_head = int(case["focus_state_head"])
    actual_log_mass = parts[2][0, target, query_heads]
    exact_log_dot = torch.logsumexp(
        case["q_log"][0, target, query_heads].double()
        + case["k_log"][0, 0, state_head].double(),
        dim=-1,
    )
    expected_log_mass = exact_log_dot + math.log(float(case["scale"]))

    assert torch.isfinite(expected_log_mass).all()
    assert torch.isfinite(actual_log_mass).all(), (
        "a future-token balance erased an earlier strictly-positive causal "
        f"branch; exact_log_mass={expected_log_mass.tolist()}, "
        f"stored_log_mass={actual_log_mass.tolist()}"
    )
    precision_policy.assert_close(
        actual_log_mass.double(),
        expected_log_mass,
        kind="log",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
def test_strict_log_feature_d128_causal_prefix_full_vjp_matches_fp64(
    precision_policy: PrecisionPolicy,
):
    """The production GQA path must preserve the heterogeneous-prefix F/B."""

    case = _make_strict_causal_prefix_future_extrema_case()
    differentiable_inputs = (
        case["q_log"],
        case["k_log"],
        case["value"],
        case["raw_gate"],
        case["attention_mean"],
        case["attention_log"],
    )
    output = normalized_ark_log_feature_prefill(
        case["q_log"],
        case["k_log"],
        case["value"],
        case["raw_gate"],
        case["route"],
        case["attention_mean"],
        case["attention_log"],
        scale=case["scale"],
    )
    actual_gradients = torch.autograd.grad(
        torch.sum(output.float() * case["upstream"].float()),
        differentiable_inputs,
    )
    reference, expected_gradients = _fp64_reference(
        "exp",
        case["q_log"],
        case["k_log"],
        case["value"],
        case["raw_gate"],
        case["route"],
        case["attention_mean"],
        case["attention_log"],
        case["upstream"],
        scale=case["scale"],
    )
    baseline = None
    baseline_gradients: tuple[torch.Tensor | None, ...] = (None,) * 6
    if precision_policy.requires_baseline("forward"):
        baseline, computed_baseline_gradients = (
            low_precision_feature_reference(
                "exp",
                case["q_log"],
                case["k_log"],
                case["value"],
                case["raw_gate"],
                case["route"],
                case["attention_mean"],
                case["attention_log"],
                case["upstream"],
                scale=case["scale"],
            )
        )
        assert computed_baseline_gradients is not None
        baseline_gradients = computed_baseline_gradients

    assert torch.isfinite(output).all()
    precision_policy.assert_close(
        output.double(),
        reference,
        kind="forward",
        baseline=baseline,
    )
    for name, actual, expected, baseline_gradient in zip(
        ("dq_log", "dk_log", "dv", "dgate", "dattention_mean", "dattention_log"),
        actual_gradients,
        expected_gradients,
        baseline_gradients,
    ):
        assert torch.isfinite(actual).all(), f"{name} is non-finite"
        assert torch.isfinite(expected).all(), f"reference {name} is non-finite"
        precision_policy.assert_close(
            actual.double(),
            expected,
            kind="backward",
            baseline=baseline_gradient,
            msg=lambda message, gradient_name=name: (
                f"heterogeneous-prefix/{gradient_name}: {message}"
            ),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("feature_map", ["exp", "1+elu"])
def test_strict_log_feature_all_packed_attention_ignores_underflowed_linear_rows(
    feature_map: str,
):
    """Absent linear state must not make irrelevant strict tails fail."""

    B, T, H, D, V = 1, 64, 1, 2, 3
    dtype = torch.bfloat16
    if feature_map == "exp":
        q_values, k_values = (100.0, -100.0), (-100.0, 100.0)
    else:
        q_values, k_values = (-100.0, 1.0e30), (1.0e30, -100.0)
    q_pre = torch.tensor(
        q_values,
        device="cuda",
        dtype=dtype,
    ).reshape(1, 1, 1, D).expand(B, T, H, D).clone().requires_grad_(True)
    k_pre = torch.tensor(
        k_values,
        device="cuda",
        dtype=dtype,
    ).reshape(1, 1, 1, D).expand(B, T, H, D).clone().requires_grad_(True)
    generator = torch.Generator(device="cuda").manual_seed(
        31820 + int(feature_map == "1+elu")
    )
    value = torch.randn(
        (B, T, H, V),
        device="cuda",
        dtype=dtype,
        generator=generator,
    ).requires_grad_(True)
    raw_gate = torch.zeros(
        (B, T, H),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    route = torch.zeros((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = torch.randn(
        (B, T, H, V),
        device="cuda",
        dtype=dtype,
        generator=generator,
    ).requires_grad_(True)
    attention_log = torch.randn(
        (B, T, H),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    ).requires_grad_(True)
    upstream = torch.randn(
        (B, T, H, V),
        device="cuda",
        dtype=dtype,
        generator=generator,
    )

    output = normalized_ark_log_feature_prefill(
        _strict_log_feature_with_storage_policy(feature_map, q_pre),
        _strict_log_feature_with_storage_policy(feature_map, k_pre),
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=1.0,
    )
    gradients = torch.autograd.grad(
        torch.sum(output.float() * upstream.float()),
        (q_pre, k_pre, value, raw_gate, attention_mean, attention_log),
    )

    torch.testing.assert_close(output, attention_mean, rtol=0.0, atol=0.0)
    for gradient in gradients[:4]:
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) == 0
    torch.testing.assert_close(
        gradients[4],
        upstream,
        rtol=0.0,
        atol=0.0,
    )
    assert torch.count_nonzero(gradients[5]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("feature_map", ["exp", "1+elu"])
def test_strict_log_feature_unrepresentable_coordinates_keep_branch_live(
    feature_map: str,
    precision_policy: PrecisionPolicy,
):
    """Negligible coordinate underflow must not reject a live linear branch."""

    B, T, H, D, V = 1, 64, 1, 2, 1
    dtype = torch.bfloat16
    if feature_map == "exp":
        first, second = (100.0, -100.0), (-100.0, 100.0)
    else:
        first, second = (-100.0, 1.0e30), (1.0e30, -100.0)
    q_pre = torch.empty(
        (B, T, H, D), device="cuda", dtype=dtype, requires_grad=False
    )
    q_pre[:, 0::2] = torch.tensor(first, device="cuda", dtype=dtype)
    q_pre[:, 1::2] = torch.tensor(second, device="cuda", dtype=dtype)
    q_pre.requires_grad_(True)
    k_pre = torch.zeros(
        (B, T, H, D), device="cuda", dtype=dtype, requires_grad=True
    )
    q_log = _strict_log_feature_with_storage_policy(feature_map, q_pre)
    k_log = _strict_log_feature_with_storage_policy(feature_map, k_pre)
    shifted_q = torch.exp(
        q_log.float() - q_log.float().amax(dim=-1, keepdim=True)
    )
    assert bool((shifted_q == 0).any())
    value = torch.linspace(
        -1.0, 1.0, T, device="cuda", dtype=dtype
    ).reshape(B, T, H, V).requires_grad_(True)
    raw_gate = torch.zeros(
        (B, T, H), device="cuda", dtype=torch.float32, requires_grad=True
    )
    route = torch.ones((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = torch.zeros((B, T, H, V), device="cuda", dtype=dtype)
    attention_log = torch.full(
        (B, T, H),
        -torch.inf,
        device="cuda",
        dtype=torch.float32,
    )

    output = normalized_ark_log_feature_prefill(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=1.0,
    )
    count = torch.arange(1, T + 1, device="cuda", dtype=torch.float64)
    expected = value.detach().double().cumsum(dim=1) / count[None, :, None, None]
    baseline = None
    if precision_policy.requires_baseline("forward"):
        baseline, _ = low_precision_feature_reference(
            feature_map,
            q_pre,
            k_pre,
            value,
            raw_gate,
            route,
            attention_mean,
            attention_log,
            None,
            scale=1.0,
        )
    precision_policy.assert_close(
        output.double(),
        expected,
        kind="forward",
        baseline=baseline,
    )
    upstream = torch.linspace(
        1.0, -1.0, T, device="cuda", dtype=dtype
    ).reshape_as(output)
    gradients = torch.autograd.grad(
        torch.sum(output * upstream),
        (q_pre, k_pre, value, raw_gate),
    )
    assert torch.isfinite(output).all()
    for gradient in gradients:
        assert torch.isfinite(gradient).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("side", ["query", "key"])
@pytest.mark.parametrize(
    "bad_value",
    [math.nan, math.inf],
    ids=["nan", "posinf"],
)
def test_strict_log_feature_nonfinite_input_fails_loudly(
    side: str,
    bad_value: float, monkeypatch):
    monkeypatch.setenv("DEBUG_MODE", "1")
    B, T, H, D, V = 1, 64, 1, 2, 1
    q_log = torch.zeros((B, T, H, D), device="cuda", dtype=torch.float32)
    k_log = torch.zeros_like(q_log)
    target = q_log if side == "query" else k_log
    target[0, 0, 0, 0] = bad_value

    with pytest.raises(RuntimeError, match="non-finite log-feature input"):
        normalized_ark_log_feature_prefill(
            q_log,
            k_log,
            torch.ones((B, T, H, V), device="cuda", dtype=torch.bfloat16),
            torch.zeros((B, T, H), device="cuda"),
            torch.ones((B, T, H), device="cuda", dtype=torch.bool),
            torch.zeros((B, T, H, V), device="cuda"),
            torch.zeros((B, T, H), device="cuda"),
            scale=1.0,
        )


def _activation_with_storage_policy(
    feature_map: str,
    preactivation: torch.Tensor,
) -> torch.Tensor:
    if preactivation.dtype == torch.float16:
        preactivation = preactivation.float()
    return NONNEG_ACT2FN[feature_map](preactivation)


def _strict_log_feature_with_storage_policy(
    feature_map: str,
    preactivation: torch.Tensor,
) -> torch.Tensor:
    """Mirror the layer's stable EXP/1+ELU log-feature construction."""

    if preactivation.dtype == torch.float16:
        preactivation = preactivation.float()
    if feature_map == "exp":
        return exp_log_feature(preactivation)
    if feature_map == "1+elu":
        return one_plus_elu_log_feature(preactivation)
    raise AssertionError(f"not a strict-positive feature map: {feature_map!r}")


def _reference_activation_vjp(
    feature_map: str,
    preactivation: torch.Tensor,
    feature_gradient: torch.Tensor,
) -> torch.Tensor:
    """Independent activation Jacobian plus the layer's storage narrowing."""

    x32 = preactivation.float()
    if feature_map == "relu":
        local_gradient32 = (x32 > 0.0).float()
    elif feature_map == "exp":
        local_gradient32 = torch.exp(x32)
    elif feature_map == "1+elu":
        local_gradient32 = torch.where(
            x32 >= 0.0,
            torch.ones_like(x32),
            torch.exp(x32),
        )
    else:
        raise AssertionError(f"unknown feature map {feature_map!r}")

    if preactivation.dtype == torch.float16:
        # This low-level operator test promotes FP16 preactivations before the
        # feature map, then narrows the completed FP32 gradient exactly once.
        return (feature_gradient.float() * local_gradient32).to(torch.float16)
    local_gradient = local_gradient32.to(preactivation.dtype)
    return feature_gradient.to(preactivation.dtype) * local_gradient


def _reduced_storage_values(feature_map: str) -> list[float]:
    if feature_map == "relu":
        return [-2.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    if feature_map == "exp":
        return [-5.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0]
    if feature_map == "1+elu":
        return [-5.0, -2.0, -1.0, 0.0, 0.1, 1.0, 2.0, 4.0]
    raise AssertionError(f"unknown feature map {feature_map!r}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize(
    "scenario",
    ("ordinary_mixed_gqa", "tail_chunk_65", "empty_live_empty_chunks"),
)
@pytest.mark.parametrize("storage_dtype", [torch.bfloat16])
@pytest.mark.parametrize("feature_map", ["exp", "1+elu"])
def test_strict_log_feature_prefill_bf16_storage_full_vjp_matches_fp64(
    feature_map: str,
    storage_dtype: torch.dtype,
    scenario: str,
    precision_policy: PrecisionPolicy,
):
    """Exercise the actual strict operator across GQA, attention mixing, and chunks."""

    case = _make_case(feature_map, scenario)
    B, T, HS, HQ, _, V = case["shape"]
    K = 33
    values = _reduced_storage_values(feature_map)
    q_pre = _pattern(values, (B, T, HQ, K), offset=0).to(
        device="cuda", dtype=storage_dtype
    ).requires_grad_(True)
    k_pre = _pattern(values, (B, T, HS, K), offset=3).to(
        device="cuda", dtype=storage_dtype
    ).requires_grad_(True)
    value = case["value"].to(
        device="cuda", dtype=storage_dtype
    ).requires_grad_(True)
    raw_gate = case["raw_gate"].cuda().requires_grad_(True)
    route = case["route"].cuda()
    attention_mean = case["attention_mean"].to(
        device="cuda", dtype=storage_dtype
    ).requires_grad_(True)
    attention_log = case["attention_log"].cuda().requires_grad_(True)
    upstream = case["upstream"].to(device="cuda", dtype=storage_dtype)
    scale = float(case["scale"])

    q_log = _strict_log_feature_with_storage_policy(feature_map, q_pre)
    k_log = _strict_log_feature_with_storage_policy(feature_map, k_pre)
    output = normalized_ark_log_feature_prefill(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=scale,
    )
    actual_gradients = torch.autograd.grad(
        torch.sum(output.float() * upstream.float()),
        (q_pre, k_pre, value, raw_gate, attention_mean, attention_log),
    )
    reference, expected_gradients = _fp64_reference(
        feature_map,
        q_pre,
        k_pre,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        upstream,
        scale=scale,
    )
    baseline = None
    baseline_gradients: tuple[torch.Tensor | None, ...] = (None,) * 6
    if precision_policy.requires_baseline("forward"):
        baseline, computed_baseline_gradients = (
            low_precision_feature_reference(
                feature_map,
                q_pre,
                k_pre,
                value,
                raw_gate,
                route,
                attention_mean,
                attention_log,
                upstream,
                scale=scale,
            )
        )
        assert computed_baseline_gradients is not None
        baseline_gradients = computed_baseline_gradients

    assert output.dtype == storage_dtype
    assert q_log.dtype == torch.float32
    assert k_log.dtype == torch.float32
    assert torch.isfinite(output).all()
    precision_policy.assert_close(
        output.double(),
        reference,
        kind="forward",
        baseline=baseline,
    )
    for name, actual, expected, baseline_gradient in zip(
        ("dq", "dk", "dv", "dgate", "dattention_mean", "dattention_log"),
        actual_gradients,
        expected_gradients,
        baseline_gradients,
    ):
        assert torch.isfinite(actual).all(), f"{name} is non-finite"
        precision_policy.assert_close(
            actual.double(),
            expected,
            kind="backward",
            baseline=baseline_gradient,
            msg=lambda message, gradient_name=name: (
                f"{feature_map}/{storage_dtype}/{scenario}/{gradient_name}: "
                f"{message}"
            ),
        )

    assert torch.count_nonzero(actual_gradients[1][~route]) == 0
    assert torch.count_nonzero(actual_gradients[2][~route]) == 0
    if scenario == "empty_live_empty_chunks":
        assert torch.count_nonzero(actual_gradients[0][:, :64]) == 0
        assert torch.count_nonzero(actual_gradients[0][:, 64:128]) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("sequence_length", [65, 128])
@pytest.mark.parametrize("storage_dtype", [torch.bfloat16])
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_feature_map_bf16_storage_forward_and_gradients_match_fp64(
    feature_map: str,
    storage_dtype: torch.dtype,
    sequence_length: int,
    precision_policy,
):
    B, T, HS, HQ, K, V = 1, sequence_length, 2, 4, 8, 8
    values = _reduced_storage_values(feature_map)
    q_pre = _pattern(values, (B, T, HQ, K), offset=0).to(
        device="cuda", dtype=storage_dtype
    ).requires_grad_(True)
    k_pre = _pattern(values, (B, T, HS, K), offset=3).to(
        device="cuda", dtype=storage_dtype
    ).requires_grad_(True)
    generator = torch.Generator().manual_seed(
        32000 + FEATURE_MAPS.index(feature_map) * 10
        + int(storage_dtype == torch.float16)
    )
    value = torch.randn(
        (B, T, HS, V), generator=generator, dtype=torch.bfloat16
    ).to(device="cuda", dtype=storage_dtype).requires_grad_(True)
    raw_gate = _pattern(
        [0.0, -0.01, -0.1, -0.2],
        (B, T, HS),
        offset=1,
    ).cuda()
    raw_gate[:, 0] = 0.0
    raw_gate.requires_grad_(True)
    route = torch.zeros((B, T, HS), device="cuda", dtype=torch.bool)
    route[:, ::3] = True
    route[:, sorted({0, min(63, T - 1), min(64, T - 1), T - 1})] = True
    attention_mean = torch.randn(
        (B, T, HQ, V), generator=generator, dtype=torch.float32
    ).to(device="cuda", dtype=storage_dtype).requires_grad_(True)
    attention_log = _pattern(
        [-8.0, 0.0, 8.0],
        (B, T, HQ),
        offset=2,
    ).cuda().requires_grad_(True)
    upstream = torch.randn(
        (B, T, HQ, V), generator=generator, dtype=torch.float32
    ).to(device="cuda", dtype=storage_dtype)

    q = _activation_with_storage_policy(feature_map, q_pre)
    k = _activation_with_storage_policy(feature_map, k_pre)
    q.retain_grad()
    k.retain_grad()
    output = structural_zero_log_prefill(
        q,
        k,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=0.125,
    )
    torch.sum(output * upstream).backward()
    assert q.grad is not None and k.grad is not None

    reference, feature_expected = _fp64_reference(
        feature_map,
        q,
        k,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        upstream,
        scale=0.125,
        features_are_activated=True,
    )
    q_pre_expected = _reference_activation_vjp(
        feature_map,
        q_pre.detach(),
        feature_expected[0],
    )
    k_pre_expected = _reference_activation_vjp(
        feature_map,
        k_pre.detach(),
        feature_expected[1],
    )

    assert output.dtype == storage_dtype
    expected_feature_dtype = (
        torch.float32 if storage_dtype == torch.float16 else torch.bfloat16
    )
    assert q.dtype == expected_feature_dtype
    assert k.dtype == expected_feature_dtype
    torch.testing.assert_close(
        output.double(), reference, rtol=5e-2, atol=3e-2
    )
    q_feature_mask = (
        q > 0
        if feature_map == "relu"
        else torch.ones_like(q, dtype=torch.bool)
    )
    k_feature_mask = (
        k > 0
        if feature_map == "relu"
        else torch.ones_like(k, dtype=torch.bool)
    )
    torch.testing.assert_close(
        q.grad[q_feature_mask].double(),
        feature_expected[0].to(q.grad.dtype)[q_feature_mask].double(),
        rtol=8e-2,
        atol=4e-2,
    )
    torch.testing.assert_close(
        k.grad[k_feature_mask].double(),
        feature_expected[1].to(k.grad.dtype)[k_feature_mask].double(),
        rtol=8e-2,
        atol=4e-2,
    )
    actual = (
        q_pre.grad,
        k_pre.grad,
        value.grad,
        raw_gate.grad,
        attention_mean.grad,
        attention_log.grad,
    )
    expected = (
        q_pre_expected,
        k_pre_expected,
        feature_expected[2].to(value.dtype),
        feature_expected[3].to(raw_gate.dtype),
        feature_expected[4].to(attention_mean.dtype),
        feature_expected[5].to(attention_log.dtype),
    )
    low, low_grads, feature_grads = _activated_baseline(
        feature_map, q_pre, k_pre, value, raw_gate, route, attention_mean, attention_log, upstream, 0.125,
    )
    _check_policy(precision_policy, output, actual, reference,
                  (q_pre_expected, k_pre_expected, *feature_expected[2:]), low, low_grads)
    for grad, ref, base, mask in zip((q.grad, k.grad), feature_expected[:2], feature_grads,
                                     (q_feature_mask, k_feature_mask)):
        if mask.any():
            precision_policy.assert_close(grad[mask], ref[mask], baseline=base[mask], kind="backward")
    for got, want in zip(actual, expected):
        assert got is not None and torch.isfinite(got).all()
        torch.testing.assert_close(
            got.double(),
            want.double(),
            rtol=8e-2,
            atol=4e-2,
        )
    assert torch.count_nonzero(k_pre.grad[~route]) == 0
    assert torch.count_nonzero(value.grad[~route]) == 0
    if feature_map == "relu":
        assert torch.count_nonzero(q_pre.grad[q_pre <= 0]) == 0
        assert torch.count_nonzero(k_pre.grad[k_pre <= 0]) == 0


def _run_nonfinite_structural_zero_prefill_check(feature_map: str) -> None:
    """Exercise the fatal device assertion in an isolated CUDA context."""

    B, T, H, K, V = 1, 64, 1, 4, 4
    if feature_map == "exp":
        preactivation = torch.full(
            (B, T, H, K), 100.0, device="cuda", dtype=torch.float32
        )
    else:
        preactivation = torch.full(
            (B, T, H, K), torch.inf, device="cuda", dtype=torch.float32
        )
    q = NONNEG_ACT2FN[feature_map](preactivation)
    k = torch.ones_like(q)
    value = torch.ones((B, T, H, V), device="cuda", dtype=torch.bfloat16)
    raw_gate = torch.zeros((B, T, H), device="cuda", dtype=torch.float32)
    route = torch.ones((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = torch.zeros((B, T, H, V), device="cuda", dtype=torch.float32)
    attention_log = torch.full(
        (B, T, H), -torch.inf, device="cuda", dtype=torch.float32
    )
    assert not torch.isfinite(q).all()
    try:
        structural_zero_log_prefill(
            q,
            k,
            value,
            raw_gate,
            route,
            attention_mean,
            attention_log,
            scale=0.5,
        )
        torch.cuda.synchronize()
    except RuntimeError as error:
        if re.search(
            "non-finite storage output|non-finite log-feature input|"
            "finite and nonnegative|device-side assert triggered",
            str(error),
        ):
            return
        raise
    raise AssertionError("nonfinite ordinary features were accepted")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_stable_feature_map_nonfinite_forward_fails_loudly(feature_map: str, monkeypatch):
    monkeypatch.setenv("DEBUG_MODE", "1")
    # Isolate invalid CUDA inputs so a device assertion cannot poison the
    # context used by the remaining precision tests in this file.
    context = mp.get_context("spawn")
    process = context.Process(
        target=_run_nonfinite_structural_zero_prefill_check,
        args=(feature_map,),
    )
    process.start()
    process.join(timeout=120)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail(f"nonfinite {feature_map} validation child timed out")
    assert process.exitcode == 0
    process.close()


def _singular_values(feature_map: str) -> list[float]:
    if feature_map == "relu":
        return [-1000.0, -1.0, 0.0, 1e-7, 1.0, 20.0, 1000.0, -20.0]
    if feature_map == "exp":
        return [-80.0, -40.0, -10.0, 0.0, 5.0, 10.0, 20.0, 40.0]
    if feature_map == "1+elu":
        return [-100.0, -40.0, -10.0, -1.0, 0.0, 1.0, 1e10, 1e19]
    raise AssertionError(f"unknown feature map {feature_map!r}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_singular_finite_feature_values_have_finite_forward_and_backward(
    feature_map: str,
):
    B, T, H, K, V = 1, 128, 1, 8, 8
    values = _singular_values(feature_map)
    q_pre = _pattern(values, (B, T, H, K), offset=0).cuda().requires_grad_(True)
    k_pre = _pattern(values, (B, T, H, K), offset=3).cuda().requires_grad_(True)
    generator = torch.Generator().manual_seed(33000 + FEATURE_MAPS.index(feature_map))
    value = torch.randn(
        (B, T, H, V), generator=generator, dtype=torch.bfloat16
    ).cuda().requires_grad_(True)
    raw_gate = _pattern(
        [0.0, -0.01, -0.5, -2.0],
        (B, T, H),
        offset=0,
    ).cuda().requires_grad_(True)
    route = torch.zeros((B, T, H), device="cuda", dtype=torch.bool)
    route[:, ::4] = True
    route[:, [0, 63, 64, 127]] = True
    attention_mean = torch.randn(
        (B, T, H, V), generator=generator, dtype=torch.float32
    ).cuda().requires_grad_(True)
    attention_log = _pattern(
        [-80.0, 0.0, 80.0],
        (B, T, H),
        offset=1,
    ).cuda().requires_grad_(True)
    upstream = torch.randn(
        (B, T, H, V), generator=generator, dtype=torch.float32
    ).cuda()
    q = NONNEG_ACT2FN[feature_map](q_pre)
    k = NONNEG_ACT2FN[feature_map](k_pre)
    assert torch.isfinite(q).all() and torch.isfinite(k).all()

    output = structural_zero_log_prefill(
        q,
        k,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=1e-4,
    )
    gradients = torch.autograd.grad(
        torch.sum(output * upstream),
        (q_pre, k_pre, value, raw_gate, attention_mean, attention_log),
    )
    assert torch.isfinite(output).all()
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert torch.count_nonzero(gradients[1][~route]) == 0
    assert torch.count_nonzero(gradients[2][~route]) == 0
    if feature_map == "relu":
        assert torch.count_nonzero(gradients[0][q_pre <= 0]) == 0
        assert torch.count_nonzero(gradients[1][k_pre <= 0]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_finite_feature_dot_overflow_is_stable_in_log_coordinates(
    feature_map: str,
):
    B, T, H, K, V = 1, 64, 1, 4, 4
    preactivation_value = 45.0 if feature_map == "exp" else 2e19
    preactivation = torch.full(
        (B, T, H, K),
        preactivation_value,
        device="cuda",
        dtype=torch.float32,
    )
    q = NONNEG_ACT2FN[feature_map](preactivation).requires_grad_()
    k = NONNEG_ACT2FN[feature_map](preactivation).requires_grad_()
    assert torch.isfinite(q).all() and torch.isfinite(k).all()
    assert torch.isinf(torch.sum(q[0, 0, 0] * k[0, 0, 0]))
    value = torch.ones(
        (B, T, H, V), device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    raw_gate = torch.zeros(
        (B, T, H), device="cuda", dtype=torch.float32, requires_grad=True
    )
    route = torch.ones((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = torch.zeros(
        (B, T, H, V), device="cuda", dtype=torch.float32, requires_grad=True
    )
    attention_log = torch.full(
        (B, T, H),
        -torch.inf,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    output = structural_zero_log_prefill(
        q,
        k,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=1.0,
    )
    output.square().mean().backward()
    tensors = (
        output,
        q.grad,
        k.grad,
        value.grad,
        raw_gate.grad,
        attention_mean.grad,
        attention_log.grad,
    )
    assert all(
        tensor is not None and torch.isfinite(tensor).all()
        for tensor in tensors
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_both_logstate_branches_empty_zero_extends_value_and_vjp(
    feature_map: str,
):
    B, T, H, K, V = 1, 64, 1, 4, 4
    q_preactivation = torch.ones(
        (B, T, H, K),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    k_preactivation = torch.ones(
        (B, T, H, K),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    q = NONNEG_ACT2FN[feature_map](q_preactivation)
    k = NONNEG_ACT2FN[feature_map](k_preactivation)
    value = torch.ones(
        (B, T, H, V),
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    raw_gate = torch.zeros(
        (B, T, H),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    route = torch.zeros((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = torch.zeros(
        (B, T, H, V),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    attention_log = torch.full(
        (B, T, H),
        -torch.inf,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    output = structural_zero_log_prefill(
        q,
        k,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=0.5,
    )
    torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=0)

    gradients = torch.autograd.grad(
        output,
        (
            q_preactivation,
            k_preactivation,
            value,
            raw_gate,
            attention_mean,
            attention_log,
        ),
        grad_outputs=torch.randn_like(output),
    )
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize(
    "storage_dtype",
    (torch.bfloat16,),
    ids=("bf16",),
)
def test_relu_all_linear_all_zero_features_and_absent_packed_attention_zero_extends(
    storage_dtype: torch.dtype,
):
    """Joint zero-denominator routing edge matches an independent FP64 oracle."""

    B, T, H, K, V = 1, 64, 1, 4, 4
    q_preactivation = torch.tensor(
        [-1000.0, -1.0, 0.0, -0.0],
        device="cuda",
        dtype=storage_dtype,
    ).reshape(1, 1, 1, K).expand(B, T, H, K).clone().requires_grad_(True)
    k_preactivation = torch.tensor(
        [0.0, -0.25, -2.0, -500.0],
        device="cuda",
        dtype=storage_dtype,
    ).reshape(1, 1, 1, K).expand(B, T, H, K).clone().requires_grad_(True)
    q = _activation_with_storage_policy("relu", q_preactivation)
    k = _activation_with_storage_policy("relu", k_preactivation)
    assert torch.count_nonzero(q) == 0
    assert torch.count_nonzero(k) == 0

    generator = torch.Generator(device="cuda").manual_seed(34791)
    value = torch.randn(
        (B, T, H, V),
        generator=generator,
        device="cuda",
        dtype=storage_dtype,
        requires_grad=True,
    )
    raw_gate = torch.zeros(
        (B, T, H),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    route = torch.ones((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = torch.randn(
        (B, T, H, V),
        generator=generator,
        device="cuda",
        dtype=storage_dtype,
        requires_grad=True,
    )
    attention_log = torch.full(
        (B, T, H),
        -torch.inf,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    upstream = torch.randn(
        (B, T, H, V),
        generator=generator,
        device="cuda",
        dtype=storage_dtype,
    )
    output = structural_zero_log_prefill(
        q,
        k,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=0.5,
    )
    reference, expected_gradients = _fp64_reference(
        "relu",
        q_preactivation,
        k_preactivation,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        upstream,
        scale=0.5,
    )
    assert output.dtype == storage_dtype
    assert torch.isfinite(output).all()
    assert torch.isfinite(reference).all()
    torch.testing.assert_close(
        output, torch.zeros_like(output), rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        reference, torch.zeros_like(reference), rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(output.double(), reference, rtol=0.0, atol=0.0)

    actual_gradients = torch.autograd.grad(
        output,
        (
            q_preactivation,
            k_preactivation,
            value,
            raw_gate,
            attention_mean,
            attention_log,
        ),
        grad_outputs=upstream,
    )
    for name, actual, expected in zip(
        ("dq", "dk", "dv", "dgate", "dattention_mean", "dattention_log"),
        actual_gradients,
        expected_gradients,
    ):
        assert torch.isfinite(actual).all(), f"{name} is non-finite"
        assert torch.isfinite(expected).all(), f"reference {name} is non-finite"
        assert torch.count_nonzero(actual) == 0
        assert torch.count_nonzero(expected) == 0
        torch.testing.assert_close(
            actual.double(),
            expected,
            rtol=0.0,
            atol=0.0,
            msg=lambda message, gradient_name=name: (
                f"{storage_dtype}/{gradient_name}: {message}"
            ),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_nonfinite_output_cotangent_fails_loudly_in_backward(
    monkeypatch, feature_map: str
):
    monkeypatch.setenv("DEBUG_MODE", "1")
    B, T, H, K, V = 1, 64, 1, 4, 4
    preactivation = torch.ones(
        (B, T, H, K),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    q = NONNEG_ACT2FN[feature_map](preactivation)
    k = NONNEG_ACT2FN[feature_map](preactivation.detach().clone().requires_grad_(True))
    value = torch.ones(
        (B, T, H, V), device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    raw_gate = torch.zeros(
        (B, T, H), device="cuda", dtype=torch.float32, requires_grad=True
    )
    route = torch.ones((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = torch.zeros(
        (B, T, H, V), device="cuda", dtype=torch.float32, requires_grad=True
    )
    attention_log = torch.zeros(
        (B, T, H), device="cuda", dtype=torch.float32, requires_grad=True
    )
    output = structural_zero_log_prefill(
        q,
        k,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=0.5,
    )
    assert torch.isfinite(output).all()

    def synchronous_validation(values, message):
        if not all(bool(torch.isfinite(value).all()) for value in values):
            raise RuntimeError(message)
        return values

    monkeypatch.setattr(
        "fla.ops.ark.log_state_recurrence.chunk._assert_finite_tensors_async",
        synchronous_validation,
    )
    with pytest.raises(RuntimeError, match="non-finite output cotangent"):
        output.backward(torch.full_like(output, torch.inf))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stable feature-map kernels require CUDA')
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_task_shape_feature_map_forward_backward_is_finite(feature_map: str):
    B, T, HS, HQ, K, V = 1, 8192, 4, 32, 128, 128
    generator = torch.Generator(device="cuda").manual_seed(
        34000 + FEATURE_MAPS.index(feature_map)
    )
    q_pre = 0.75 * torch.randn(
        (B, T, HQ, K),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    k_pre = 0.75 * torch.randn(
        (B, T, HS, K),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    q_pre.requires_grad_(True)
    k_pre.requires_grad_(True)
    if feature_map == "relu":
        q = NONNEG_ACT2FN[feature_map](q_pre)
        k = NONNEG_ACT2FN[feature_map](k_pre)
    else:
        q = _strict_log_feature_with_storage_policy(feature_map, q_pre)
        k = _strict_log_feature_with_storage_policy(feature_map, k_pre)
    value = torch.randn(
        (B, T, HS, V),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).requires_grad_(True)
    raw_gate = -0.1 * torch.rand(
        (B, T, HS),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    raw_gate[:, 0] = 0.0
    raw_gate.requires_grad_(True)
    token = torch.arange(T, device="cuda")[:, None]
    head = torch.arange(HS, device="cuda")[None, :]
    route = ((token + head) % 3 != 0)[None]
    route[:, [0, 63, 64, 127, T - 1]] = True
    attention_mean = torch.randn(
        (B, T, HQ, V),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).requires_grad_(True)
    attention_log = (
        2.0
        * torch.randn(
            (B, T, HQ),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
    ).requires_grad_(True)
    upstream = torch.randn(
        (B, T, HQ, V),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    assert q.shape == (1, 8192, 32, 128)
    assert k.shape == (1, 8192, 4, 128)
    assert torch.isfinite(q).all() and torch.isfinite(k).all()
    if feature_map == "relu":
        assert bool((q == 0).any()) and bool((k == 0).any())

    prefill = (
        structural_zero_log_prefill
        if feature_map == "relu"
        else normalized_ark_log_feature_prefill
    )
    output = prefill(
        q,
        k,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=0.125,
    )
    gradients = torch.autograd.grad(
        torch.mean(output.float() * upstream.float()),
        (q_pre, k_pre, value, raw_gate, attention_mean, attention_log),
    )
    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert torch.count_nonzero(gradients[1][~route]) == 0
    assert torch.count_nonzero(gradients[2][~route]) == 0
    if feature_map == "relu":
        assert torch.count_nonzero(gradients[0][q_pre <= 0]) == 0
        assert torch.count_nonzero(gradients[1][k_pre <= 0]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_fused_log_elu_noncontiguous_and_higher_order(dtype):
    x = torch.tensor(
        [[-1000.0, -2.0, -0.25], [0.25, 2.0, 1000.0]], device="cuda", dtype=dtype
    ).T.requires_grad_()
    y = one_plus_elu_log_feature(x)
    reference = torch.where(
        x >= 0, torch.log1p(torch.where(x >= 0, x, 0).to(y.dtype)), x.to(y.dtype)
    )
    torch.testing.assert_close(y, reference, atol=0, rtol=0)
    (gradient,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    # The existing VJP multiplies by a rounded reciprocal. Differentiate
    # that same contract: log1p autograd uses division, whose Hessian can
    # differ by one FP32 ULP despite an identical first derivative.
    work = x.to(y.dtype)
    reference_gradient = torch.where(
        work >= 0, torch.where(work >= 0, 1 + work, 1).reciprocal(), 1
    ).to(dtype)
    torch.testing.assert_close(gradient, reference_gradient, atol=0, rtol=0)
    # CPU/FP64 fallback retains its existing autograd contract. The fused
    # branch must keep the original strided input connected for grad-grad.
    if dtype != torch.float64:
        (second,) = torch.autograd.grad(gradient.sum(), x)
        (reference_second,) = torch.autograd.grad(reference_gradient.sum(), x)
        torch.testing.assert_close(second, reference_second, atol=0, rtol=0)
