"""CUDA coverage for the stable Ark auxiliary log-feature contraction.

These tests call :func:`log_positive_feature_dot_from_preactivations` directly.
Consequently, every non-skipped test exercises the Triton implementation
rather than the eager reference in ``tests/ops/auxiliary_reference.py``.

The numerical oracle starts from the already-quantized input tensors, promotes
those exact values to FP64, and differentiates the full log-sum-exp expression.
This distinguishes kernel error from BF16/FP16 input quantization.
"""

from __future__ import annotations

import math
import os

import pytest
import torch

from fla.ops.ark.auxiliary.positive_feature_log_dot import (
    log_positive_feature_dot_from_preactivations,
)

from tests.ops.auxiliary_reference import _fp32_sum
from tests.precision_policy import PrecisionPolicy


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="the auxiliary log-feature kernel is CUDA/Triton-only",
)

DTYPES = (torch.float32, torch.bfloat16, torch.float16)
FEATURE_MAPS = ("exp", "1+elu")
PRODUCTION_DIRECT_MAX_MS = {
    "exp": 250.0,
    "1+elu": 350.0,
}
PRODUCTION_MAX_PEAK_GIB = 1.5

EXP_SCENARIOS = (
    "ordinary",
    "aligned_raw_dot_overflow",
    "beyond_exp_range",
    "disjoint_extrema",
    "deep_negative_tails",
    "huge_common_ties",
    "single_winner",
    "repeated_ties",
)
ONE_PLUS_ELU_SCENARIOS = (
    "ordinary",
    "mixed_kink",
    "huge_positive_raw_dot_overflow",
    "disjoint_extrema",
    "deep_negative_tails",
    "single_winner",
    "repeated_ties",
)
SCENARIOS = tuple(
    pytest.param("exp", scenario, id=f"exp-{scenario}")
    for scenario in EXP_SCENARIOS
) + tuple(
    pytest.param("1+elu", scenario, id=f"1elu-{scenario}")
    for scenario in ONE_PLUS_ELU_SCENARIOS
)

D_BOUNDARIES = (1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256)
T_TILE_BOUNDARIES = (
    # Base token tile is 32 for D <= 32; forward doubles it when Q >= 4.
    (8, 31),
    (8, 32),
    (8, 33),
    # Base token tile is 16 for 32 < D <= 64; forward doubles it when Q >= 4.
    (33, 15),
    (33, 16),
    (33, 17),
    # Base token tile is 8 for D > 64; forward doubles it when Q >= 4.
    (65, 7),
    (65, 8),
    (65, 9),
)


def _log_feature_fp64(value: torch.Tensor, feature_map: str) -> torch.Tensor:
    if feature_map == "exp":
        return value
    if feature_map == "1+elu":
        # The linear branch gives the exact derivative 1 at zero, independent of clamp_min.
        return torch.where(
            value <= 0.0,
            value,
            torch.log1p(value.clamp_min(0.0)),
        )
    raise AssertionError(f"unknown feature map {feature_map!r}")


def _feature_equations(
    q: torch.Tensor,
    k: torch.Tensor,
    upstream: torch.Tensor,
    scale: float,
    feature_map: str,
    *, work_dtype=torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q64 = q.detach().to(work_dtype)
    k64 = k.detach().to(work_dtype)
    q_log = _log_feature_fp64(q64, feature_map)
    k_log = _log_feature_fp64(k64, feature_map)
    pair = q_log[:, :, None] + k_log[:, None]
    maximum = pair.amax(dim=-1, keepdim=True)
    numerator = torch.exp(pair - maximum)
    denominator = numerator.sum(dim=-1, keepdim=True)
    weight = numerator / denominator
    output = (
        maximum.squeeze(-1)
        + torch.log(denominator.squeeze(-1))
        + math.log(float(scale))
    )

    weighted_upstream = upstream.to(work_dtype)[..., None] * weight
    if feature_map == "exp":
        q_jacobian = torch.ones_like(q64)
        k_jacobian = torch.ones_like(k64)
    else:
        q_jacobian = torch.where(
            q64 < 0.0,
            torch.ones_like(q64),
            1.0 / (1.0 + q64.clamp_min(0.0)),
        )
        k_jacobian = torch.where(
            k64 < 0.0,
            torch.ones_like(k64),
            1.0 / (1.0 + k64.clamp_min(0.0)),
        )
    dq = weighted_upstream.sum(dim=2) * q_jacobian
    dk = weighted_upstream.sum(dim=1) * k_jacobian
    return output, dq, dk


def _tolerances(
    dtype: torch.dtype,
) -> tuple[tuple[float, float], tuple[float, float]]:
    if dtype == torch.float32:
        return (5e-5, 5e-5), (4e-4, 5e-5)
    if dtype == torch.bfloat16:
        return (5e-4, 5e-4), (2e-2, 4e-3)
    if dtype == torch.float16:
        return (5e-4, 5e-4), (4e-3, 1e-3)
    raise AssertionError(dtype)


def _assert_fp32_output_within_ulp_envelope(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    max_ulps: int = 32,
) -> None:
    """Compare against the correctly rounded FP64 oracle without relative slack."""

    target = expected.float()
    positive = torch.full_like(target, math.inf)
    negative = torch.full_like(target, -math.inf)
    ulp = torch.maximum(
        (torch.nextafter(target, positive) - target).abs(),
        (target - torch.nextafter(target, negative)).abs(),
    )
    bound = max_ulps * ulp + 2.0e-6
    error = (actual - target).abs()
    assert bool((error <= bound).all()), (
        f"FP32 output exceeds {max_ulps} ULP envelope: "
        f"max_error={float(error.max()):.9e}, "
        f"max_bound={float(bound.max()):.9e}"
    )


def _assert_matches_fp64(
    precision_policy,
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    feature_map: str,
    scale: float = 8**-0.5,
    upstream: torch.Tensor | None = None,
    execution=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if upstream is None:
        output_shape = (
            q.shape[0],
            q.shape[1],
            k.shape[1],
            q.shape[2],
            q.shape[3],
        )
        upstream = torch.linspace(
            -1.25,
            1.75,
            math.prod(output_shape),
            dtype=torch.float32,
            device=q.device,
        ).reshape(output_shape)

    operation = lambda q, k: log_positive_feature_dot_from_preactivations(q, k, float(scale), feature_map)
    run = execution.operator(operation, (q, k)) if execution is not None else operation
    actual = run(q, k)
    dq, dk = torch.autograd.grad(
        actual,
        (q, k),
        upstream,
    )
    expected, expected_dq, expected_dk = _feature_equations(
        q,
        k,
        upstream,
        scale,
        feature_map,
    )
    low = _feature_equations(q, k, upstream, scale, feature_map, work_dtype=torch.float32)
    precision_policy.assert_close(actual.double(), expected, baseline=low[0], kind="forward")
    for got, ref, base in zip((dq, dk), (expected_dq, expected_dk), low[1:]):
        precision_policy.assert_close(got.double(), ref, baseline=base.to(got.dtype), kind="backward")
    output_tol, gradient_tol = _tolerances(q.dtype)
    torch.testing.assert_close(
        actual.double(),
        expected,
        rtol=output_tol[0],
        atol=output_tol[1],
    )
    _assert_fp32_output_within_ulp_envelope(actual, expected)
    # The custom op returns gradients in the input storage dtype.  Round the
    # FP64 oracle through that same boundary before measuring kernel error.
    for got, want in (
        (dq, expected_dq.to(q.dtype)),
        (dk, expected_dk.to(k.dtype)),
    ):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(
            got.float(),
            want.float(),
            rtol=gradient_tol[0],
            atol=gradient_tol[1],
        )
    assert actual.dtype == torch.float32
    assert actual.is_cuda and dq.is_cuda and dk.is_cuda
    return actual, dq, dk


def _direct_vjp(
    q: torch.Tensor,
    k: torch.Tensor,
    upstream: torch.Tensor,
    *,
    feature_map: str,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    output = log_positive_feature_dot_from_preactivations(q, k, float(scale), feature_map)
    dq, dk = torch.autograd.grad(output, (q, k), upstream)
    return output, dq, dk


def _large_finite(dtype: torch.dtype) -> float:
    if dtype == torch.float16:
        return 300.0
    return 1.0e20


def _huge_log_value(dtype: torch.dtype) -> float:
    if dtype == torch.float16:
        return 30_000.0
    return 1.0e20


def _vectors_for_scenario(
    feature_map: str,
    scenario: str,
    dtype: torch.dtype,
) -> tuple[list[float], list[float]]:
    if feature_map == "exp":
        if scenario == "aligned_raw_dot_overflow":
            return (
                [45.0, -20.0, -20.0, -20.0, -20.0, -20.0, -20.0, -20.0],
                [45.0, -20.0, -20.0, -20.0, -20.0, -20.0, -20.0, -20.0],
            )
        if scenario == "beyond_exp_range":
            return (
                [100.0, -20.0, -40.0, -80.0, -100.0, -120.0, -160.0, -200.0],
                [100.0, -30.0, -50.0, -70.0, -90.0, -110.0, -150.0, -190.0],
            )
        if scenario == "disjoint_extrema":
            return (
                [0.0, -100.0, -200.0, -200.0, -300.0, -300.0, -400.0, -400.0],
                [-100.0, 0.0, -200.0, -200.0, -300.0, -300.0, -400.0, -400.0],
            )
        if scenario == "deep_negative_tails":
            return (
                [-1000.0, -1001.0, -1010.0, -1100.0, -1200.0, -1300.0, -1400.0, -1500.0],
                [-1200.0, -1100.0, -1002.0, -1003.0, -1300.0, -1400.0, -1500.0, -1600.0],
            )
        if scenario == "huge_common_ties":
            value = _huge_log_value(dtype)
            return [value] * 8, [value] * 8
        if scenario == "single_winner":
            value = 500.0 if dtype != torch.float16 else 100.0
            return [value] + [-value] * 7, [value] + [-value] * 7
        if scenario == "repeated_ties":
            return (
                [12.0, 12.0, 12.0, -100.0, -100.0, -100.0, -100.0, -100.0],
                [9.0, 9.0, 9.0, -100.0, -100.0, -100.0, -100.0, -100.0],
            )
    elif feature_map == "1+elu":
        if scenario == "mixed_kink":
            tiny = 2.0**-12
            return (
                [-4.0, -1.0, -tiny, -0.0, 0.0, tiny, 0.5, 4.0],
                [4.0, 0.5, tiny, 0.0, -0.0, -tiny, -1.0, -4.0],
            )
        if scenario == "huge_positive_raw_dot_overflow":
            value = _large_finite(dtype)
            return (
                [value, value, 3.0, 1.0, 0.0, -1.0, -20.0, -100.0],
                [value, value, 2.0, 0.5, 0.0, -2.0, -30.0, -120.0],
            )
        if scenario == "disjoint_extrema":
            return (
                [0.0, -100.0, -200.0, -200.0, -300.0, -300.0, -400.0, -400.0],
                [-100.0, 0.0, -200.0, -200.0, -300.0, -300.0, -400.0, -400.0],
            )
        if scenario == "deep_negative_tails":
            return (
                [-1000.0, -1001.0, -1010.0, -1100.0, -1200.0, -1300.0, -1400.0, -1500.0],
                [-1200.0, -1100.0, -1002.0, -1003.0, -1300.0, -1400.0, -1500.0, -1600.0],
            )
        if scenario == "single_winner":
            value = _large_finite(dtype)
            return [value] + [-1000.0] * 7, [value] + [-1000.0] * 7
        if scenario == "repeated_ties":
            return (
                [20.0, 20.0, 20.0, -100.0, -100.0, -100.0, -100.0, -100.0],
                [20.0, 20.0, 20.0, -100.0, -100.0, -100.0, -100.0, -100.0],
            )
    if scenario == "ordinary":
        return (
            [-3.0, -1.5, -0.25, 0.0, 0.2, 1.0, 2.0, 4.0],
            [2.5, -2.0, 0.5, -0.1, 3.0, -4.0, 1.5, 0.0],
        )
    raise AssertionError((feature_map, scenario, dtype))


def _scenario_inputs(
    feature_map: str,
    scenario: str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_values, k_values = _vectors_for_scenario(feature_map, scenario, dtype)
    q = torch.tensor(q_values, dtype=dtype, device="cuda").reshape(1, 1, 1, 1, 8)
    k = torch.tensor(k_values, dtype=dtype, device="cuda").reshape(1, 1, 1, 1, 8)
    # Different Q/T/G rows exercise accumulation in both backward kernels
    # without changing the intended feature-axis construction.
    q = q.expand(1, 2, 1, 2, 8).clone().requires_grad_(True)
    k = k.expand(1, 7, 1, 2, 8).clone().requires_grad_(True)
    return q, k


def _materialized_feature(
    value: torch.Tensor,
    feature_map: str,
) -> torch.Tensor:
    value32 = value.float()
    if feature_map == "exp":
        result = torch.exp(value32)
    else:
        result = torch.where(
            value32 >= 0.0,
            1.0 + value32,
            torch.exp(value32),
        )
    return result.to(value.dtype)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: str(dtype).split(".")[-1])
@pytest.mark.parametrize(("feature_map", "scenario"), SCENARIOS)
def test_log_feature_aux_extremes_match_quantized_fp64(precision_policy,
    feature_map: str,
    scenario: str,
    dtype: torch.dtype,
    ark_execution,
):
    q, k = _scenario_inputs(feature_map, scenario, dtype)

    if scenario in (
        "aligned_raw_dot_overflow",
        "huge_positive_raw_dot_overflow",
    ):
        q_feature = _materialized_feature(q, feature_map)
        k_feature = _materialized_feature(k, feature_map)
        raw_dot = torch.sum(
            q_feature[:, :, None] * k_feature[:, None],
            dim=-1,
        )
        assert torch.isinf(raw_dot).any(), (
            "the regression construction no longer overflows the decomposed "
            "raw feature dot"
        )
    if scenario == "beyond_exp_range":
        assert torch.isinf(_materialized_feature(q, "exp")).any()
        assert torch.isinf(_materialized_feature(k, "exp")).any()

    _assert_matches_fp64(precision_policy, q, k, feature_map=feature_map, execution=ark_execution)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: str(dtype).split(".")[-1])
def test_one_plus_elu_log1p_near_zero_is_not_rounded_away(precision_policy, dtype: torch.dtype):
    # All three values make FP32 (1 + x) round to exactly 1.  The kernel's
    # compensated log1p must nevertheless preserve the positive log-feature.
    tiny = {
        torch.float32: 2.0**-25,
        torch.bfloat16: 2.0**-25,
        torch.float16: 2.0**-24,
    }[dtype]
    q = torch.tensor(
        [[[[[tiny]]]]],
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    k = torch.zeros(
        (1, 1, 1, 1, 1),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    actual, _, _ = _assert_matches_fp64(precision_policy,
        q,
        k,
        feature_map="1+elu",
        scale=1.0,
        upstream=torch.ones((1, 1, 1, 1, 1), device="cuda"),
    )
    assert float(actual.detach()) > 0.0


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: str(dtype).split(".")[-1])
@pytest.mark.parametrize("upstream_kind", ("zero", "signed"))
def test_log_feature_aux_zero_and_signed_upstream(precision_policy,
    feature_map: str,
    dtype: torch.dtype,
    upstream_kind: str,
):
    q, k = _scenario_inputs(feature_map, "ordinary", dtype)
    shape = (q.shape[0], q.shape[1], k.shape[1], q.shape[2], q.shape[3])
    if upstream_kind == "zero":
        upstream = torch.zeros(shape, dtype=torch.float32, device="cuda")
    else:
        upstream = torch.ones(shape, dtype=torch.float32, device="cuda")
        upstream[:, :, 1::2] = -1.0
    _, dq, dk = _assert_matches_fp64(precision_policy,
        q,
        k,
        feature_map=feature_map,
        upstream=upstream,
    )
    if upstream_kind == "zero":
        assert torch.count_nonzero(dq) == 0
        assert torch.count_nonzero(dk) == 0


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize(
    "scale",
    (2.0**-120, 2.0**120),
    ids=("tiny-scale", "huge-scale"),
)
def test_log_feature_aux_extreme_scale_matches_fp64(precision_policy,
    feature_map: str,
    scale: float,
):
    q, k = _scenario_inputs(feature_map, "ordinary", torch.float32)
    _assert_matches_fp64(precision_policy, q, k, feature_map=feature_map, scale=scale)


def test_exp_opposite_offset_preserves_value_and_vjp(precision_policy):
    q, k = _scenario_inputs("exp", "ordinary", torch.float32)
    shape = (q.shape[0], q.shape[1], k.shape[1], q.shape[2], q.shape[3])
    upstream = torch.linspace(
        -1.75,
        2.0,
        math.prod(shape),
        dtype=torch.float32,
        device="cuda",
    ).reshape(shape)
    scale = 8**-0.5
    original = _assert_matches_fp64(
        precision_policy,
        q,
        k,
        upstream=upstream,
        feature_map="exp",
        scale=scale,
    )

    # phi_exp(q + C) * phi_exp(k - C) is algebraically unchanged.  A power of
    # two keeps the FP32 additions/subtractions exact enough to make this a
    # strong invariance check while still being far outside the raw-EXP range.
    offset = 4096.0
    q_shifted = (q.detach() + offset).requires_grad_(True)
    k_shifted = (k.detach() - offset).requires_grad_(True)
    shifted = _assert_matches_fp64(
        precision_policy,
        q_shifted,
        k_shifted,
        upstream=upstream,
        feature_map="exp",
        scale=scale,
    )

    for got, want in zip(shifted, original):
        torch.testing.assert_close(got, want, rtol=5e-4, atol=5e-4)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: str(dtype).split(".")[-1])
def test_exp_finite_dtype_limits_cancel_before_logsumexp(precision_policy, dtype: torch.dtype):
    """Finite input limits remain valid when opposite EXP offsets cancel."""

    limit = torch.finfo(dtype).max
    q = torch.tensor(
        [limit, -limit],
        device="cuda",
        dtype=dtype,
    ).reshape(1, 1, 1, 1, 2).requires_grad_(True)
    k = torch.tensor(
        [-limit, limit],
        device="cuda",
        dtype=dtype,
    ).reshape(1, 1, 1, 1, 2).requires_grad_(True)

    output, dq, dk = _assert_matches_fp64(precision_policy,
        q,
        k,
        feature_map="exp",
        scale=1.0,
        upstream=torch.ones((1, 1, 1, 1, 1), device="cuda"),
    )
    torch.testing.assert_close(
        output,
        torch.full_like(output, math.log(2.0)),
        rtol=0.0,
        atol=2e-6,
    )
    torch.testing.assert_close(dq.float(), torch.full_like(dq.float(), 0.5))
    torch.testing.assert_close(dk.float(), torch.full_like(dk.float(), 0.5))


@pytest.mark.parametrize(
    ("feature_map", "sign"),
    (("exp", -1.0), ("exp", 1.0), ("1+elu", -1.0)),
)
def test_same_sign_finite_fp32_limits_keep_unit_vjp(
    feature_map: str,
    sign: float,
):
    """Out-of-range log values may be infinite; their exact VJP may not be NaN."""

    boundary = sign * torch.finfo(torch.float32).max
    q = torch.full(
        (1, 1, 1, 1, 1),
        boundary,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    k = torch.full_like(q, boundary, requires_grad=True)
    output = log_positive_feature_dot_from_preactivations(q, k, 1.0, feature_map)
    dq, dk = torch.autograd.grad(output, (q, k), torch.ones_like(output))

    assert torch.isinf(output).all()
    assert bool((torch.signbit(output) == (sign < 0.0)).all())
    for gradient in (dq, dk):
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(
            gradient,
            torch.ones_like(gradient),
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_log_feature_aux_simultaneous_feature_permutation_invariance(precision_policy,
    feature_map: str,
):
    q, k = _scenario_inputs(feature_map, "ordinary", torch.float32)
    shape = (q.shape[0], q.shape[1], k.shape[1], q.shape[2], q.shape[3])
    upstream = torch.linspace(
        -1.0,
        1.5,
        math.prod(shape),
        dtype=torch.float32,
        device="cuda",
    ).reshape(shape)
    scale = 8**-0.5
    output, dq, dk = _assert_matches_fp64(
        precision_policy,
        q,
        k,
        upstream=upstream,
        feature_map=feature_map,
        scale=scale,
    )
    permutation = torch.tensor(
        [5, 0, 7, 2, 1, 6, 3, 4],
        device="cuda",
        dtype=torch.int64,
    )
    q_permuted = q.detach().index_select(-1, permutation).requires_grad_(True)
    k_permuted = k.detach().index_select(-1, permutation).requires_grad_(True)
    output_permuted, dq_permuted, dk_permuted = _assert_matches_fp64(
        precision_policy,
        q_permuted,
        k_permuted,
        upstream=upstream,
        feature_map=feature_map,
        scale=scale,
    )

    torch.testing.assert_close(output_permuted, output, rtol=5e-5, atol=5e-5)
    torch.testing.assert_close(
        dq_permuted,
        dq.index_select(-1, permutation),
        rtol=4e-4,
        atol=5e-5,
    )
    torch.testing.assert_close(
        dk_permuted,
        dk.index_select(-1, permutation),
        rtol=4e-4,
        atol=5e-5,
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: str(dtype).split(".")[-1])
def test_one_plus_elu_nearest_representable_values_around_zero(precision_policy,
    dtype: torch.dtype,
):
    zero = torch.tensor(0.0, device="cuda", dtype=dtype)
    negative = torch.nextafter(
        zero,
        torch.tensor(-math.inf, device="cuda", dtype=dtype),
    )
    positive = torch.nextafter(
        zero,
        torch.tensor(math.inf, device="cuda", dtype=dtype),
    )
    assert negative < 0.0
    assert positive > 0.0
    q = torch.stack(
        (
            negative,
            torch.tensor(-0.0, device="cuda", dtype=dtype),
            torch.tensor(0.0, device="cuda", dtype=dtype),
            positive,
        )
    ).reshape(1, 1, 1, 1, 4).requires_grad_(True)
    k = torch.zeros(
        (1, 3, 1, 1, 4),
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )
    _assert_matches_fp64(precision_policy, q, k, feature_map="1+elu", scale=1.0)


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_log_feature_aux_large_finite_fp32_cotangent(precision_policy, feature_map: str):
    q, k = _scenario_inputs(feature_map, "ordinary", torch.float32)
    shape = (q.shape[0], q.shape[1], k.shape[1], q.shape[2], q.shape[3])
    upstream = torch.full(
        shape,
        1.0e30,
        dtype=torch.float32,
        device="cuda",
    )
    upstream[:, :, 1::2] *= -1.0
    _, dq, dk = _assert_matches_fp64(precision_policy,
        q,
        k,
        feature_map=feature_map,
        upstream=upstream,
    )
    assert torch.isfinite(dq).all()
    assert torch.isfinite(dk).all()
    assert max(float(dq.abs().max()), float(dk.abs().max())) > 1.0e20


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("sign", (-1.0, 1.0), ids=("negative", "positive"))
def test_max_finite_fp32_cotangent_remains_finite(precision_policy,
    feature_map: str,
    sign: float,
):
    """A unit VJP factor must not overflow a finite boundary cotangent."""

    q = torch.zeros(
        (1, 1, 1, 1, 1),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    k = torch.zeros_like(q, requires_grad=True)
    boundary = sign * torch.finfo(torch.float32).max
    upstream = torch.full(
        (1, 1, 1, 1, 1),
        boundary,
        device="cuda",
        dtype=torch.float32,
    )
    _, dq, dk = _assert_matches_fp64(precision_policy,
        q,
        k,
        feature_map=feature_map,
        scale=1.0,
        upstream=upstream,
    )
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all()
    torch.testing.assert_close(
        dq,
        torch.full_like(dq, boundary),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        dk,
        torch.full_like(dk, boundary),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize(
    "tail_gap",
    (79.5, 80.0, 80.5),
    ids=("direct-side", "switch", "log-side"),
)
@pytest.mark.parametrize("sign", (-1.0, 1.0), ids=("negative", "positive"))
def test_max_finite_cotangent_straddles_product_switch(precision_policy,
    feature_map: str,
    tail_gap: float,
    sign: float,
):
    """The direct/log-product switch must preserve a recoverable tail VJP."""

    q = torch.tensor(
        [0.0, -tail_gap],
        device="cuda",
        dtype=torch.float32,
    ).reshape(1, 1, 1, 1, 2).requires_grad_(True)
    k = torch.zeros_like(q, requires_grad=True)
    upstream = torch.full(
        (1, 1, 1, 1, 1),
        sign * torch.finfo(torch.float32).max,
        device="cuda",
        dtype=torch.float32,
    )
    _, dq, dk = _assert_matches_fp64(precision_policy,
        q,
        k,
        feature_map=feature_map,
        scale=1.0,
        upstream=upstream,
    )
    for gradient in (dq, dk):
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient[..., 1]) == gradient[..., 1].numel()


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize(
    "dtype",
    (torch.float32, torch.bfloat16),
    ids=lambda dtype: str(dtype).split(".")[-1],
)
@pytest.mark.parametrize(
    "reduction",
    ("tokens_into_dq", "queries_into_dk"),
)
def test_grouped_max_finite_cotangents_cancel_without_reduction_overflow(
    feature_map: str,
    dtype: torch.dtype,
    reduction: str,
):
    """Comparable opposite signs must cancel before FP32 reduction overflows."""

    if reduction == "tokens_into_dq":
        query_count, token_count = 1, 4
    else:
        query_count, token_count = 4, 1
    q = torch.zeros(
        (1, query_count, 1, 1, 1),
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )
    k = torch.zeros(
        (1, token_count, 1, 1, 1),
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )
    boundary = float(torch.finfo(dtype).max)
    signed = torch.tensor(
        [boundary, boundary, -boundary, -boundary],
        device="cuda",
        dtype=torch.float32,
    )
    upstream = (
        signed.reshape(1, 1, 4, 1, 1)
        if reduction == "tokens_into_dq"
        else signed.reshape(1, 4, 1, 1, 1)
    )
    output, dq, dk = _direct_vjp(
        q,
        k,
        upstream,
        feature_map=feature_map,
        scale=1.0,
    )
    assert torch.isfinite(output).all()
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all()

    expected_signed = signed.to(dtype)
    if reduction == "tokens_into_dq":
        torch.testing.assert_close(dq, torch.zeros_like(dq), rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            dk.reshape(-1),
            expected_signed,
            rtol=0.0,
            atol=0.0,
        )
    else:
        torch.testing.assert_close(dk, torch.zeros_like(dk), rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            dq.reshape(-1),
            expected_signed,
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_physical_group_one_key_gradient_cancels_max_finite_query_groups(
    feature_map: str,
):
    """The kernel must reduce logical q groups into a physical G=1 key."""

    group_count = 4
    q = torch.zeros(
        (1, 1, 1, group_count, 1),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    k_base = torch.zeros(
        (1, 1, 1, 1, 1),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    boundary = torch.finfo(torch.float32).max
    signed = torch.tensor(
        [boundary, boundary, -boundary, -boundary],
        device="cuda",
        dtype=torch.float32,
    )
    upstream = signed.reshape(1, 1, 1, 1, group_count)

    output = log_positive_feature_dot_from_preactivations(q, k_base, 1.0, feature_map)
    dq, dk_base = torch.autograd.grad(output, (q, k_base), upstream)

    assert torch.isfinite(output).all()
    assert torch.isfinite(dq).all() and torch.isfinite(dk_base).all()
    torch.testing.assert_close(
        dq.reshape(-1),
        signed,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        dk_base,
        torch.zeros_like(dk_base),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_expanded_key_view_reduces_into_base_before_group_overflow(
    feature_map: str,
):
    """A nonleaf ExpandBackward must not reintroduce an unsafe group sum."""

    group_count = 4
    q = torch.zeros(
        (1, 1, 1, group_count, 1),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    k_base = torch.zeros(
        (1, 1, 1, 1, 1),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    k = k_base.expand(1, 1, 1, group_count, 1)
    assert not k.is_leaf and k.stride(-2) == 0
    boundary = torch.finfo(torch.float32).max
    signed = torch.tensor(
        [boundary, boundary, -boundary, -boundary],
        device="cuda",
        dtype=torch.float32,
    )
    upstream = signed.reshape(1, 1, 1, 1, group_count)

    output = log_positive_feature_dot_from_preactivations(q, k, 1.0, feature_map)
    dq, dk_base = torch.autograd.grad(output, (q, k_base), upstream)

    assert torch.isfinite(output).all()
    assert torch.isfinite(dq).all() and torch.isfinite(dk_base).all()
    torch.testing.assert_close(dq.reshape(-1), signed, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        dk_base,
        torch.zeros_like(dk_base),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize(
    "cotangent_order",
    (
        "residual_first",
        "residual_between",
        "residual_last",
    ),
)
def test_physical_group_one_key_gradient_preserves_mixed_scale_residual(
    feature_map: str,
    cotangent_order: str,
):
    """A G=1 key residual must not depend on logical query-group order."""

    group_count = 4
    q = torch.zeros(
        (1, 1, 1, group_count, 1),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    k_base = torch.zeros(
        (1, 1, 1, 1, 1),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )

    boundary = float(torch.finfo(torch.float32).max)
    # Exercise the complete FP32 exponent separation: this is the audit
    # counterexample that a one-scale normalized sum loses.
    residual = 1.0
    values = {
        "residual_first": (residual, boundary, -boundary, 0.0),
        "residual_between": (boundary, residual, -boundary, 0.0),
        "residual_last": (boundary, -boundary, residual, 0.0),
    }[cotangent_order]
    signed = torch.tensor(values, device="cuda", dtype=torch.float32)
    upstream = signed.reshape(1, 1, 1, 1, group_count)

    output = log_positive_feature_dot_from_preactivations(q, k_base, 1.0, feature_map)
    dq, dk_base = torch.autograd.grad(output, (q, k_base), upstream)

    assert torch.isfinite(output).all()
    assert torch.isfinite(dq).all() and torch.isfinite(dk_base).all()
    torch.testing.assert_close(
        dq.reshape(-1),
        signed,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        dk_base,
        torch.full_like(dk_base, residual),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize(
    "reduction",
    ("tokens_into_dq", "queries_into_dk"),
)
def test_nested_exponent_cancellation_preserves_unit_residual(
    feature_map: str,
    reduction: str,
    precision_policy: PrecisionPolicy,
):
    """Two nested cancellation scales must preserve a unit residual."""

    values = torch.tensor(
        [
            1.0,
            2.0**53,
            -float(torch.finfo(torch.float32).max),
            float(torch.finfo(torch.float32).max),
            -(2.0**53),
        ],
        device="cuda",
        dtype=torch.float32,
    )
    if reduction == "tokens_into_dq":
        q = torch.zeros(
            (1, 1, 1, 1, 1),
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        k = torch.zeros(
            (1, values.numel(), 1, 1, 1),
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        upstream = values.reshape(1, 1, -1, 1, 1)
    else:
        q = torch.zeros(
            (1, values.numel(), 1, 1, 1),
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        k = torch.zeros(
            (1, 1, 1, 1, 1),
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        upstream = values.reshape(1, -1, 1, 1, 1)

    output = log_positive_feature_dot_from_preactivations(q, k, 1.0, feature_map)
    dq, dk = torch.autograd.grad(output, (q, k), upstream)

    assert torch.isfinite(output).all()
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all()
    reduced, unreduced = (dq, dk) if reduction == "tokens_into_dq" else (dk, dq)
    torch.testing.assert_close(unreduced.reshape(-1), values, rtol=0.0, atol=0.0)
    if precision_policy.name == "fixed-budget" and torch.count_nonzero(reduced).item() == 0:
        pytest.xfail("FP32 compensated reduction loses the unit residual at nested scales")
    precision_policy.assert_close(
        reduced,
        torch.ones_like(reduced),
        baseline=_fp32_sum(values, dim=0).reshape_as(reduced),
        kind="backward",
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize(
    "dtype",
    (torch.float32, torch.bfloat16),
    ids=lambda dtype: str(dtype).split(".")[-1],
)
def test_large_cotangent_rescues_softmax_tail_without_premature_underflow(precision_policy,
    feature_map: str,
    dtype: torch.dtype,
):
    # exp(-110) is below FP32's smallest subnormal, but multiplying by the
    # finite 1e38 cotangent gives a representable ~1.69e-10 VJP.  Forming the
    # softmax weight first incorrectly rounds this derivative to exact zero.
    q = torch.tensor(
        [0.0, -110.0],
        dtype=dtype,
        device="cuda",
    ).reshape(1, 1, 1, 1, 2).requires_grad_(True)
    k = torch.zeros(
        (1, 1, 1, 1, 2),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    upstream = torch.full(
        (1, 1, 1, 1, 1),
        1.0e38,
        dtype=torch.float32,
        device="cuda",
    )

    _, dq, dk = _assert_matches_fp64(
        precision_policy,
        q,
        k,
        upstream=upstream,
        feature_map=feature_map,
        scale=1.0,
    )
    _, expected_dq, expected_dk = _feature_equations(
        q,
        k,
        upstream,
        1.0,
        feature_map,
    )
    tolerance = 2e-3 if dtype == torch.bfloat16 else 2e-5
    for got, want in (
        (dq[..., 1], expected_dq.to(dtype)[..., 1]),
        (dk[..., 1], expected_dk.to(dtype)[..., 1]),
    ):
        assert torch.isfinite(got).all()
        assert torch.count_nonzero(want) == want.numel()
        assert torch.count_nonzero(got) == got.numel()
        torch.testing.assert_close(
            got.float(),
            want.float(),
            rtol=tolerance,
            atol=0.0,
        )


@pytest.mark.parametrize(
    "dtype",
    (torch.float32, torch.bfloat16),
    ids=lambda dtype: str(dtype).split(".")[-1],
)
def test_one_plus_elu_large_cotangent_rescues_subnormal_jacobian(precision_policy,
    dtype: torch.dtype,
):
    # d log(1+x)/dx is subnormal at finfo.max.  Its product with a 1e38
    # cotangent is ordinary and must not be lost by materializing 1/(1+x).
    q = torch.full(
        (1, 1, 1, 1, 1),
        torch.finfo(dtype).max,
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    k = torch.zeros(
        (1, 1, 1, 1, 1),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    upstream = torch.full(
        (1, 1, 1, 1, 1),
        1.0e38,
        dtype=torch.float32,
        device="cuda",
    )

    _, dq, _ = _assert_matches_fp64(
        precision_policy,
        q,
        k,
        upstream=upstream,
        feature_map="1+elu",
        scale=1.0,
    )
    _, expected_dq, _ = _feature_equations(
        q,
        k,
        upstream,
        1.0,
        "1+elu",
    )
    want = expected_dq.to(dtype)
    assert torch.isfinite(dq).all()
    assert torch.count_nonzero(want) == want.numel()
    assert torch.count_nonzero(dq) == dq.numel()
    torch.testing.assert_close(
        dq.float(),
        want.float(),
        rtol=2e-3 if dtype == torch.bfloat16 else 2e-5,
        atol=0.0,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_log_feature_aux_q10_direct_vjp(precision_policy, feature_map: str):
    B, Q, T, H, G, D = 1, 10, 17, 2, 4, 33
    generator = torch.Generator().manual_seed(59403)
    q = (
        1.5
        * torch.randn(
            (B, Q, H, G, D),
            generator=generator,
            dtype=torch.float32,
        )
    ).to(device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    k = (
        1.5
        * torch.randn(
            (B, T, H, G, D),
            generator=generator,
            dtype=torch.float32,
        )
    ).to(device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    _assert_matches_fp64(precision_policy,
        q,
        k,
        feature_map=feature_map,
        scale=D**-0.5,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_log_feature_aux_t8192_signed_noncontiguous_vjp_is_analytic(precision_policy,
    feature_map: str,
):
    B, Q, T, H, G, D = 1, 10, 8192, 1, 1, 128
    dtype = torch.bfloat16
    scale = D**-0.5
    q = torch.zeros(
        (B, Q, H, G, D),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    k = torch.zeros(
        (B, T, H, G, D),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    query = torch.arange(Q, device="cuda")[:, None]
    token = torch.arange(T, device="cuda")[None, :]
    signed = ((7 * query + 13 * token).remainder(17) - 8).float() / 8.0
    upstream_storage = torch.zeros(
        (B, Q, T, H, 2),
        dtype=torch.float32,
        device="cuda",
    )
    upstream_storage[..., 0] = signed.reshape(B, Q, T, H)
    upstream = upstream_storage[..., ::2]
    assert upstream.shape == (B, Q, T, H, G)
    assert not upstream.is_contiguous()

    output, dq, dk = _assert_matches_fp64(
        precision_policy,
        q,
        k,
        upstream=upstream,
        feature_map=feature_map,
        scale=scale,
    )
    expected_output = torch.full_like(
        output,
        math.log(D) + math.log(scale),
    )
    expected_dq = (
        upstream.double().sum(dim=2).unsqueeze(-1).expand(B, Q, H, G, D)
        / D
    ).to(dtype)
    expected_dk = (
        upstream.double().sum(dim=1).unsqueeze(-1).expand(B, T, H, G, D)
        / D
    ).to(dtype)

    torch.testing.assert_close(output, expected_output, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(
        dq.float(),
        expected_dq.float(),
        rtol=2e-2,
        atol=4e-3,
    )
    torch.testing.assert_close(
        dk.float(),
        expected_dk.float(),
        rtol=2e-2,
        atol=4e-3,
    )


def _boundary_inputs(
    *,
    D: int,
    T: int,
    feature_map: str,
    dtype: torch.dtype = torch.float32,
    Q: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_values = torch.linspace(-2.5, 3.0, D, dtype=torch.float32)
    k_values = torch.flip(q_values, dims=(0,))
    if feature_map == "exp":
        q_values = q_values - 0.25
        k_values = k_values + 0.125
    q = q_values.to(device="cuda", dtype=dtype).reshape(1, 1, 1, 1, D)
    k = k_values.to(device="cuda", dtype=dtype).reshape(1, 1, 1, 1, D)
    q = q.expand(1, Q, 1, 1, D).clone().requires_grad_(True)
    k = k.expand(1, T, 1, 1, D).clone().requires_grad_(True)
    return q, k


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("D", D_BOUNDARIES)
def test_log_feature_aux_feature_tile_boundaries(precision_policy,
    feature_map: str,
    D: int,
):
    # T=1 keeps the exhaustive D sweep cheap while exercising forward and both
    # backward kernels at every power-of-two lane-mask transition.
    q, k = _boundary_inputs(D=D, T=1, feature_map=feature_map)
    _assert_matches_fp64(precision_policy, q, k, feature_map=feature_map, scale=D**-0.5)


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize(
    ("D", "T"),
    T_TILE_BOUNDARIES,
    ids=lambda value: str(value),
)
def test_log_feature_aux_token_tile_tail_padding(precision_policy,
    feature_map: str,
    D: int,
    T: int,
):
    q, k = _boundary_inputs(D=D, T=T, Q=2, feature_map=feature_map)
    actual, _, _ = _assert_matches_fp64(precision_policy,
        q,
        k,
        feature_map=feature_map,
        scale=D**-0.5,
    )
    assert actual.shape[2] == T


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_log_feature_aux_noncontiguous_and_zero_stride_group(precision_policy,
    feature_map: str,
):
    B, Q, T, H, G, D = 1, 2, 17, 2, 4, 33
    generator = torch.Generator().manual_seed(59301)
    q_base = torch.randn(
        (B, Q, H, G, D * 2),
        generator=generator,
        dtype=torch.float32,
    ).to(device="cuda", dtype=torch.bfloat16)
    k_base = torch.randn(
        (B, T, H, 1, D * 2),
        generator=generator,
        dtype=torch.float32,
    ).to(device="cuda", dtype=torch.bfloat16)
    q = q_base[..., ::2].requires_grad_(True)
    k = k_base[..., ::2].expand(B, T, H, G, D).requires_grad_(True)
    assert q.stride(-1) == 2
    assert k.stride(-2) == 0

    _assert_matches_fp64(precision_policy, q, k, feature_map=feature_map, scale=D**-0.5)


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_log_feature_aux_all_outer_strides_and_noncontiguous_cotangent(precision_policy,
    feature_map: str,
):
    B, Q, T, H, G, D = 2, 2, 5, 2, 2, 33
    generator = torch.Generator().manual_seed(59377)
    q_storage = torch.randn(
        (B * 2, Q * 2, H * 2, G * 2, D),
        generator=generator,
        dtype=torch.float32,
    ).to(device="cuda", dtype=torch.bfloat16)
    k_storage = torch.randn(
        (B * 2, T * 2, H * 2, G * 2, D),
        generator=generator,
        dtype=torch.float32,
    ).to(device="cuda", dtype=torch.bfloat16)
    q = q_storage[::2, ::2, ::2, ::2].requires_grad_(True)
    k = k_storage[::2, ::2, ::2, ::2].requires_grad_(True)
    upstream_storage = torch.linspace(
        -2.0,
        2.0,
        B * Q * T * H * G * 2,
        device="cuda",
        dtype=torch.float32,
    ).reshape(B, Q, T, H, G * 2)
    upstream = upstream_storage[..., ::2]
    assert q.shape == (B, Q, H, G, D)
    assert k.shape == (B, T, H, G, D)
    assert not q.is_contiguous()
    assert not k.is_contiguous()
    assert not upstream.is_contiguous()

    _assert_matches_fp64(precision_policy,
        q,
        k,
        feature_map=feature_map,
        scale=D**-0.5,
        upstream=upstream,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_log_feature_aux_torch_compile_fullgraph(precision_policy, feature_map: str):
    q, k = _boundary_inputs(
        D=33,
        T=17,
        Q=2,
        feature_map=feature_map,
        dtype=torch.bfloat16,
    )

    def call(q_value: torch.Tensor, k_value: torch.Tensor) -> torch.Tensor:
        return log_positive_feature_dot_from_preactivations(
            q_value,
            k_value,
            33**-0.5,
            feature_map,
        )

    compiled = torch.compile(call, fullgraph=True)
    actual = compiled(q, k)
    upstream = torch.linspace(
        -1.0,
        1.0,
        actual.numel(),
        dtype=torch.float32,
        device="cuda",
    ).reshape_as(actual)
    dq, dk = torch.autograd.grad(actual, (q, k), upstream)
    expected, expected_dq, expected_dk = _feature_equations(
        q,
        k,
        upstream,
        33**-0.5,
        feature_map,
    )
    low = _feature_equations(q, k, upstream, 33**-0.5, feature_map, work_dtype=torch.float32)
    precision_policy.assert_close(actual.double(), expected, baseline=low[0], kind="forward")
    for got, ref, base in zip((dq, dk), (expected_dq, expected_dk), low[1:]):
        precision_policy.assert_close(got.double(), ref, baseline=base.to(got.dtype), kind="backward")
    output_tol, gradient_tol = _tolerances(q.dtype)
    torch.testing.assert_close(
        actual.double(),
        expected,
        rtol=output_tol[0],
        atol=output_tol[1],
    )
    for got, want in (
        (dq, expected_dq.to(q.dtype)),
        (dk, expected_dk.to(k.dtype)),
    ):
        torch.testing.assert_close(
            got.float(),
            want.float(),
            rtol=gradient_tol[0],
            atol=gradient_tol[1],
        )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_log_feature_aux_autograd_saves_only_linear_storage(feature_map: str):
    """The autograd context must never retain the full pairwise log weight."""

    B, Q, T, H, G, D = 2, 3, 5, 2, 2, 33
    q = torch.randn(
        (B, Q, H, G, D),
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    k = torch.randn(
        (B, T, H, 1, D),
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    saved: list[tuple[tuple[int, ...], torch.dtype, int]] = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved.append((tuple(tensor.shape), tensor.dtype, tensor.numel()))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        output = log_positive_feature_dot_from_preactivations(
            q,
            k,
            D**-0.5,
            feature_map,
        )
        torch.autograd.grad(output.sum(), (q, k))

    pair_shape = (B, Q, T, H, G, D)
    assert pair_shape not in {shape for shape, _, _ in saved}
    assert saved == [
        (tuple(q.shape), q.dtype, q.numel()),
        (tuple(k.shape), k.dtype, k.numel()),
        (tuple(q.shape), torch.float32, q.numel()),
        (tuple(k.shape), torch.float32, k.numel()),
    ]
    assert sum(numel for _, _, numel in saved) == 2 * (q.numel() + k.numel())


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("side", ("query", "key"))
@pytest.mark.parametrize(
    "bad_value",
    (math.nan, math.inf, -math.inf),
    ids=("nan", "posinf", "neginf"),
)
def test_log_feature_aux_nonfinite_input_is_never_silently_all_finite(
    feature_map: str,
    side: str,
    bad_value: float,
):
    q, k = _scenario_inputs(feature_map, "ordinary", torch.float32)
    with torch.no_grad():
        target = q if side == "query" else k
        target[..., 0] = bad_value
    output = log_positive_feature_dot_from_preactivations(q, k, 8**-0.5, feature_map)
    upstream = torch.ones_like(output)
    dq, dk = torch.autograd.grad(output, (q, k), upstream)
    assert any(
        not bool(torch.isfinite(value).all())
        for value in (output, dq, dk)
    ), "nonfinite input was silently converted into an all-finite result"


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("side", ("query", "key"))
@pytest.mark.parametrize(
    "bad_value",
    (math.nan, math.inf, -math.inf),
    ids=("nan", "posinf", "neginf"),
)
def test_log_feature_aux_nonfinite_input_has_exact_output_footprint(
    feature_map: str,
    side: str,
    bad_value: float,
):
    q, k = _scenario_inputs(feature_map, "ordinary", torch.float32)
    with torch.no_grad():
        if side == "query":
            q[0, 0, 0, 0, 0] = bad_value
        else:
            k[0, 0, 0, 0, 0] = bad_value
    output = log_positive_feature_dot_from_preactivations(q, k, 8**-0.5, feature_map)
    expected_bad = torch.zeros_like(output, dtype=torch.bool)
    if side == "query":
        expected_bad[0, 0, :, 0, 0] = True
    else:
        expected_bad[0, :, 0, 0, 0] = True
    assert torch.equal(~torch.isfinite(output), expected_bad)


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize(
    "bad_value",
    (math.nan, math.inf, -math.inf),
    ids=("nan", "posinf", "neginf"),
)
def test_log_feature_aux_nonfinite_cotangent_is_never_silently_all_finite(
    feature_map: str,
    bad_value: float,
):
    q, k = _scenario_inputs(feature_map, "ordinary", torch.float32)
    output = log_positive_feature_dot_from_preactivations(q, k, 8**-0.5, feature_map)
    assert torch.isfinite(output).all()
    upstream = torch.ones_like(output)
    upstream.reshape(-1)[0] = bad_value
    dq, dk = torch.autograd.grad(output, (q, k), upstream)
    assert any(
        not bool(torch.isfinite(value).all())
        for value in (dq, dk)
    ), "nonfinite cotangent was silently converted into all-finite gradients"


def _assert_same_ieee_classes(
    actual: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    assert torch.equal(torch.isposinf(actual), torch.isposinf(expected))
    assert torch.equal(torch.isneginf(actual), torch.isneginf(expected))
    finite = torch.isfinite(expected)
    torch.testing.assert_close(
        actual[finite],
        expected[finite],
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize(
    ("scenario", "values", "reduced_kind"),
    (
        ("nan", (math.nan, 1.0), "nan"),
        ("posinf", (math.inf, 1.0), "posinf"),
        ("neginf", (-math.inf, 1.0), "neginf"),
        ("opposite_infinities", (math.inf, -math.inf), "nan"),
    ),
    ids=("nan", "posinf", "neginf", "opposite-infinities"),
)
@pytest.mark.parametrize(
    "reduction",
    ("tokens_into_dq", "queries_into_dk"),
)
def test_log_feature_aux_nonfinite_cotangent_has_exact_ieee_footprint(
    feature_map: str,
    scenario: str,
    values: tuple[float, float],
    reduced_kind: str,
    reduction: str,
):
    del scenario
    if reduction == "tokens_into_dq":
        q = torch.zeros(
            (1, 1, 1, 1, 1),
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        k = torch.zeros(
            (1, 2, 1, 1, 1),
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        upstream = torch.tensor(
            values,
            device="cuda",
            dtype=torch.float32,
        ).reshape(1, 1, 2, 1, 1)
    else:
        q = torch.zeros(
            (1, 2, 1, 1, 1),
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        k = torch.zeros(
            (1, 1, 1, 1, 1),
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        upstream = torch.tensor(
            values,
            device="cuda",
            dtype=torch.float32,
        ).reshape(1, 2, 1, 1, 1)

    output = log_positive_feature_dot_from_preactivations(q, k, 1.0, feature_map)
    assert torch.isfinite(output).all()
    dq, dk = torch.autograd.grad(output, (q, k), upstream)
    unreduced = dk if reduction == "tokens_into_dq" else dq
    reduced = dq if reduction == "tokens_into_dq" else dk
    _assert_same_ieee_classes(unreduced.reshape(-1), upstream.reshape(-1))
    if reduced_kind == "nan":
        assert torch.isnan(reduced).all()
    elif reduced_kind == "posinf":
        assert torch.isposinf(reduced).all()
    else:
        assert reduced_kind == "neginf"
        assert torch.isneginf(reduced).all()


@pytest.mark.skipif(
    os.environ.get("ARK_RUN_PRODUCTION_AUX_TEST", "0") != "1",
    reason="set ARK_RUN_PRODUCTION_AUX_TEST=1 for the full production shape",
)
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_log_feature_aux_production_shape_determinism_and_peak_memory(
    feature_map: str,
):
    # Earlier graph tests leave cuBLAS workspaces cached per CUDA stream.
    # Release those before measuring this operation's absolute peak, as
    # PyTorch's own memory tests do. Inputs and all operation allocations
    # remain included in the unchanged memory budget.
    import gc
    torch.cuda.synchronize()
    gc.collect()
    torch._C._cuda_clearCublasWorkspaces()
    B, Q, T, H, G, D = 6, 10, 8192, 4, 8, 128
    generator = torch.Generator(device="cuda").manual_seed(
        59501 + FEATURE_MAPS.index(feature_map)
    )
    q = torch.randn(
        (B, Q, H, G, D),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    k_base = torch.randn(
        (B, T, H, 1, D),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    if feature_map == "exp":
        q.clamp_(-4.0, 4.0)
        k_base.clamp_(-4.0, 4.0)
    q.requires_grad_(True)
    # Match the real GQA integration: keep one physical KV group and let the
    # custom op own both forward broadcasting and its cross-group VJP.
    k = k_base.requires_grad_(True)
    assert k.shape[-2] == 1

    def run_once() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        output = log_positive_feature_dot_from_preactivations(
            q,
            k,
            D**-0.5,
            feature_map,
        )
        dq, dk = torch.autograd.grad(output.float().sum(), (q, k))
        return output.detach(), dq.detach(), dk.detach()

    enforce_performance = (
        os.environ.get("ARK_ENFORCE_PRODUCTION_AUX_PERF", "0") == "1"
    )
    if enforce_performance:
        device_name = torch.cuda.get_device_name().upper()
        assert "B300" in device_name, (
            "production auxiliary performance limits are calibrated only for "
            f"GB300/B300, got {torch.cuda.get_device_name()!r}"
        )

    torch.cuda.reset_peak_memory_stats()
    first = run_once()
    torch.cuda.synchronize()
    elapsed_samples = []
    sample_count = 3 if enforce_performance else 1
    for _ in range(sample_count):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        second = run_once()
        end.record()
        end.synchronize()
        elapsed_samples.append(start.elapsed_time(end))
        for first_value, second_value in zip(first, second):
            assert torch.isfinite(first_value).all()
            assert torch.isfinite(second_value).all()
            assert torch.equal(first_value, second_value)
        del second
    elapsed_ms = sorted(elapsed_samples)[len(elapsed_samples) // 2]
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    print(
        f"log_feature_aux production feature_map={feature_map} "
        f"shape={B}x{Q}x{T}x{H}x{G}x{D} "
        f"median_ms={elapsed_ms:.3f} samples={elapsed_samples} "
        f"peak_gib={peak_gib:.3f}"
    )

    assert peak_gib < PRODUCTION_MAX_PEAK_GIB, (
        f"{feature_map} production peak {peak_gib:.3f} GiB exceeds "
        f"{PRODUCTION_MAX_PEAK_GIB:.1f} GiB"
    )

    if enforce_performance:
        assert elapsed_ms < PRODUCTION_DIRECT_MAX_MS[feature_map], (
            f"{feature_map} production fwd+bwd median {elapsed_ms:.3f} ms "
            f"exceeds {PRODUCTION_DIRECT_MAX_MS[feature_map]:.1f} ms"
        )


def _valid_metadata_inputs(
    dtype: torch.dtype = torch.float32,
    D: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.zeros(
        (1, 2, 1, 2, D),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    k = torch.zeros(
        (1, 3, 1, 2, D),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    return q, k


@pytest.mark.parametrize("scale", (0.0, -1.0, math.inf, math.nan))
def test_log_feature_aux_rejects_invalid_scale(scale: float):
    q, k = _valid_metadata_inputs()
    with pytest.raises(ValueError, match="linear_scale must be finite and positive"):
        log_positive_feature_dot_from_preactivations(q, k, scale, "exp")


def test_log_feature_aux_rejects_unknown_feature_map():
    q, k = _valid_metadata_inputs()
    with pytest.raises(ValueError, match="does not support"):
        log_positive_feature_dot_from_preactivations(q, k, 1.0, "relu")


def test_log_feature_aux_rejects_cpu_inputs():
    q = torch.zeros((1, 1, 1, 1, 8))
    k = torch.zeros((1, 1, 1, 1, 8))
    with pytest.raises(RuntimeError, match="CUDA-only"):
        log_positive_feature_dot_from_preactivations(q, k, 1.0, "exp")


def test_log_feature_aux_rejects_wrong_rank():
    q = torch.zeros((1, 2, 1, 8), device="cuda")
    k = torch.zeros((1, 3, 1, 8), device="cuda")
    with pytest.raises(ValueError, match=r"shape \[B,Q/T,H,G,D\]"):
        log_positive_feature_dot_from_preactivations(q, k, 1.0, "exp")


def test_log_feature_aux_rejects_incompatible_shapes():
    q, _ = _valid_metadata_inputs()
    k = torch.zeros((2, 3, 1, 2, 8), device="cuda")
    with pytest.raises(ValueError, match="incompatible"):
        log_positive_feature_dot_from_preactivations(q, k, 1.0, "1+elu")


def test_log_feature_aux_rejects_dtype_mismatch():
    q, _ = _valid_metadata_inputs(torch.float32)
    _, k = _valid_metadata_inputs(torch.bfloat16)
    with pytest.raises(TypeError, match="share a dtype"):
        log_positive_feature_dot_from_preactivations(q, k, 1.0, "exp")


def test_log_feature_aux_rejects_unsupported_dtype():
    q, k = _valid_metadata_inputs(torch.float64)
    with pytest.raises(TypeError, match="unsupported"):
        log_positive_feature_dot_from_preactivations(q, k, 1.0, "exp")


def test_log_feature_aux_rejects_feature_dimension_above_256():
    q, k = _valid_metadata_inputs(D=257)
    with pytest.raises(ValueError, match=r"\[1, 256\]"):
        log_positive_feature_dot_from_preactivations(q, k, 1.0, "1+elu")


@pytest.mark.parametrize("reduction", ("tokens", "query_groups"))
def test_log_feature_aux_rejects_reduction_above_exact_capacity(
    reduction: str,
):
    if reduction == "tokens":
        q = torch.zeros((1, 1, 1, 1, 1), device="cuda")
        k = torch.zeros((1, 131073, 1, 1, 1), device="cuda")
    else:
        q = torch.zeros((1, 16385, 1, 8, 1), device="cuda")
        k = torch.zeros((1, 1, 1, 1, 1), device="cuda")
    with pytest.raises(ValueError, match="at most 131072 terms"):
        log_positive_feature_dot_from_preactivations(q, k, 1.0, "exp")


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("reduction", ("tokens", "query_groups"))
def test_log_feature_aux_accepts_exact_reduction_capacity(
    feature_map: str,
    reduction: str,
):
    if reduction == "tokens":
        q = torch.zeros(
            (1, 1, 1, 1, 1),
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        k = torch.zeros(
            (1, 131072, 1, 1, 1),
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
    else:
        q = torch.zeros(
            (1, 16384, 1, 8, 1),
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        k = torch.zeros(
            (1, 1, 1, 1, 1),
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )

    output = log_positive_feature_dot_from_preactivations(q, k, 1.0, feature_map)
    dq, dk = torch.autograd.grad(
        output,
        (q, k),
        torch.ones_like(output),
    )
    assert torch.isfinite(output).all()
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all()
    reduced = dq if reduction == "tokens" else dk
    unreduced = dk if reduction == "tokens" else dq
    torch.testing.assert_close(
        reduced,
        torch.full_like(reduced, 131072.0),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        unreduced,
        torch.ones_like(unreduced),
        rtol=0.0,
        atol=0.0,
    )


def _empty_inputs(axis: str) -> tuple[torch.Tensor, torch.Tensor]:
    q_shape = [1, 2, 1, 2, 8]
    k_shape = [1, 3, 1, 2, 8]
    if axis == "batch":
        q_shape[0] = k_shape[0] = 0
    elif axis == "query":
        q_shape[1] = 0
    elif axis == "token":
        k_shape[1] = 0
    elif axis == "head":
        q_shape[2] = k_shape[2] = 0
    elif axis == "group":
        q_shape[3] = k_shape[3] = 0
    elif axis == "feature":
        q_shape[4] = k_shape[4] = 0
    else:
        raise AssertionError(axis)
    return (
        torch.empty(q_shape, device="cuda"),
        torch.empty(k_shape, device="cuda"),
    )


@pytest.mark.parametrize(
    "axis",
    ("batch", "query", "token", "head", "group", "feature"),
)
def test_log_feature_aux_rejects_empty_dimensions(axis: str):
    q, k = _empty_inputs(axis)
    with pytest.raises(ValueError, match="must.*positive|dimension must be positive"):
        log_positive_feature_dot_from_preactivations(q, k, 1.0, "exp")
