from __future__ import annotations

import pytest
import torch

from fla.ops.ark.log_state_recurrence.chunk import (normalized_ark_log_feature_prefill)
from tests.ops.ark_log_feature_reference import (
    normalized_log_feature_gla_reference,
    structural_zero_log_prefill,
)
from tests.precision_policy import PrecisionPolicy
from tests.ark_low_precision_baseline import low_precision_feature_reference


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)


def _inputs(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    B, T, HQ, _ = q_log.shape
    HS = k_log.shape[2]
    generator = torch.Generator(device="cuda").manual_seed(71103)
    value = torch.randn(
        (B, T, HS, 16),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
        requires_grad=True,
    )
    raw_gate = (
        -0.03
        * torch.rand(
            (B, T, HS),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
    ).requires_grad_()
    route = torch.rand(
        (B, T, HS),
        device="cuda",
        generator=generator,
    ) > 0.2
    attention_mean = torch.randn(
        (B, T, HQ, 16),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
        requires_grad=True,
    )
    attention_log = torch.randn(
        (B, T, HQ),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
        requires_grad=True,
    )
    upstream = torch.randn(
        attention_mean.shape,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    return value, raw_gate, route, attention_mean, attention_log, upstream


def _fp64_log_feature_blend_reference(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log: torch.Tensor,
    upstream: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Independent differentiable oracle for the exact log-feature contract."""

    q64 = q_log.detach().double().requires_grad_(True)
    k64 = k_log.detach().double().requires_grad_(True)
    value64 = value.detach().double().requires_grad_(True)
    gate64 = raw_gate.detach().double().requires_grad_(True)
    attention_mean64 = attention_mean.detach().double().requires_grad_(True)
    attention_log64 = attention_log.detach().double().requires_grad_(True)
    linear = normalized_log_feature_gla_reference(
        q64,
        k64,
        value64,
        gate64,
        route,
        scale=scale,
    )
    has_linear = torch.isfinite(linear.log_mass)
    has_attention = torch.isfinite(attention_log64)
    both = has_linear & has_attention
    both_total = torch.logaddexp(
        torch.where(
            has_linear,
            linear.log_mass,
            torch.zeros_like(linear.log_mass),
        ),
        torch.where(has_attention, attention_log64, torch.zeros_like(attention_log64)),
    )
    total = torch.where(
        both,
        both_total,
        torch.where(
            has_linear,
            linear.log_mass,
            torch.where(
                has_attention,
                attention_log64,
                torch.zeros_like(attention_log64),
            ),
        ),
    )
    linear_weight = torch.where(
        has_linear,
        torch.exp(
            torch.where(
                has_linear,
                linear.log_mass - total,
                torch.zeros_like(total),
            )
        ),
        torch.zeros_like(total),
    )
    attention_weight = torch.where(
        has_attention,
        torch.exp(
            torch.where(
                has_attention,
                attention_log64 - total,
                torch.zeros_like(total),
            )
        ),
        torch.zeros_like(total),
    )
    output = (
        linear_weight[..., None] * linear.mean
        + attention_weight[..., None] * attention_mean64
    )
    loss = torch.sum(output * upstream.double())
    gradients = torch.autograd.grad(
        loss,
        (q64, k64, value64, gate64, attention_mean64, attention_log64),
    )
    return output, gradients


def test_fused_exp_jacobian_matches_ordinary_exp_chain(
    precision_policy: PrecisionPolicy,
):
    generator = torch.Generator(device="cuda").manual_seed(71101)
    q_log = (
        0.5
        * torch.randn(
            (1, 64, 2, 16),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
    ).requires_grad_()
    k_log = (
        0.5
        * torch.randn(
            (1, 64, 1, 16),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
    ).requires_grad_()
    inputs = _inputs(q_log, k_log)
    value, raw_gate, route, attention_mean, attention_log, upstream = inputs

    actual = normalized_ark_log_feature_prefill(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=0.25,
    )
    actual.backward(upstream)
    actual_gradients = (
        q_log.grad,
        k_log.grad,
        value.grad,
        raw_gate.grad,
        attention_mean.grad,
        attention_log.grad,
    )

    q_log_ref = q_log.detach().clone()
    k_log_ref = k_log.detach().clone()
    value_ref = value.detach().clone()
    raw_gate_ref = raw_gate.detach().clone()
    attention_mean_ref = attention_mean.detach().clone()
    attention_log_ref = attention_log.detach().clone()
    expected = structural_zero_log_prefill(
        torch.exp(q_log_ref),
        torch.exp(k_log_ref),
        value_ref,
        raw_gate_ref,
        route,
        attention_mean_ref,
        attention_log_ref,
        scale=0.25,
    )
    reference, expected_gradients = _fp64_log_feature_blend_reference(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        upstream,
        scale=0.25,
    )
    baseline = None
    baseline_gradients: tuple[torch.Tensor | None, ...] = (None,) * 6
    if precision_policy.requires_baseline("forward"):
        baseline, computed_baseline_gradients = (
            low_precision_feature_reference(
                "exp",
                q_log,
                k_log,
                value,
                raw_gate,
                route,
                attention_mean,
                attention_log,
                upstream,
                scale=0.25,
            )
        )
        assert computed_baseline_gradients is not None
        baseline_gradients = computed_baseline_gradients

    # The ordinary BF16 materialized-feature chain remains a useful forward
    # smoke test, but its rounded exp(Q)/exp(K) path is not a derivative
    # oracle for the exact log-space function.
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=5e-3)
    precision_policy.assert_close(
        actual.double(),
        reference,
        kind="forward",
        baseline=baseline,
    )
    for name, got, want, baseline_gradient in zip(
        ("dq", "dk", "dv", "dgate", "dattention_mean", "dattention_log"),
        actual_gradients,
        expected_gradients,
        baseline_gradients,
    ):
        assert got is not None and want is not None
        assert torch.isfinite(got).all()
        precision_policy.assert_close(
            got.double(),
            want,
            kind="backward",
            baseline=baseline_gradient,
            msg=lambda message, gradient_name=name: (
                f"{gradient_name}: {message}"
            ),
        )


def test_fused_exp_jacobian_survives_unrepresentable_feature_cotangent(
    precision_policy: PrecisionPolicy,
):
    B, T, HS, HQ, K, V = 1, 64, 1, 1, 16, 16
    # exp(-85) is a valid nonzero BF16 feature, but dL/d(feature) can exceed
    # FP32 range because normalized attention is invariant to a common query
    # scale.  Its true dL/d(log feature) remains ordinary-sized.
    q_log = torch.full(
        (B, T, HQ, K),
        -85.0,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    k_log = torch.zeros(
        (B, T, HS, K),
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    value = torch.linspace(
        -1.0,
        1.0,
        T * V,
        device="cuda",
        dtype=torch.bfloat16,
    ).reshape(B, T, HS, V).requires_grad_()
    raw_gate = torch.zeros(
        (B, T, HS),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    route = torch.ones((B, T, HS), device="cuda", dtype=torch.bool)
    attention_mean = torch.zeros(
        (B, T, HQ, V),
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    attention_log = torch.full(
        (B, T, HQ),
        -float("inf"),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    upstream = torch.full(
        (B, T, HQ, V),
        1.0e6,
        device="cuda",
        dtype=torch.bfloat16,
    )

    output = normalized_ark_log_feature_prefill(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=0.25,
    )
    output.backward(upstream)
    gradients = (
        q_log.grad,
        k_log.grad,
        value.grad,
        raw_gate.grad,
        attention_mean.grad,
        attention_log.grad,
    )
    assert torch.isfinite(output).all()
    for gradient in gradients:
        assert gradient is not None and torch.isfinite(gradient).all()

    # Compare against the independent FP64 log-feature recurrence.  The
    # materialized-feature kernel is not an oracle here: even after a safe
    # gauge shift, its feature-coordinate reduction can leave BF16-sized
    # cancellation residuals under this 1e6 cotangent.
    q_log_ref = q_log.detach().double().requires_grad_()
    reference = normalized_log_feature_gla_reference(
        q_log_ref,
        k_log.detach().double(),
        value.detach().double(),
        raw_gate.detach().double(),
        route,
        scale=0.25,
    )
    reference_loss = torch.sum(reference.mean * upstream.double())
    reference_dq, = torch.autograd.grad(reference_loss, q_log_ref)

    q_log_shifted = torch.zeros_like(q_log_ref, requires_grad=True)
    shifted_reference = normalized_log_feature_gla_reference(
        q_log_shifted,
        k_log.detach().double(),
        value.detach().double(),
        raw_gate.detach().double(),
        route,
        scale=0.25,
    )
    shifted_loss = torch.sum(shifted_reference.mean * upstream.double())
    shifted_dq, = torch.autograd.grad(shifted_loss, q_log_shifted)
    baseline = None
    baseline_dq = None
    if precision_policy.requires_baseline("forward"):
        baseline, baseline_gradients = low_precision_feature_reference(
            "exp",
            q_log,
            k_log,
            value,
            raw_gate,
            route,
            attention_mean,
            attention_log,
            upstream,
            scale=0.25,
        )
        assert baseline_gradients is not None
        baseline_dq = baseline_gradients[0]

    torch.testing.assert_close(
        reference_dq,
        shifted_dq,
        rtol=1e-12,
        atol=1e-12,
    )
    precision_policy.assert_close(
        output.double(),
        reference.mean,
        kind="forward",
        baseline=baseline,
    )
    precision_policy.assert_close(
        q_log.grad.double(),
        reference_dq,
        kind="backward",
        baseline=baseline_dq,
    )


def test_fused_exp_forward_survives_unrepresentable_raw_features():
    B, T, H, K, V = 1, 64, 1, 16, 16
    q_log = torch.full(
        (B, T, H, K),
        100.0,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    k_log = torch.full_like(q_log, 100.0, requires_grad=True)
    assert torch.isinf(torch.exp(q_log)).all()
    assert torch.isinf(torch.exp(k_log)).all()
    value = torch.randn(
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
    route = torch.ones((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = torch.randn(
        (B, T, H, V),
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    attention_log = torch.zeros(
        (B, T, H),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    output = normalized_ark_log_feature_prefill(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=0.25,
    )
    output.float().square().mean().backward()
    assert torch.isfinite(output).all()
    for gradient in (
        q_log.grad,
        k_log.grad,
        value.grad,
        raw_gate.grad,
        attention_mean.grad,
        attention_log.grad,
    ):
        assert gradient is not None and torch.isfinite(gradient).all()


def _diagnostic_grad(value):
    return value.requires_grad_()


def test_diagnostic_moderate_parity(precision_policy):
    generator = torch.Generator(device="cuda").manual_seed(71101)
    q_log = _diagnostic_grad(
        0.5
        * torch.randn(
            (1, 64, 2, 16),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
    )
    k_log = _diagnostic_grad(
        0.5
        * torch.randn(
            (1, 64, 1, 16),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
    )
    value = _diagnostic_grad(
        torch.randn(
            (1, 64, 1, 16),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
    )
    raw_gate = _diagnostic_grad(
        -0.03
        * torch.rand(
            (1, 64, 1),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
    )
    route = (
        torch.rand((1, 64, 1), device="cuda", generator=generator) > 0.2
    )
    attention_mean = _diagnostic_grad(
        torch.randn(
            (1, 64, 2, 16),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
    )
    attention_log = _diagnostic_grad(
        torch.randn(
            (1, 64, 2),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
    )
    upstream = torch.randn(
        attention_mean.shape,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    actual = normalized_ark_log_feature_prefill(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=0.25,
    )
    actual.backward(upstream)
    actual_gradients = (
        q_log.grad,
        k_log.grad,
        value.grad,
        raw_gate.grad,
        attention_mean.grad,
        attention_log.grad,
    )

    q_ref = _diagnostic_grad(q_log.detach().clone())
    k_ref = _diagnostic_grad(k_log.detach().clone())
    value_ref = _diagnostic_grad(value.detach().clone())
    gate_ref = _diagnostic_grad(raw_gate.detach().clone())
    attention_mean_ref = _diagnostic_grad(attention_mean.detach().clone())
    attention_log_ref = _diagnostic_grad(attention_log.detach().clone())
    expected = structural_zero_log_prefill(
        torch.exp(q_ref),
        torch.exp(k_ref),
        value_ref,
        gate_ref,
        route,
        attention_mean_ref,
        attention_log_ref,
        scale=0.25,
    )
    expected.backward(upstream)
    expected_gradients = (
        q_ref.grad,
        k_ref.grad,
        value_ref.grad,
        gate_ref.grad,
        attention_mean_ref.grad,
        attention_log_ref.grad,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=5e-3)
    inputs = (q_log, k_log, value, raw_gate, route, attention_mean, attention_log, upstream)
    oracle, gradients = _fp64_log_feature_blend_reference(*inputs, scale=0.25)
    baseline, low_grads = low_precision_feature_reference("exp", *inputs, scale=0.25)
    precision_policy.assert_close(actual, oracle, baseline=baseline, kind="forward")
    for got, ref, low in zip(actual_gradients, gradients, low_grads):
        precision_policy.assert_close(got, ref, baseline=low, kind="backward")
    for got, want in zip(actual_gradients, expected_gradients):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, want, rtol=3e-2, atol=5e-3)


def test_diagnostic_raw_feature_overflow():
    B, T, H, K, V = 1, 64, 1, 16, 16
    q_forward = _diagnostic_grad(
        torch.full((B, T, H, K), 100.0, device="cuda", dtype=torch.bfloat16)
    )
    k_forward = _diagnostic_grad(torch.full_like(q_forward, 100.0))
    assert torch.isinf(torch.exp(q_forward)).all()
    assert torch.isinf(torch.exp(k_forward)).all()
    v_forward = _diagnostic_grad(
        torch.randn((B, T, H, V), device="cuda", dtype=torch.bfloat16)
    )
    g_forward = _diagnostic_grad(torch.zeros((B, T, H), device="cuda", dtype=torch.float32))
    route_forward = torch.ones((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean_forward = _diagnostic_grad(
        torch.randn((B, T, H, V), device="cuda", dtype=torch.bfloat16)
    )
    attention_log_forward = _diagnostic_grad(
        torch.zeros((B, T, H), device="cuda", dtype=torch.float32)
    )
    output_forward = normalized_ark_log_feature_prefill(
        q_forward,
        k_forward,
        v_forward,
        g_forward,
        route_forward,
        attention_mean_forward,
        attention_log_forward,
        scale=0.25,
    )
    output_forward.float().square().mean().backward()
    assert all(
        torch.isfinite(value).all()
        for value in (
            output_forward,
            q_forward.grad,
            k_forward.grad,
            v_forward.grad,
            g_forward.grad,
            attention_mean_forward.grad,
            attention_log_forward.grad,
        )
    )


def test_diagnostic_feature_cotangent_overflow():
    B, T, H, K, V = 1, 64, 1, 16, 16
    q = _diagnostic_grad(torch.full((B, T, H, K), -85.0, device="cuda", dtype=torch.bfloat16))
    k_values = torch.full_like(q, -10.0)
    k_values[:, : T // 2, :, : K // 2] = 0.0
    k_values[:, T // 2 :, :, K // 2 :] = 0.0
    k = _diagnostic_grad(k_values)
    v_values = torch.empty((B, T, H, V), device="cuda", dtype=torch.bfloat16)
    v_values[:, : T // 2] = -1.0
    v_values[:, T // 2 :] = 1.0
    v = _diagnostic_grad(v_values)
    g = _diagnostic_grad(torch.zeros((B, T, H), device="cuda", dtype=torch.float32))
    route = torch.ones((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = _diagnostic_grad(torch.zeros((B, T, H, V), device="cuda", dtype=torch.bfloat16))
    attention_log = _diagnostic_grad(
        torch.full((B, T, H), -float("inf"), device="cuda", dtype=torch.float32)
    )
    upstream = torch.full(
        (B, T, H, V), 1.0e6, device="cuda", dtype=torch.bfloat16
    )

    output = normalized_ark_log_feature_prefill(
        q, k, v, g, route, attention_mean, attention_log, scale=0.25
    )
    output.backward(upstream)
    assert all(
        torch.isfinite(value).all()
        for value in (
            output,
            q.grad,
            k.grad,
            v.grad,
            g.grad,
            attention_mean.grad,
            attention_log.grad,
        )
    )

    q_bad = _diagnostic_grad(q.detach().clone())
    k_bad = _diagnostic_grad(k.detach().clone())
    v_bad = _diagnostic_grad(v.detach().clone())
    g_bad = _diagnostic_grad(g.detach().clone())
    attention_mean_bad = _diagnostic_grad(attention_mean.detach().clone())
    attention_log_bad = _diagnostic_grad(attention_log.detach().clone())
    q_feature_bad = torch.exp(q_bad)
    k_feature_bad = torch.exp(k_bad)
    assert torch.isfinite(q_feature_bad).all() and (q_feature_bad > 0).all()
    assert torch.isfinite(k_feature_bad).all() and (k_feature_bad > 0).all()
    q_feature_bad.retain_grad()
    ordinary = structural_zero_log_prefill(
        q_feature_bad,
        k_feature_bad,
        v_bad,
        g_bad,
        route,
        attention_mean_bad,
        attention_log_bad,
        scale=0.25,
    )
    q_grad_max = float(q.grad.float().abs().max())
    assert torch.isfinite(ordinary).all()
    ordinary.backward(upstream)
    # Ordinary autograd propagates non-finite cotangents without raising. Check
    # the materialized feature boundary itself, before EXP's Jacobian is applied.
    assert q_feature_bad.grad is not None
    assert torch.isinf(q_feature_bad.grad).any(), (
        "feature-space cotangent unexpectedly remained finite"
    )
    assert q_bad.grad is not None and not torch.isfinite(q_bad.grad).all()

    print(
        "EXP FORWARD + FEATURE-JACOBIAN OVERFLOW: PASSED",
        q_grad_max,
    )
