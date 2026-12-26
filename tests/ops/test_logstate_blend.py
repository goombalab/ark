"""Logstate blend."""

from __future__ import annotations

import pytest
import torch
from tests.ops.logstate_blend_reference import blend_log_fwd
from tests.ops.logstate_blend_reference import blend_log_state_bwd


_BLEND_LOG_GAPS = {
    "balanced": 0.0,
    "transition_17": 17.0,
    "transition_20": 20.0,
    "transition_25": 25.0,
    "saturated": 30.0,
    "extreme": 60.0,
}


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
def test_normalized_blend_keeps_endpoints_and_extreme_log_gap(ark_execution):
    linear = torch.tensor(
        [[[[3.0] * 16], [[-4.0] * 16], [[2.0] * 16]]],
        device="cuda",
        dtype=torch.float32,
    )
    attention = torch.tensor(
        [[[[9.0] * 16], [[7.0] * 16], [[-6.0] * 16]]],
        device="cuda",
        dtype=torch.float32,
    )
    linear_log = torch.tensor(
        [[[0.0], [-torch.inf], [-500.0]]],
        device="cuda",
        dtype=torch.float32,
    )
    attention_log = torch.tensor(
        [[[-torch.inf], [2.0], [0.0]]],
        device="cuda",
        dtype=torch.float32,
    )
    run = ark_execution.operator(blend_log_fwd, (linear, linear_log, attention, attention_log))
    actual = run(linear, linear_log, attention, attention_log)
    assert torch.equal(actual[:, 0], linear[:, 0])
    assert torch.equal(actual[:, 1], attention[:, 1])
    # The linear branch weight is far below FP32, so the correctly rounded
    # output is exactly the attention endpoint; no tiny mass is materialized.
    assert torch.equal(actual[:, 2], attention[:, 2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
def test_normalized_blend_zero_extends_rows_with_no_branch_mass():
    linear = torch.arange(
        4 * 16, device="cuda", dtype=torch.float32
    ).reshape(1, 4, 1, 16)
    attention = -torch.flip(linear, dims=(-1,)).contiguous()
    linear_log = torch.tensor(
        [[[0.0], [-torch.inf], [-torch.inf], [-torch.inf]]],
        device="cuda",
    )
    attention_log = torch.tensor(
        [[[-torch.inf], [0.0], [-torch.inf], [-torch.inf]]],
        device="cuda",
    )
    grad = torch.randn_like(linear)

    actual = blend_log_fwd(linear, linear_log, attention, attention_log)
    assert torch.equal(actual[:, 0], linear[:, 0])
    assert torch.equal(actual[:, 1], attention[:, 1])
    assert torch.equal(actual[:, 2:], torch.zeros_like(actual[:, 2:]))

    linear_u, linear_c, linear_r, attention_u, attention_r = blend_log_state_bwd(
        linear, linear_log, attention, attention_log, grad
    )
    assert torch.equal(linear_u[:, 2:], torch.zeros_like(linear_u[:, 2:]))
    assert torch.equal(attention_u[:, 2:], torch.zeros_like(attention_u[:, 2:]))
    assert torch.equal(linear_c[:, 2:], torch.zeros_like(linear_c[:, 2:]))
    assert torch.equal(linear_r[:, 2:], torch.zeros_like(linear_r[:, 2:]))
    assert torch.equal(attention_r[:, 2:], torch.zeros_like(attention_r[:, 2:]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
def test_normalized_blend_vjp_matches_fp64_autograd_without_raw_mass_gradients(ark_execution, precision_policy):
    generator = torch.Generator(device="cuda").manual_seed(22525)
    linear = torch.randn((1, 3, 2, 16), device="cuda", generator=generator)
    attention = torch.randn_like(linear)
    linear_log = torch.tensor(
        [[[0.0, -120.0], [-4.0, 3.0], [-torch.inf, 1.0]]],
        device="cuda",
    )
    attention_log = torch.tensor(
        [[[-3.0, 2.0], [5.0, -80.0], [0.0, -torch.inf]]],
        device="cuda",
    )
    grad = torch.randn_like(linear)
    run = ark_execution.operator(blend_log_state_bwd, (linear, linear_log, attention, attention_log, grad))
    linear_u, linear_c, linear_r, attention_u, attention_r = run(
        linear, linear_log, attention, attention_log, grad
    )

    lm = linear.detach().cpu().double().requires_grad_(True)
    ll = linear_log.detach().cpu().double().requires_grad_(True)
    tm = attention.detach().cpu().double().requires_grad_(True)
    tlm = attention_log.detach().cpu().double().requires_grad_(True)
    total = torch.logaddexp(ll, tlm)
    reference = (
        torch.exp(ll - total)[..., None] * lm
        + torch.exp(tlm - total)[..., None] * tm
    )
    (reference * grad.cpu().double()).sum().backward()
    torch.testing.assert_close(linear_u.cpu().double(), lm.grad, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(linear_r.cpu().double(), ll.grad, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(attention_u.cpu().double(), tm.grad, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(attention_r.cpu().double(), tlm.grad, rtol=2e-5, atol=2e-6)
    expected_c = ll.grad - torch.sum(lm.grad * lm.detach(), dim=-1)
    for got, ref in zip((linear_u, linear_r, attention_u, attention_r, linear_c),
                        (lm.grad, ll.grad, tm.grad, tlm.grad, expected_c)):
        precision_policy.assert_close(got.cpu().double(), ref, kind="state")
    torch.testing.assert_close(linear_c.cpu().double(), expected_c, rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
def test_normalized_blend_vjp_handles_noncontiguous_fp64_inputs(precision_policy):
    generator = torch.Generator(device="cuda").manual_seed(4501)
    shape = (2, 5, 3, 17)
    log_shape = shape[:-1]
    linear_storage = torch.randn(
        (*shape[:-1], shape[-1] * 2),
        device="cuda",
        dtype=torch.float64,
        generator=generator,
    )
    attention_storage = torch.randn_like(linear_storage)
    grad_storage = torch.randn_like(linear_storage)
    linear_log_storage = torch.randn(
        (*log_shape[:-1], log_shape[-1] * 2),
        device="cuda",
        dtype=torch.float64,
        generator=generator,
    )
    attention_log_storage = torch.randn_like(linear_log_storage)
    linear = linear_storage[..., ::2]
    attention = attention_storage[..., 1::2]
    grad = grad_storage[..., ::2]
    linear_log = linear_log_storage[..., ::2]
    attention_log = attention_log_storage[..., 1::2]
    assert not linear.is_contiguous()
    assert not attention.is_contiguous()
    assert not grad.is_contiguous()
    assert not linear_log.is_contiguous()
    assert not attention_log.is_contiguous()

    linear_u, linear_c, linear_r, attention_u, attention_r = blend_log_state_bwd(
        linear,
        linear_log,
        attention,
        attention_log,
        grad,
    )

    lm = linear.detach().cpu().requires_grad_(True)
    ll = linear_log.detach().cpu().requires_grad_(True)
    tm = attention.detach().cpu().requires_grad_(True)
    tlm = attention_log.detach().cpu().requires_grad_(True)
    total = torch.logaddexp(ll, tlm)
    reference = (
        torch.exp(ll - total)[..., None] * lm
        + torch.exp(tlm - total)[..., None] * tm
    )
    (reference * grad.detach().cpu()).sum().backward()
    expected_c = ll.grad - torch.sum(lm.grad * lm.detach(), dim=-1)

    assert linear_u.is_contiguous()
    assert linear_c.is_contiguous()
    assert linear_r.is_contiguous()
    assert attention_u.is_contiguous()
    assert attention_r.is_contiguous()
    for got, ref in zip((linear_u, linear_r, attention_u, attention_r, linear_c),
                        (lm.grad, ll.grad, tm.grad, tlm.grad, expected_c)):
        precision_policy.assert_close(got.cpu(), ref, kind="state")
    torch.testing.assert_close(linear_u.cpu(), lm.grad, rtol=2e-13, atol=2e-13)
    torch.testing.assert_close(linear_c.cpu(), expected_c, rtol=2e-13, atol=2e-13)
    torch.testing.assert_close(linear_r.cpu(), ll.grad, rtol=2e-13, atol=2e-13)
    torch.testing.assert_close(attention_u.cpu(), tm.grad, rtol=2e-13, atol=2e-13)
    torch.testing.assert_close(attention_r.cpu(), tlm.grad, rtol=2e-13, atol=2e-13)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
def test_blend_vjp_tiny_linear_only_mass_never_forms_inverse_mass():
    linear = torch.arange(16, device="cuda", dtype=torch.float32).reshape(
        1, 1, 1, 16
    )
    attention = torch.zeros_like(linear)
    linear_log = torch.full(
        (1, 1, 1), -350.0, device="cuda", dtype=torch.float32
    )
    attention_log = torch.full_like(linear_log, -torch.inf)
    grad = torch.ones_like(linear)
    linear_u, linear_c, linear_r, attention_u, attention_r = blend_log_state_bwd(
        linear, linear_log, attention, attention_log, grad
    )
    assert torch.isinf(torch.exp(torch.tensor(350.0, device="cuda")))
    assert torch.equal(linear_u, grad)
    assert torch.equal(linear_c, -torch.sum(linear, dim=-1))
    assert torch.equal(linear_r, torch.zeros_like(linear_r))
    assert torch.equal(attention_u, torch.zeros_like(attention_u))
    assert torch.equal(attention_r, torch.zeros_like(attention_r))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
@pytest.mark.parametrize("regime", sorted(_BLEND_LOG_GAPS))
def test_blend_vjp_log_cotangents_are_antisymmetric_and_never_flush(regime, precision_policy):
    """Factored branch log-mass cotangents survive balanced and tiny tails."""

    B, T, H, V = 1, 8, 1, 16
    generator = torch.Generator(device="cuda").manual_seed(9001)
    linear_mean = torch.randn(
        (B, T, H, V), device="cuda", dtype=torch.float32, generator=generator
    )
    log_gap = _BLEND_LOG_GAPS[regime]
    if regime == "balanced":
        attention_mean = linear_mean + 1e-7 * torch.randn(
            (B, T, H, V),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
    else:
        attention_mean = torch.randn(
            (B, T, H, V),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
    grad_output = torch.randn(
        (B, T, H, V), device="cuda", dtype=torch.float32, generator=generator
    )
    linear_log = torch.zeros((B, T, H), device="cuda", dtype=torch.float32)
    attention_log = torch.full_like(linear_log, log_gap)

    _, _, linear_r, _, attention_r = blend_log_state_bwd(
        linear_mean,
        linear_log,
        attention_mean,
        attention_log,
        grad_output,
    )

    assert torch.equal(linear_r, -attention_r)
    assert torch.count_nonzero(attention_r) == attention_r.numel(), (
        f"{regime}: log-mass cotangent flushed to exactly zero"
    )

    total = torch.logaddexp(linear_log.double(), attention_log.double())
    expected = (
        torch.exp(linear_log.double() - total)
        * torch.exp(attention_log.double() - total)
        * torch.sum(
            grad_output.double()
            * (attention_mean.double() - linear_mean.double()),
            dim=-1,
        )
    )
    precision_policy.assert_close(attention_r.double(), expected, kind="log")
    torch.testing.assert_close(
        attention_r.double(), expected, rtol=2e-5, atol=0.0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("log_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("branch", [0, 1])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_blend_fused_validation_checks_last_partial_row(
    backward, log_dtype, branch, bad_value
):
    """Fused checks retain both input validations, including a partial tile."""
    from tests.ops.logstate_blend_reference import (
        _blend_log_fwd_kernel,
        _blend_log_state_bwd_kernel,
    )

    rows, width = 17, 7
    mean = torch.ones((1, rows, 1, width), device="cuda")
    logs = [torch.zeros((1, rows, 1), device="cuda", dtype=log_dtype) for _ in range(2)]
    # Finite FP64 coordinates must be checked before conversion to FP32.
    if log_dtype == torch.float64:
        logs[0][0, 0, 0] = 1e100
    logs[branch][0, -1, 0] = bad_value
    valid = torch.ones((), device="cuda", dtype=torch.int32)
    if backward:
        vectors = [torch.empty_like(mean) for _ in range(2)]
        scalars = [torch.empty_like(logs[0], dtype=torch.float32) for _ in range(3)]
        _blend_log_state_bwd_kernel[(5,)](
            mean, logs[0], mean, logs[1], mean,
            *vectors, *scalars, valid,
            D=width, BD=8, ROWS=rows, BR=4, WIDE=False,
            num_warps=4, enable_fp_fusion=True,
        )
    else:
        _blend_log_fwd_kernel[(5,)](
            mean, logs[0], mean, logs[1], torch.empty_like(mean), valid,
            D=width, BD=8, ROWS=rows, BR=4, num_warps=4,
        )
    assert valid.item() == int(bad_value == -float("inf"))
