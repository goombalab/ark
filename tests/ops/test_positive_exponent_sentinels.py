"""Large-positive sentinels for every normalized Ark exponentiation path.

The references in this file exponentiate only explicitly max-shifted,
nonpositive values.  Each runtime case first proves that an ordinary
unshifted FP32 exponential would overflow, then checks values and VJPs rather
than accepting mere finiteness.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys

import pytest
import torch

from fla.modules.activations import one_plus_elu
from fla.ops.ark.packed_forgetting_attention.packed_causal import (
    packed_causal_attention,
)
from tests.ops.ark_packed_causal_decode import (
    packed_attention_decode_one_step,
)
from tests.ops.logstate_blend_reference import (
    blend_log_fwd,
    blend_log_state_bwd,
)
from fla.ops.ark.log_state_recurrence.decode import fused_decode_step_logstate
from fla.ops.ark.log_state_recurrence.chunk import (normalized_ark_log_feature_prefill)
from fla.ops.ark.log_state_recurrence.chunk_bwd import (chunk_log_state_gla_bwd)
from fla.ops.ark.log_state_recurrence.chunk_fwd import (chunk_log_state_gla_fwd)
from tests.ops.ark_log_feature_reference import (
    normalized_log_feature_gla_reference,
)
from fla.ops.ark.state import LogArkState


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="positive exponent sentinels require CUDA kernels",
)


def _checked_exp_nonpositive(exponent: torch.Tensor) -> torch.Tensor:
    """Exponentiate only after proving every finite argument is nonpositive."""

    finite = torch.isfinite(exponent)
    if bool(finite.any()):
        assert bool((exponent[finite] <= 0.0).all())
    return torch.exp(exponent)


def _shift_finite(log_mass: torch.Tensor, offset: float) -> torch.Tensor:
    return torch.where(
        torch.isfinite(log_mass),
        log_mass + offset,
        log_mass,
    )


def _safe_blend_expression(
    linear_mean: torch.Tensor,
    linear_log: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log: torch.Tensor,
) -> torch.Tensor:
    has_linear = torch.isfinite(linear_log)
    has_attention = torch.isfinite(attention_log)
    both = has_linear & has_attention
    safe_linear = torch.where(
        has_linear, linear_log, torch.zeros_like(linear_log)
    )
    safe_attention = torch.where(
        has_attention, attention_log, torch.zeros_like(attention_log)
    )
    maximum = torch.maximum(safe_linear, safe_attention)
    linear_exponent = torch.where(
        both, safe_linear - maximum, torch.zeros_like(maximum)
    )
    attention_exponent = torch.where(
        both, safe_attention - maximum, torch.zeros_like(maximum)
    )
    linear_weight = torch.where(
        both,
        _checked_exp_nonpositive(linear_exponent),
        torch.zeros_like(maximum),
    )
    attention_weight = torch.where(
        both,
        _checked_exp_nonpositive(attention_exponent),
        torch.zeros_like(maximum),
    )
    normalizer = torch.where(
        both,
        linear_weight + attention_weight,
        torch.ones_like(maximum),
    )
    linear_probability = torch.where(
        both,
        linear_weight / normalizer,
        has_linear.to(maximum.dtype),
    )
    attention_probability = torch.where(
        both,
        attention_weight / normalizer,
        has_attention.to(maximum.dtype),
    )
    output = (
        linear_probability[..., None] * linear_mean
        + attention_probability[..., None] * attention_mean
    )
    return torch.where(
        (has_linear | has_attention)[..., None],
        output,
        torch.zeros_like(output),
    )


def _safe_blend_reference(
    linear_mean: torch.Tensor,
    linear_log: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log: torch.Tensor,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    linear = linear_mean.detach().double().requires_grad_(True)
    linear_mass = linear_log.detach().double().requires_grad_(True)
    attention = attention_mean.detach().double().requires_grad_(True)
    attention_mass = attention_log.detach().double().requires_grad_(True)
    output = _safe_blend_expression(
        linear, linear_mass, attention, attention_mass
    )
    linear_u, linear_r, attention_u, attention_r = torch.autograd.grad(
        output,
        (linear, linear_mass, attention, attention_mass),
        grad_output.double(),
    )
    linear_c = linear_r - torch.sum(
        linear_u * linear.detach(), dim=-1
    )
    return output, (linear_u, linear_c, linear_r, attention_u, attention_r)


@pytest.mark.parametrize("offset", [100.0, 1000.0])
def test_blend_common_positive_logmass_shift_preserves_forward_and_vjp(
    offset: float, precision_policy,
):
    """Exercise comparable, mixed-extrema, single, and empty branch merges."""

    generator = torch.Generator(device="cuda").manual_seed(2026073001)
    shape = (1, 6, 1, 8)
    linear_mean = torch.randn(
        shape, device="cuda", dtype=torch.float32, generator=generator
    )
    attention_mean = torch.randn(
        shape, device="cuda", dtype=torch.float32, generator=generator
    )
    grad_output = torch.randn(
        shape, device="cuda", dtype=torch.float32, generator=generator
    )
    linear_log = torch.tensor(
        [0.0, 0.0, -2000.0, 0.0, -torch.inf, -torch.inf],
        device="cuda",
        dtype=torch.float32,
    ).reshape(shape[:-1])
    attention_log = torch.tensor(
        [-1.0, -2000.0, 0.0, -torch.inf, 0.0, -torch.inf],
        device="cuda",
        dtype=torch.float32,
    ).reshape(shape[:-1])
    shifted_linear = _shift_finite(linear_log, offset)
    shifted_attention = _shift_finite(attention_log, offset)

    finite_shifted = torch.cat(
        (
            shifted_linear[torch.isfinite(shifted_linear)],
            shifted_attention[torch.isfinite(shifted_attention)],
        )
    )
    assert torch.isinf(torch.exp(finite_shifted)).any()

    baseline = blend_log_fwd(
        linear_mean, linear_log, attention_mean, attention_log
    )
    shifted = blend_log_fwd(
        linear_mean, shifted_linear, attention_mean, shifted_attention
    )
    torch.testing.assert_close(shifted, baseline, rtol=0.0, atol=0.0)

    reference, reference_vjp = _safe_blend_reference(
        linear_mean,
        shifted_linear,
        attention_mean,
        shifted_attention,
        grad_output,
    )
    precision_policy.assert_close(shifted.double(), reference, kind="state")
    torch.testing.assert_close(
        shifted.double(), reference, rtol=2e-6, atol=2e-6
    )

    baseline_vjp = blend_log_state_bwd(
        linear_mean,
        linear_log,
        attention_mean,
        attention_log,
        grad_output,
    )
    shifted_vjp = blend_log_state_bwd(
        linear_mean,
        shifted_linear,
        attention_mean,
        shifted_attention,
        grad_output,
    )
    for actual, unshifted, expected in zip(
        shifted_vjp, baseline_vjp, reference_vjp
    ):
        torch.testing.assert_close(
            actual, unshifted, rtol=0.0, atol=0.0
        )
        precision_policy.assert_close(actual.double(), expected, kind="state")
        torch.testing.assert_close(
            actual.double(), expected, rtol=3e-6, atol=3e-6
        )


def test_one_plus_elu_never_calls_exp_with_a_positive_argument(
    monkeypatch: pytest.MonkeyPatch,
):
    """Catch masked inactive-branch overflow, which value checks cannot see."""

    values = torch.tensor(
        [-1000.0, -2.0, -0.0, 0.0, 100.0, 1000.0],
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    upstream = torch.tensor(
        [-1.0, 2.0, -3.0, 4.0, -5.0, 6.0],
        device="cuda",
        dtype=torch.float32,
    )
    original_exp = torch.exp
    observed_maxima: list[float] = []

    def checked_exp(argument: torch.Tensor) -> torch.Tensor:
        observed_maxima.append(float(argument.max().item()))
        assert bool((argument <= 0.0).all())
        return original_exp(argument)

    monkeypatch.setattr(torch, "exp", checked_exp)
    actual = one_plus_elu(values)
    (actual_gradient,) = torch.autograd.grad(
        torch.sum(actual * upstream), values
    )

    safe_input = torch.minimum(
        values.detach(), torch.zeros_like(values)
    )
    expected = torch.where(
        values.detach() >= 0.0,
        1.0 + values.detach(),
        original_exp(safe_input),
    )
    expected_gradient = torch.where(
        values.detach() >= 0.0,
        upstream,
        upstream * original_exp(safe_input),
    )
    # Autograd can reuse the saved forward exponential in backward. Check
    # every actual exp invocation, without requiring redundant recomputation.
    assert observed_maxima
    assert max(observed_maxima) <= 0.0
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        actual_gradient, expected_gradient, rtol=0.0, atol=0.0
    )


def _log_feature_inputs(
    case: str,
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device="cuda").manual_seed(2026073002)
    if case == "mixed":
        q_coordinate = torch.tensor(
            [20.0, 0.0, -20.0, -100.0, -500.0, -1000.0, -1500.0, -2000.0],
            device="cuda",
        )
        k_coordinate = torch.tensor(
            [15.0, -1.0, -30.0, -120.0, -400.0, -900.0, -1600.0, -2100.0],
            device="cuda",
        )
    else:
        q_coordinate = torch.tensor(
            [0.0, -1.0, -4.0, -8.0, -16.0, 2.0, 8.0, 20.0],
            device="cuda",
        )
        k_coordinate = torch.tensor(
            [1.0, -2.0, -5.0, -10.0, -20.0, 3.0, 7.0, 18.0],
            device="cuda",
        )
    token = torch.arange(64, device="cuda", dtype=torch.float32)
    q_log = (
        q_coordinate[None, None, None]
        - (token % 5.0)[None, :, None, None]
    )
    k_log = (
        k_coordinate[None, None, None]
        + (token % 3.0)[None, :, None, None]
    )
    value = torch.randn(
        (1, 64, 1, 4),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    raw_gate = torch.full(
        (1, 64, 1), -0.015625, device="cuda", dtype=torch.float32
    )
    route = (token.to(torch.int64) % 4 != 1)[None, :, None]
    route[:, 0] = True
    grad_mean = torch.randn(
        (1, 64, 1, 4),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    grad_log = torch.randn(
        (1, 64, 1),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    return (
        q_log.bfloat16().contiguous(),
        k_log.bfloat16().contiguous(),
        value,
        raw_gate,
        route,
        grad_mean,
        grad_log,
    )


def _log_feature_reference_vjp(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    grad_mean: torch.Tensor,
    grad_log: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    q64 = q_log.detach().double().requires_grad_(True)
    k64 = k_log.detach().double().requires_grad_(True)
    value64 = value.detach().double().requires_grad_(True)
    gate64 = raw_gate.detach().double().requires_grad_(True)
    result = normalized_log_feature_gla_reference(
        q64,
        k64,
        value64,
        gate64,
        route,
        scale=scale,
    )
    gradients = torch.autograd.grad(
        (result.mean, result.log_mass),
        (q64, k64, value64, gate64),
        (grad_mean.double(), grad_log.double()),
    )
    return result, gradients


def test_log_feature_fp64_reference_masks_absent_lanes_before_exp(
    monkeypatch: pytest.MonkeyPatch,
):
    """An inactive absent lane must not form zero minus a negative maximum."""

    q_log = torch.tensor(
        [[[[-600.0, -torch.inf, -700.0, -torch.inf]]]],
        device="cuda",
        dtype=torch.float64,
    )
    k_log = torch.tensor(
        [[[[-400.0, -torch.inf, -500.0, -torch.inf]]]],
        device="cuda",
        dtype=torch.float64,
    )
    value = torch.tensor(
        [[[[1.25, -0.75]]]], device="cuda", dtype=torch.float64
    )
    raw_gate = torch.full(
        (1, 1, 1), -0.25, device="cuda", dtype=torch.float64
    )
    route = torch.ones((1, 1, 1), device="cuda", dtype=torch.bool)
    pair = q_log + k_log
    present = torch.isfinite(pair)
    maximum = pair[present].max()
    unsafe_inactive_exponent = torch.where(
        present,
        pair,
        torch.zeros_like(pair),
    ) - maximum
    assert torch.isinf(torch.exp(unsafe_inactive_exponent)).any()

    safe_exponent = torch.where(
        present,
        pair - maximum,
        torch.zeros_like(pair),
    )
    weight = torch.where(
        present,
        _checked_exp_nonpositive(safe_exponent),
        torch.zeros_like(pair),
    )
    expected_log = maximum + torch.log(weight.sum()) + math.log(0.5)
    expected_state_mean = torch.where(
        torch.isfinite(k_log[..., None]),
        value[..., None, :],
        torch.zeros(
            (1, 1, 1, 4, 2),
            device="cuda",
            dtype=torch.float64,
        ),
    )[:, 0]

    original_exp = torch.exp
    observed_maxima: list[float] = []

    def checked_exp(argument: torch.Tensor) -> torch.Tensor:
        finite = torch.isfinite(argument)
        if bool(finite.any()):
            observed_maxima.append(float(argument[finite].max().item()))
            assert bool((argument[finite] <= 0.0).all())
        return original_exp(argument)

    monkeypatch.setattr(torch, "exp", checked_exp)
    result = normalized_log_feature_gla_reference(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        scale=0.5,
    )

    assert observed_maxima
    assert max(observed_maxima) <= 0.0
    torch.testing.assert_close(
        result.mean,
        value,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        result.log_mass,
        expected_log.reshape(1, 1, 1),
        rtol=0.0,
        atol=1e-14,
    )
    torch.testing.assert_close(
        result.final_state.mean,
        expected_state_mean,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        result.final_state.log_mass,
        k_log[:, 0],
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize(
    ("case", "offset"),
    [
        pytest.param("ordinary", 100.0, id="plus-100"),
        pytest.param("ordinary", 1000.0, id="plus-1000"),
        pytest.param("mixed", 1000.0, id="mixed-extrema"),
    ],
)
def test_log_feature_common_positive_gauge_preserves_mean_and_vjp(
    case: str,
    offset: float,
    precision_policy,
):
    """Large positive BF16 query/key features retain accurate outputs and gradients."""

    (
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        grad_mean,
        grad_log,
    ) = _log_feature_inputs(case)
    shifted_q = q_log + offset
    shifted_k = k_log + offset
    assert torch.isinf(torch.exp(shifted_q)).any()
    assert torch.isinf(torch.exp(shifted_k)).any()
    scale = q_log.shape[-1] ** -0.5

    result = chunk_log_state_gla_fwd(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        scale=scale,
    )
    base_mean = result.linear_mean
    base_log = result.linear_log
    base_state = result.final_state
    base_aux = result.auxiliaries
    result = chunk_log_state_gla_fwd(
        shifted_q,
        shifted_k,
        value,
        raw_gate,
        route,
        scale=scale,
    )
    shifted_mean = result.linear_mean
    shifted_log = result.linear_log
    shifted_state = result.final_state
    shifted_aux = result.auxiliaries
    from fla.ops.ark.log_state_recurrence.chunk_bwd import prepare_matrix_backward

    base_aux = prepare_matrix_backward(
        q_log, k_log, value.float(), route, base_aux, raw_gate,
    )
    shifted_aux = prepare_matrix_backward(
        shifted_q, shifted_k, value.float(), route, shifted_aux, raw_gate,
    )
    base_vjp = chunk_log_state_gla_bwd(
        k_log,
        value,
        route,
        base_aux,
        grad_mean,
        grad_log,
        q_log=q_log, raw_gate=raw_gate, scale=scale,
    )
    shifted_vjp = chunk_log_state_gla_bwd(
        shifted_k,
        value,
        route,
        shifted_aux,
        grad_mean,
        grad_log,
        q_log=shifted_q, raw_gate=raw_gate, scale=scale,
    )
    from tests.ark_low_precision_baseline import low_precision_log_feature_reference

    # The BF16 shift may round individual features differently. Compare each
    # execution against an FP64 reference built from the actual BF16 inputs.
    for label, q, k, mean, log, state, vjp in (
        ("unshifted", q_log, k_log, base_mean, base_log, base_state, base_vjp),
        ("shifted", shifted_q, shifted_k, shifted_mean, shifted_log,
         shifted_state, shifted_vjp),
    ):
        reference, reference_vjp = _log_feature_reference_vjp(
            q, k, value, raw_gate, route, grad_mean, grad_log, scale=scale,
        )
        baseline = None
        baseline_vjp = (None,) * 4
        if precision_policy.requires_baseline("forward") or precision_policy.requires_baseline("backward"):
            baseline, gradients = low_precision_log_feature_reference(
                q, k, value, raw_gate, route,
                torch.zeros_like(grad_mean), torch.full_like(grad_log, -torch.inf),
                grad_mean, scale=scale, log_upstream=grad_log,
            )
            assert gradients is not None
            baseline_vjp = gradients[:4]
        precision_policy.assert_close(
            mean.double(), reference.mean, baseline=baseline, kind="forward",
            msg=lambda err: f"{label} mean: {err}",
        )
        precision_policy.assert_close(
            log.double(), reference.log_mass, kind="log",
            msg=lambda err: f"{label} log mass: {err}",
        )
        precision_policy.assert_close(
            state.mean.double(), reference.final_state.mean, kind="state",
            msg=lambda err: f"{label} state mean: {err}",
        )
        precision_policy.assert_close(
            state.log_mass.double(), reference.final_state.log_mass, kind="log",
            msg=lambda err: f"{label} state log mass: {err}",
        )
        for name, actual, expected, low in zip(
            ("q", "k", "value", "gate"), vjp, reference_vjp, baseline_vjp,
        ):
            precision_policy.assert_close(
                actual.double(), expected, baseline=low, kind="backward",
                msg=lambda err: f"{label} {name} gradient: {err}",
            )


def _safe_packed_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    key_idx: torch.Tensor,
    q_pos_start: torch.Tensor,
    logf_cumsum: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, query_tokens, query_heads, _ = q.shape
    key_heads = k.shape[2]
    group_size = query_heads // key_heads
    head_to_kv = torch.arange(query_heads, device=q.device) // group_size
    expanded_k = k[:, :, head_to_kv]
    expanded_value = value[:, :, head_to_kv]
    key_position = key_idx[:, :, head_to_kv].transpose(1, 2)
    query_position = (
        q_pos_start[:, None, :]
        + torch.arange(query_tokens, device=q.device)[None, :, None]
    )
    logits = torch.einsum("bqhd,bkhd->bqhk", q, expanded_k) * scale
    query_log = torch.gather(
        logf_cumsum, 1, query_position.to(torch.int64)
    )
    key_log = torch.gather(
        logf_cumsum.transpose(1, 2),
        2,
        key_position.clamp_min(0).to(torch.int64),
    )
    logits = logits + query_log[..., None] - key_log[:, None]
    allowed = (key_position[:, None] >= 0) & (
        key_position[:, None] <= query_position[..., None]
    )
    logits = logits.masked_fill(~allowed, -torch.inf)
    maximum = torch.max(logits, dim=-1).values
    exponent = logits - maximum[..., None]
    weight = _checked_exp_nonpositive(exponent)
    normalizer = weight.sum(dim=-1)
    probability = weight / normalizer[..., None]
    output = torch.einsum(
        "bqhk,bkhd->bqhd", probability, expanded_value
    )
    log_norm = maximum + torch.log(normalizer)
    return output, log_norm, logits


def _packed_attention_sentinel_inputs(
    case: str,
) -> tuple[torch.Tensor, ...]:
    offset = 100.0 if case == "plus-100" else 1000.0
    delta = (
        torch.tensor([0.0, -1.0, -5.0, -20.0], device="cuda")
        if case != "mixed-extrema"
        else torch.tensor([0.0, -1.0, -1000.0, -2000.0], device="cuda")
    )
    B, TQ, TK, HQ, HK, D, V = 1, 1, 4, 2, 1, 32, 16
    scale = D**-0.5
    q = torch.ones(
        (B, TQ, HQ, D),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    k = torch.full(
        (B, TK, HK, D),
        offset / math.sqrt(D),
        device="cuda",
        dtype=torch.float32,
    )
    k[:, :, :, 0] += delta[None, :, None] / scale
    k.requires_grad_(True)
    generator = torch.Generator(device="cuda").manual_seed(2026073003)
    value = torch.randn(
        (B, TK, HK, V),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
        requires_grad=True,
    )
    key_idx = torch.arange(
        TK, device="cuda", dtype=torch.long
    )[None, :, None]
    q_pos_start = torch.full(
        (B, HQ), TK - 1, device="cuda", dtype=torch.int32
    )
    logf_cumsum = torch.zeros(
        (B, TK, HQ),
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    n_valid = torch.full(
        (B, HK), TK, device="cuda", dtype=torch.int32
    )
    return (
        q,
        k,
        value,
        key_idx,
        q_pos_start,
        logf_cumsum,
        n_valid,
        scale,
    )


@pytest.mark.parametrize(
    "case", ["plus-100", "plus-1000", "mixed-extrema"]
)
def test_packed_attention_positive_logits_match_max_shifted_fp64_vjp(
    case: str, precision_policy,
):
    device_name = torch.cuda.get_device_name().upper()
    if "H100" not in device_name and "B300" not in device_name:
        pytest.skip(f"attention causal launch profiles do not support {device_name}")
    (
        q,
        k,
        value,
        key_idx,
        q_pos_start,
        logf_cumsum,
        n_valid,
        scale,
    ) = _packed_attention_sentinel_inputs(case)

    output, log_norm = packed_causal_attention(
        q,
        k,
        value,
        key_idx=key_idx,
        q_pos_start=q_pos_start,
        scaling=scale,
        n_valid=n_valid,
        logf_cumsum=logf_cumsum,
    )
    generator = torch.Generator(device="cuda").manual_seed(2026073004)
    grad_output = torch.randn(
        output.shape,
        device="cuda",
        dtype=output.dtype,
        generator=generator,
    )
    grad_log = torch.randn(
        log_norm.shape,
        device="cuda",
        dtype=log_norm.dtype,
        generator=generator,
    )
    actual_gradients = torch.autograd.grad(
        (output, log_norm),
        (q, k, value, logf_cumsum),
        (grad_output, grad_log),
    )

    reference_leaves = tuple(
        tensor.detach().double().requires_grad_(True)
        for tensor in (q, k, value, logf_cumsum)
    )
    reference_output, reference_log, raw_logits = _safe_packed_attention_reference(
        reference_leaves[0],
        reference_leaves[1],
        reference_leaves[2],
        key_idx,
        q_pos_start,
        reference_leaves[3],
        scale=scale,
    )
    assert float(raw_logits.max().item()) >= 99.0
    assert torch.isinf(torch.exp(raw_logits.float())).any()
    reference_gradients = torch.autograd.grad(
        (reference_output, reference_log),
        reference_leaves,
        (grad_output.double(), grad_log.double()),
    )
    from tests.ops.packed_attention_reference import packed_attention_reference
    low = packed_attention_reference(q, k, value, q_pos_start, logf_cumsum, scale, key_idx,
                                     n_valid=n_valid, compute_dtype=q.dtype)
    precision_policy.assert_close(output.double(), reference_output, baseline=low[0], kind="forward")
    precision_policy.assert_close(log_norm.double(), reference_log, kind="log")
    torch.testing.assert_close(
        output.double(), reference_output, rtol=4e-4, atol=4e-4
    )
    torch.testing.assert_close(
        log_norm.double(), reference_log, rtol=4e-5, atol=3e-3
    )
    low_grads = torch.autograd.grad(low, (q, k, value, logf_cumsum), (grad_output, grad_log))
    for actual, expected, base in zip(actual_gradients, reference_gradients, low_grads):
        precision_policy.assert_close(actual.double(), expected, baseline=base, kind="backward")
        torch.testing.assert_close(
            actual.double(), expected, rtol=4e-3, atol=4e-3
        )


@pytest.mark.parametrize(
    "case", ["plus-100", "plus-1000", "mixed-extrema"]
)
def test_packed_attention_decode_positive_logits_match_max_shifted_fp64_oracle(
    case: str, precision_policy,
):
    device_name = torch.cuda.get_device_name().upper()
    if "H100" not in device_name and "B300" not in device_name:
        pytest.skip(f"attention causal launch profiles do not support {device_name}")
    (
        q,
        k,
        value,
        key_idx,
        q_pos_start,
        logf_cumsum,
        n_valid,
        scale,
    ) = _packed_attention_sentinel_inputs(case)
    output, log_norm = (
        packed_attention_decode_one_step(
            q.detach(),
            k.detach(),
            value.detach(),
            key_idx,
            q_pos_start,
            logf_cumsum.detach(),
            scaling=scale,
            n_valid=n_valid,
        )
    )
    reference_output, reference_log, raw_logits = _safe_packed_attention_reference(
        q.detach().double(),
        k.detach().double(),
        value.detach().double(),
        key_idx,
        q_pos_start,
        logf_cumsum.detach().double(),
        scale=scale,
    )
    assert float(raw_logits.max().item()) >= 99.0
    assert torch.isinf(torch.exp(raw_logits.float())).any()
    from tests.ops.packed_attention_reference import packed_attention_reference
    low = packed_attention_reference(q, k, value, q_pos_start, logf_cumsum, scale, key_idx,
                                     n_valid=n_valid, compute_dtype=q.dtype)
    precision_policy.assert_close(output.double(), reference_output, baseline=low[0], kind="forward")
    precision_policy.assert_close(log_norm.double(), reference_log, kind="log")
    torch.testing.assert_close(
        output.double(), reference_output, rtol=4e-4, atol=4e-4
    )
    torch.testing.assert_close(
        log_norm.double(), reference_log, rtol=4e-5, atol=3e-3
    )


@pytest.mark.parametrize("positive_gate", [1e-6, 100.0, 1000.0])
def test_prefill_rejects_positive_decay_gate(
    positive_gate: float, monkeypatch):
    monkeypatch.setenv("DEBUG_MODE", "1")
    q_log = torch.zeros(
        (1, 64, 1, 4), device="cuda", dtype=torch.float32
    )
    k_log = torch.zeros_like(q_log)
    value = torch.zeros(
        (1, 64, 1, 4), device="cuda", dtype=torch.bfloat16
    )
    raw_gate = torch.full(
        (1, 64, 1),
        positive_gate,
        device="cuda",
        dtype=torch.float32,
    )
    route = torch.ones(
        (1, 64, 1), device="cuda", dtype=torch.bool
    )
    attention_mean = torch.zeros_like(value)
    attention_log = torch.full(
        (1, 64, 1), -torch.inf, device="cuda", dtype=torch.float32
    )
    with pytest.raises(ValueError, match="nonpositive"):
        normalized_ark_log_feature_prefill(
            q_log,
            k_log,
            value,
            raw_gate,
            route,
            attention_mean,
            attention_log,
            scale=0.5,
        )
    with pytest.raises(ValueError, match="nonpositive"):
        normalized_log_feature_gla_reference(
            q_log.double(),
            k_log.double(),
            value.double(),
            raw_gate.double(),
            route,
            scale=0.5,
        )


def _minimal_decode_inputs() -> dict[str, object]:
    B, HQ, H, HK, K, V, TK = 1, 1, 1, 1, 16, 16, 1
    storage = torch.bfloat16
    q_log = torch.zeros(
        (B, 1, HQ, K), device="cuda", dtype=torch.float32
    )
    k_log = torch.zeros(
        (B, 1, H, K), device="cuda", dtype=torch.float32
    )
    value = torch.zeros(
        (B, 1, H, V), device="cuda", dtype=storage
    )
    q_attn = torch.zeros(
        (B, 1, HQ, K), device="cuda", dtype=storage
    )
    k_buf = torch.zeros(
        (B, TK, HK, K), device="cuda", dtype=storage
    )
    v_buf = torch.zeros(
        (B, TK, HK, V), device="cuda", dtype=storage
    )
    key_idx = torch.full(
        (B, TK, HK), -1, device="cuda", dtype=torch.long
    )
    q_pos = torch.zeros(
        (B, HQ), device="cuda", dtype=torch.int32
    )
    log_cum = torch.zeros(
        (B, 1, HQ), device="cuda", dtype=torch.float32
    )
    logk = torch.zeros(
        (B, TK, HK), device="cuda", dtype=torch.float32
    )
    n_valid = torch.zeros(
        (B, HK), device="cuda", dtype=torch.int32
    )
    route = torch.ones(
        (B, 1, H), device="cuda", dtype=torch.bool
    )
    return {
        "q_log": q_log,
        "k_log": k_log,
        "value": value,
        "q_attn": q_attn,
        "k_buf": k_buf,
        "v_buf": v_buf,
        "key_idx": key_idx,
        "q_pos": q_pos,
        "log_cum": log_cum,
        "logk": logk,
        "n_valid": n_valid,
        "route": route,
    }


def test_stable_decode_rejects_positive_decay_gate(monkeypatch, state_dtype):
    monkeypatch.setenv("DEBUG_MODE", "1")
    if os.environ.get("ARK_POSITIVE_GATE_TEST_CHILD") != "1":
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-s", "--precision=baseline-budget", f"{__file__}::test_stable_decode_rejects_positive_decay_gate[{str(state_dtype).removeprefix('torch.')}]"],
            env={**os.environ, "ARK_POSITIVE_GATE_TEST_CHILD": "1"},
            capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "nonpositive" in result.stdout + result.stderr
        return
    inputs = _minimal_decode_inputs()
    state = LogArkState(
        torch.zeros(
            (1, 1, 16, 16), device="cuda", dtype=state_dtype
        ),
        torch.zeros(
            (1, 1, 16), device="cuda", dtype=state_dtype
        ),
    )
    def synchronous_assert(condition, message):
        if not bool(condition):
            raise RuntimeError(message)

    monkeypatch.setattr(torch, "_assert_async", synchronous_assert)
    with pytest.raises(RuntimeError, match="nonpositive|device-side assert triggered"):
        fused_decode_step_logstate(
            q_feature_log=inputs["q_log"],
            k_feature_log=inputs["k_log"],
            v_linear=inputs["value"],
            linear_route=inputs["route"],
            logf_linear=torch.full(
                (1, 1, 1), 1000.0, device="cuda"
            ),
            q_attn=inputs["q_attn"],
            k_buf=inputs["k_buf"],
            v_buf=inputs["v_buf"],
            key_idx=inputs["key_idx"],
            q_pos_start=inputs["q_pos"],
            logf_cumsum=inputs["log_cum"],
            logk_buf=inputs["logk"],
            attention_scale=0.25,
            linear_scale=0.25,
            initial_state=state,
            n_valid=inputs["n_valid"],
        )
        torch.cuda.synchronize()
