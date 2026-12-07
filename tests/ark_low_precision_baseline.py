"""Eager low-precision PyTorch baseline for strict Ark prefill tests.

The baseline evaluates the same canonical ``(log_mass, mean)`` recurrence as
the production strict path using ordinary PyTorch operations:

* low-precision inputs retain their FP16/BF16 storage values;
* log features, gates, log mass, recurrent means, probabilities, blend
  weights, and arithmetic use FP32;
* the readout contracts BF16 operands with FP32 accumulation and output;
* the completed output is narrowed to the value storage dtype;
* activation inputs and their gradients retain their original storage dtype.

This is the explicitly named low-precision baseline for the baseline-budget relative
error budget.  It is independent of the Triton implementation.
"""

from __future__ import annotations

import math

import torch

from fla.modules.activations import exp_log_feature, one_plus_elu_log_feature


def _bf16_bmm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.is_cuda:
        return torch.bmm(a, b, out_dtype=torch.float32)
    # Emulate the CUDA-only overload with exact products of the BF16 operands.
    return (a.float().unsqueeze(-1) * b.float().unsqueeze(-3)).sum(dim=-2)


class _BF16Readout(torch.autograd.Function):
    # PyTorch does not differentiate the bmm overload with out_dtype.
    @staticmethod
    def forward(ctx, probability, state_mean):
        ctx.save_for_backward(probability, state_mean)
        return _bf16_bmm_fp32(probability, state_mean)

    @staticmethod
    def backward(ctx, grad_output):
        probability, state_mean = ctx.saved_tensors
        grad = grad_output.to(torch.bfloat16)
        grad_probability = grad_state = None
        if ctx.needs_input_grad[0]:
            grad_probability = _bf16_bmm_fp32(grad, state_mean.transpose(-2, -1)).to(torch.bfloat16)
        if ctx.needs_input_grad[1]:
            grad_state = _bf16_bmm_fp32(probability.transpose(-2, -1), grad).to(torch.bfloat16)
        return grad_probability, grad_state


def _merge_barycenters(
    mean_a: torch.Tensor,
    log_a: torch.Tensor,
    mean_b: torch.Tensor,
    log_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    present_a = torch.isfinite(log_a)
    present_b = torch.isfinite(log_b)
    both = present_a & present_b
    safe_a = torch.where(present_a, log_a, torch.zeros_like(log_a))
    safe_b = torch.where(present_b, log_b, torch.zeros_like(log_b))
    both_log = torch.logaddexp(safe_a, safe_b)
    alpha = torch.where(
        both,
        torch.exp(safe_a - both_log),
        torch.zeros_like(both_log),
    )
    beta = torch.where(
        both,
        torch.exp(safe_b - both_log),
        torch.zeros_like(both_log),
    )
    merged_mean = alpha[..., None] * mean_a + beta[..., None] * mean_b
    merged_mean = torch.where(
        (present_a & ~present_b)[..., None],
        mean_a,
        merged_mean,
    )
    merged_mean = torch.where(
        (present_b & ~present_a)[..., None],
        mean_b,
        merged_mean,
    )
    present = present_a | present_b
    merged_mean = torch.where(
        present[..., None],
        merged_mean,
        torch.zeros_like(merged_mean),
    )
    merged_log = torch.where(
        both,
        both_log,
        torch.where(
            present_a,
            log_a,
            torch.where(
                present_b,
                log_b,
                torch.full_like(log_a, -torch.inf),
            ),
        ),
    )
    return merged_mean, merged_log


def eager_log_feature_prefill(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log: torch.Tensor,
    *,
    scale: float,
    return_log_mass: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run strict normalized Ark eagerly with FP32 accumulator state."""

    B, T, HQ, D = q_log.shape
    HS = k_log.shape[2]
    V = value.shape[-1]
    group = HQ // HS
    log_dtype = torch.promote_types(
        torch.promote_types(q_log.dtype, k_log.dtype),
        raw_gate.dtype,
    )
    log_dtype = torch.promote_types(log_dtype, torch.float32)
    mean_dtype = torch.float32
    q_work = q_log.to(log_dtype)
    k_work = k_log.to(log_dtype)
    gate_work = raw_gate.to(log_dtype)
    attention_log_work = attention_log.to(log_dtype)
    state_mean = torch.zeros(
        (B, HS, D, V),
        device=value.device,
        dtype=mean_dtype,
    )
    state_log = torch.full(
        (B, HS, D),
        -torch.inf,
        device=value.device,
        dtype=log_dtype,
    )
    log_scale = math.log(float(scale))
    outputs: list[torch.Tensor] = []
    output_logs: list[torch.Tensor] = []

    for token in range(T):
        gate_token = gate_work[:, token]
        gate_is_finite = torch.isfinite(gate_token)
        survives = torch.isfinite(state_log) & gate_is_finite[..., None]
        safe_gate = torch.where(
            gate_is_finite,
            gate_token,
            torch.zeros_like(gate_token),
        )
        state_log = torch.where(
            survives,
            state_log + safe_gate[..., None],
            torch.full_like(state_log, -torch.inf),
        )
        state_mean = torch.where(
            survives[..., None],
            state_mean,
            torch.zeros_like(state_mean),
        )

        key_present = route[:, token, :, None] & torch.isfinite(
            k_work[:, token]
        )
        incoming_log = torch.where(
            key_present,
            k_work[:, token],
            torch.full_like(k_work[:, token], -torch.inf),
        )
        incoming_mean = (
            value[:, token].to(mean_dtype)[:, :, None, :].expand(B, HS, D, V)
        )
        incoming_mean = torch.where(
            key_present[..., None],
            incoming_mean,
            torch.zeros_like(incoming_mean),
        )
        state_mean, state_log = _merge_barycenters(
            state_mean,
            state_log,
            incoming_mean,
            incoming_log,
        )
        assert state_mean.dtype == mean_dtype
        assert state_log.dtype == log_dtype

        query_log = q_work[:, token]
        repeated_log = state_log.repeat_interleave(group, dim=1)
        repeated_mean = state_mean.repeat_interleave(group, dim=1)
        leaf_present = torch.isfinite(query_log) & torch.isfinite(repeated_log)
        safe_leaf = torch.where(
            leaf_present,
            query_log + repeated_log,
            torch.zeros_like(query_log),
        )
        row_present = leaf_present.any(dim=-1)
        maximum = torch.max(
            torch.where(
                leaf_present,
                safe_leaf,
                torch.full_like(safe_leaf, -torch.inf),
            ),
            dim=-1,
        ).values
        safe_maximum = torch.where(
            row_present,
            maximum,
            torch.zeros_like(maximum),
        )
        # Mask before exp: where evaluates both branches, including absent
        # leaves whose placeholder zero can exceed a negative row maximum.
        weight = torch.where(
            leaf_present,
            torch.exp(
                torch.where(leaf_present, safe_leaf - safe_maximum[..., None], 0.0)
            ),
            torch.zeros_like(safe_leaf),
        )
        mass = weight.sum(dim=-1)
        safe_mass = torch.where(row_present, mass, torch.ones_like(mass))
        probability = (weight / safe_mass[..., None]).to(torch.bfloat16)
        readout_state = repeated_mean.to(torch.bfloat16)
        linear_mean = _BF16Readout.apply(
            probability.reshape(B * HQ, 1, D), readout_state.reshape(B * HQ, D, V),
        ).reshape(B, HQ, V)
        linear_mean = torch.where(
            row_present[..., None],
            linear_mean,
            torch.zeros_like(linear_mean),
        )
        linear_log = torch.where(
            row_present,
            safe_maximum + torch.log(safe_mass) + log_scale,
            torch.full_like(safe_maximum, -torch.inf),
        )
        output_logs.append(linear_log)

        attention_log_token = attention_log_work[:, token]
        has_linear = torch.isfinite(linear_log)
        has_attention = torch.isfinite(attention_log_token)
        both = has_linear & has_attention
        safe_linear = torch.where(
            has_linear,
            linear_log,
            torch.zeros_like(linear_log),
        )
        safe_attention = torch.where(
            has_attention,
            attention_log_token,
            torch.zeros_like(attention_log_token),
        )
        both_total = torch.logaddexp(safe_linear, safe_attention)
        total = torch.where(
            both,
            both_total,
            torch.where(
                has_linear,
                linear_log,
                torch.where(
                    has_attention,
                    attention_log_token,
                    torch.zeros_like(attention_log_token),
                ),
            ),
        )
        # An absent branch must not exponentiate zero minus a very negative
        # total: its masked infinity would otherwise poison the VJP.
        linear_weight = torch.where(
            has_linear,
            torch.exp(torch.where(has_linear, safe_linear - total, 0.0)),
            torch.zeros_like(total),
        ).to(mean_dtype)
        attention_weight = torch.where(
            has_attention,
            torch.exp(torch.where(has_attention, safe_attention - total, 0.0)),
            torch.zeros_like(total),
        ).to(mean_dtype)
        assert linear_weight.dtype == mean_dtype
        assert attention_weight.dtype == mean_dtype
        output = (
            linear_weight[..., None] * linear_mean
            + attention_weight[..., None] * attention_mean[:, token].to(mean_dtype)
        )
        output = torch.where(
            (has_linear | has_attention)[..., None],
            output,
            torch.zeros_like(output),
        )
        assert output.dtype == mean_dtype
        outputs.append(output.to(value.dtype))

    stacked_output = torch.stack(outputs, dim=1)
    assert stacked_output.dtype == value.dtype
    if return_log_mass:
        stacked_log_mass = torch.stack(output_logs, dim=1)
        assert stacked_log_mass.dtype == log_dtype
        return stacked_output, stacked_log_mass
    return stacked_output


def _clone_leaf(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().clone().requires_grad_(True)


def low_precision_log_feature_reference(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log: torch.Tensor,
    upstream: torch.Tensor | None,
    *,
    scale: float,
    log_upstream: torch.Tensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
    """Return eager low-precision output and, when requested, its VJP."""

    leaves = tuple(
        _clone_leaf(tensor)
        for tensor in (
            q_log,
            k_log,
            value,
            raw_gate,
            attention_mean,
            attention_log,
        )
    )
    result = eager_log_feature_prefill(
        leaves[0],
        leaves[1],
        leaves[2],
        leaves[3],
        route,
        leaves[4],
        leaves[5],
        scale=scale,
        return_log_mass=log_upstream is not None,
    )
    if log_upstream is None:
        assert isinstance(result, torch.Tensor)
        output = result
    else:
        assert isinstance(result, tuple)
        output, log_mass = result
    if upstream is None and log_upstream is None:
        return output, None
    if upstream is None or log_upstream is None:
        raise AssertionError(
            "mean and log upstream gradients must be provided together"
        )
    gradients = torch.autograd.grad(
        (output, log_mass),
        leaves,
        (
            upstream.detach().to(output.dtype),
            log_upstream.detach().to(log_mass.dtype),
        ),
    )
    return output, gradients


def low_precision_feature_reference(
    feature_map: str,
    q_input: torch.Tensor,
    k_input: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log: torch.Tensor,
    upstream: torch.Tensor | None,
    *,
    scale: float,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
    """Apply the strict feature map, then run the eager native-dtype baseline."""

    leaves = tuple(
        _clone_leaf(tensor)
        for tensor in (
            q_input,
            k_input,
            value,
            raw_gate,
            attention_mean,
            attention_log,
        )
    )
    if feature_map == "exp":
        q_log = exp_log_feature(leaves[0])
        k_log = exp_log_feature(leaves[1])
    elif feature_map == "1+elu":
        q_log = one_plus_elu_log_feature(leaves[0])
        k_log = one_plus_elu_log_feature(leaves[1])
    else:
        raise AssertionError(f"unsupported strict feature map {feature_map!r}")
    output = eager_log_feature_prefill(
        q_log,
        k_log,
        leaves[2],
        leaves[3],
        route,
        leaves[4],
        leaves[5],
        scale=scale,
    )
    if upstream is None:
        return output, None
    gradients = torch.autograd.grad(
        output,
        leaves,
        upstream.detach().to(output.dtype),
    )
    return output, gradients


__all__ = [
    "eager_log_feature_prefill",
    "low_precision_feature_reference",
    "low_precision_log_feature_reference",
]
