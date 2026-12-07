"""Test-only standalone blend kernels for log-state numerical checks.

Production blends inside the recurrent operator; these helpers exercise the
blend arithmetic independently and do not provide an autograd operator.
"""

from __future__ import annotations

import torch
from fla.debug_utils import debug_enabled
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _blend_log_fwd_kernel(
    linear_mean,
    linear_log_mass,
    attention_mean,
    attention_log_mass,
    output,
    valid,
    D: tl.constexpr,
    BD: tl.constexpr,
    ROWS: tl.constexpr,
    BR: tl.constexpr,
    WIDE: tl.constexpr = False,
):
    compute: tl.constexpr = tl.float64 if WIDE else tl.float32
    row = tl.program_id(0) * BR + tl.arange(0, BR)[:, None]
    row_present = row < ROWS
    lane = tl.arange(0, BD)[None, :]
    lane_present = lane < D
    if valid is not None:
        # Validate original log coordinates before any working-dtype conversion.
        ll = tl.load(linear_log_mass + row, row_present, -float("inf"))
        lt = tl.load(attention_log_mass + row, row_present, -float("inf"))
        ok = (ll == ll) & (ll != float("inf")) & (lt == lt) & (lt != float("inf"))
        tl.atomic_min(valid, 0, mask=tl.min(tl.reshape(ok, (BR,)).to(tl.int32), 0) == 0)
    linear_log = tl.load(linear_log_mass + row, row_present, -float("inf")).to(compute)
    attention_log = tl.load(attention_log_mass + row, row_present, -float("inf")).to(compute)
    has_linear = (linear_log > -float("inf")) & (linear_log < float("inf"))
    has_attention = (attention_log > -float("inf")) & (attention_log < float("inf"))
    both = has_linear & has_attention
    maximum = tl.maximum(linear_log, attention_log)
    safe_maximum = tl.where(both, maximum, 0.0)
    minimum = tl.minimum(linear_log, attention_log)
    # Guard the exponent itself: tl.where evaluates both value expressions.
    # Missing or invalid masses must not evaluate a positive exponential.
    shift = tl.where(both, minimum - safe_maximum, -float("inf"))
    small_weight = libdevice.exp(shift)
    small_probability = small_weight / (1.0 + small_weight)
    linear_is_dominant = linear_log >= attention_log
    offset = row * D + lane
    linear_value = tl.load(
        linear_mean + offset, mask=lane_present & row_present, other=0.0
    ).to(compute)
    attention_value = tl.load(
        attention_mean + offset, mask=lane_present & row_present, other=0.0
    ).to(compute)
    dominant_value = tl.where(linear_is_dominant, linear_value, attention_value)
    other_value = tl.where(linear_is_dominant, attention_value, linear_value)
    result = dominant_value + small_probability * (other_value - dominant_value)
    result = tl.where(has_linear & ~has_attention, linear_value, result)
    result = tl.where(has_attention & ~has_linear, attention_value, result)
    # A nonnegative feature map may produce a query with no positive overlap
    # with either routed branch (ReLU makes this common).  The normalized
    # zero-mass row has no contributing values, so use the same zero extension
    # as the decode path and emit zero cotangents in the VJP below.
    result = tl.where(has_linear | has_attention, result, 0.0)
    tl.store(output + offset, result, mask=lane_present & row_present)


@triton.jit
def _blend_log_state_bwd_kernel(
    linear_mean,
    linear_log_mass,
    attention_mean,
    attention_log_mass,
    grad_output,
    linear_u,
    attention_u,
    linear_c,
    linear_r,
    attention_r,
    valid,
    D: tl.constexpr,
    BD: tl.constexpr,
    ROWS: tl.constexpr,
    BR: tl.constexpr,
    WIDE: tl.constexpr,
):
    """Emit branch vectors and scalar cotangents in one pass.

    ``WIDE`` follows the caller's dtype: FP32 for production means and
    gradients, FP64 only when the caller hands in FP64 tensors.
    """

    compute: tl.constexpr = tl.float64 if WIDE else tl.float32
    row = tl.program_id(0) * BR + tl.arange(0, BR)[:, None]
    row_present = row < ROWS
    lane = tl.arange(0, BD)[None, :]
    lane_present = lane < D
    if valid is not None:
        # Validate original log coordinates before any working-dtype conversion.
        ll = tl.load(linear_log_mass + row, row_present, -float("inf"))
        lt = tl.load(attention_log_mass + row, row_present, -float("inf"))
        ok = (ll == ll) & (ll != float("inf")) & (lt == lt) & (lt != float("inf"))
        tl.atomic_min(valid, 0, mask=tl.min(tl.reshape(ok, (BR,)).to(tl.int32), 0) == 0)
    linear_log = tl.load(linear_log_mass + row, row_present, -float("inf")).to(compute)
    attention_log = tl.load(attention_log_mass + row, row_present, -float("inf")).to(compute)
    has_linear = (linear_log > -float("inf")) & (linear_log < float("inf"))
    has_attention = (attention_log > -float("inf")) & (attention_log < float("inf"))
    both = has_linear & has_attention
    maximum = tl.maximum(linear_log, attention_log)
    safe_maximum = tl.where(both, maximum, 0.0)
    p_linear = tl.where(
        both,
        libdevice.exp(tl.where(both, linear_log - safe_maximum, 0.0)),
        0.0,
    )
    p_attention = tl.where(
        both,
        libdevice.exp(tl.where(both, attention_log - safe_maximum, 0.0)),
        0.0,
    )
    w_linear = p_linear
    w_attention = p_attention
    mass = p_linear + p_attention
    safe_mass = tl.where(both, mass, 1.0)
    p_linear = tl.where(both, p_linear / safe_mass, 0.0)
    p_attention = tl.where(both, p_attention / safe_mass, 0.0)
    p_linear = tl.where(has_linear & ~has_attention, 1.0, p_linear)
    p_attention = tl.where(has_attention & ~has_linear, 1.0, p_attention)
    offset = row * D + lane
    grad = tl.load(grad_output + offset, mask=lane_present & row_present, other=0.0).to(
        compute
    )
    linear_u_value = tl.where(has_linear, p_linear * grad, 0.0)
    attention_u_value = tl.where(has_attention, p_attention * grad, 0.0)
    linear_mean_value = tl.load(
        linear_mean + offset, mask=lane_present & row_present, other=0.0
    ).to(compute)
    attention_mean_value = tl.load(
        attention_mean + offset, mask=lane_present & row_present, other=0.0
    ).to(compute)
    tl.store(
        linear_u + offset,
        linear_u_value,
        mask=lane_present & row_present,
    )
    tl.store(
        attention_u + offset,
        attention_u_value,
        mask=lane_present & row_present,
    )
    # Keep the original two reduction trees; finish their scalar VJP here
    # rather than materializing reductions and recomputing branch weights.
    root = tl.sum(linear_u_value * linear_mean_value, axis=1) + tl.sum(
        attention_u_value * attention_mean_value, axis=1
    )
    delta = tl.sum(grad * (attention_mean_value - linear_mean_value), axis=1)
    row_flat = tl.reshape(row, (BR,))
    mask = tl.reshape(row_present, (BR,))
    # Match the former PyTorch scalar division rounding; retain the original
    # vector-weight divisions and fused multiply-add reduction schedule.
    scalar_linear = libdevice.div_rn(w_linear, safe_mass)
    scalar_attention = libdevice.div_rn(w_attention, safe_mass)
    scalar_linear = tl.where(has_linear & ~has_attention, 1.0, scalar_linear)
    scalar_attention = tl.where(has_attention & ~has_linear, 1.0, scalar_attention)
    pl = tl.reshape(scalar_linear, (BR,))
    pt = tl.reshape(scalar_attention, (BR,))
    c = tl.where(tl.reshape(has_linear, (BR,)), pl * (-root), 0.0)
    r = tl.where(tl.reshape(both, (BR,)), (pl * pt) * delta, 0.0)
    tl.store(linear_c + row_flat, c, mask)
    tl.store(linear_r + row_flat, -r, mask)
    tl.store(attention_r + row_flat, r, mask)


def blend_log_fwd(
    linear_mean: torch.Tensor,
    linear_log_mass: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log_mass: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the mass-weighted mean without materializing either mass.

    This first forward-only slice fails if autograd is requested.  The final
    operator fuses its normalized-coordinate VJP with the GLA backward so
    bounded FP32 cotangents are consumed without an extra op boundary.
    """

    if linear_mean.shape != attention_mean.shape or linear_mean.ndim != 4:
        raise ValueError("branch means must share shape [B,T,H,V]")
    if linear_log_mass.shape != linear_mean.shape[:-1]:
        raise ValueError("linear_log_mass must have shape [B,T,H]")
    if attention_log_mass.shape != linear_mean.shape[:-1]:
        raise ValueError("attention_log_mass must have shape [B,T,H]")
    tensors = (linear_mean, linear_log_mass, attention_mean, attention_log_mass)
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("all blend inputs must use one device")
    if not linear_mean.is_cuda:
        raise RuntimeError("normalized log-state blend is CUDA-only")
    if any(tensor.requires_grad for tensor in tensors) and torch.is_grad_enabled():
        raise NotImplementedError(
            "normalized blend backward must remain fused with the GLA producer"
        )
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("blend output storage must be FP16, BF16, or FP32")
    # The kernel still computes in FP32; only its final store is converted.
    valid = (
        torch.ones((), device=linear_mean.device, dtype=torch.int32)
        if debug_enabled()
        else None
    )
    linear_mean = linear_mean.contiguous()
    linear_log_mass = linear_log_mass.contiguous()
    attention_mean = attention_mean.contiguous()
    attention_log_mass = attention_log_mass.contiguous()
    output = torch.empty_like(linear_mean, dtype=output_dtype)
    D = linear_mean.shape[-1]
    BD = triton.next_power_of_2(D)
    rows = linear_mean.numel() // D
    # Four rows per block amortize launch scheduling without mixing their
    # value reductions or changing the bounded branch weights.
    _blend_log_fwd_kernel[(triton.cdiv(rows, 4),)](
        linear_mean,
        linear_log_mass,
        attention_mean,
        attention_log_mass,
        output,
        valid,
        D=D,
        BD=BD,
        ROWS=rows,
        BR=4,
        WIDE=linear_mean.dtype == torch.float64,
        num_warps=4,
    )
    if valid is not None:
        torch._assert_async(valid, "normalized blend log masses must be finite or -inf")
    return output


@torch.no_grad()
def blend_log_state_bwd(
    linear_mean: torch.Tensor,
    linear_log_mass: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log_mass: torch.Tensor,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``linear (U,C,R)`` and attention ``(U,R)`` cotangents."""

    if grad_output.shape != linear_mean.shape:
        raise ValueError("grad_output must match branch mean shape")
    if linear_mean.shape != attention_mean.shape or linear_mean.ndim != 4:
        raise ValueError("branch means must share shape [B,T,H,V]")
    if linear_log_mass.shape != linear_mean.shape[:-1]:
        raise ValueError("linear_log_mass must have shape [B,T,H]")
    if attention_log_mass.shape != linear_mean.shape[:-1]:
        raise ValueError("attention_log_mass must have shape [B,T,H]")
    tensors = (
        linear_mean.contiguous(),
        linear_log_mass.contiguous(),
        attention_mean.contiguous(),
        attention_log_mass.contiguous(),
        grad_output.contiguous(),
    )
    (
        linear_mean_work,
        linear_log_work,
        attention_mean_work,
        attention_log_work,
        grad_output_work,
    ) = tensors
    valid = (
        torch.ones((), device=linear_mean.device, dtype=torch.int32)
        if debug_enabled()
        else None
    )
    # Keep scalar gradient storage compatible with the existing interface.
    # Wider matrix means require wide vector/centering arithmetic even when
    # the final output cotangent has a narrower storage dtype.
    wide = (
        linear_mean.dtype == torch.float64
        and attention_mean.dtype == torch.float64
        and grad_output.dtype == torch.float64
    )
    gradient_dtype = torch.float64 if wide else torch.float32
    wide = wide or linear_mean.dtype == torch.float64
    vector_dtype = torch.float64 if wide else gradient_dtype
    linear_u = torch.empty(
        linear_mean.shape,
        device=linear_mean.device,
        dtype=vector_dtype,
    )
    attention_u = torch.empty(
        attention_mean.shape,
        device=linear_mean.device,
        dtype=vector_dtype,
    )
    D = linear_mean.shape[-1]
    rows = linear_mean.numel() // D
    linear_c = torch.empty_like(linear_log_mass, dtype=vector_dtype)
    linear_r = torch.empty_like(linear_log_mass, dtype=gradient_dtype)
    attention_r = torch.empty_like(attention_log_mass, dtype=gradient_dtype)
    _blend_log_state_bwd_kernel[(triton.cdiv(rows, 4),)](
        linear_mean_work,
        linear_log_work,
        attention_mean_work,
        attention_log_work,
        grad_output_work,
        linear_u,
        attention_u,
        linear_c,
        linear_r,
        attention_r,
        valid,
        D=D,
        BD=triton.next_power_of_2(D),
        ROWS=rows,
        BR=4,
        WIDE=wide,
        num_warps=4,
        enable_fp_fusion=True,
    )
    if valid is not None:
        torch._assert_async(valid, "normalized blend log masses must be finite or -inf")
    return linear_u, linear_c, linear_r, attention_u, attention_r
