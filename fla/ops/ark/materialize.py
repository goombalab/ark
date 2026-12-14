"""Optional dense attention materialization for Ark; separate from execution kernels."""
import math
from typing import Optional

import torch
from einops import rearrange


_SUPPORTED_BLEND_DTYPES = frozenset(
    (torch.float16, torch.bfloat16, torch.float32)
)


def _require_supported_blend_dtypes(**tensors: torch.Tensor) -> None:
    if all(
        tensor.dtype in _SUPPORTED_BLEND_DTYPES
        for tensor in tensors.values()
    ):
        return
    details = ", ".join(
        f"{name}={tensor.dtype}"
        for name, tensor in tensors.items()
        if tensor.dtype not in _SUPPORTED_BLEND_DTYPES
    )
    raise TypeError(
        "Ark blend supports float16, bfloat16, and float32 storage; "
        f"unsupported dtype(s): {details}"
    )


def _validate_blend_shapes(num_lin, o_fox, denom_lin, log_norm_fox) -> None:
    """Reject silent broadcasting/mis-strided blend inputs."""
    if num_lin.ndim != 4 or o_fox.ndim != 4:
        raise ValueError("blend inputs num_lin and o_fox must have shape [B,T,H,Dv]")
    if num_lin.shape != o_fox.shape:
        raise ValueError(f"num_lin and o_fox must have identical shapes, got {tuple(num_lin.shape)} and {tuple(o_fox.shape)}")
    B, T, H, _ = num_lin.shape
    if denom_lin.shape != (B, T, H, 1):
        raise ValueError(f"denom_lin must have shape {(B, T, H, 1)}, got {tuple(denom_lin.shape)}")
    if log_norm_fox.shape != (B, T, H):
        raise ValueError(f"log_norm_fox must have shape {(B, T, H)}, got {tuple(log_norm_fox.shape)}")
    devices = {num_lin.device, o_fox.device, denom_lin.device, log_norm_fox.device}
    if len(devices) != 1:
        raise ValueError("all blend inputs must be on the same device")


def _validate_blend_inputs(
    denom_lin: torch.Tensor,
    log_norm_fox: torch.Tensor,
) -> None:
    """Enforce the public mass domain without changing represented values."""
    # Validate in the caller's native dtype so the reference does not
    # change the represented masses before checking their contract.
    d = denom_lin.squeeze(-1)
    L = log_norm_fox
    valid_d = torch.isfinite(d) & (d >= 0)
    valid_log = torch.isfinite(L) | torch.isneginf(L)
    valid = valid_d & valid_log
    torch._assert_async(
        valid.all(),
        "Ark blend requires denom_lin >= 0 and finite and log_norm_fox finite or -inf",
    )


def _blend_terms_ref(denom_lin: torch.Tensor, log_norm_fox: torch.Tensor):
    D = denom_lin.double()
    L = log_norm_fox.unsqueeze(-1).double()
    has_lin = D > 0
    has_att = torch.isfinite(L)
    has_mass = has_lin | has_att
    safe_L = torch.where(has_att, L, 0.0)
    scale_lin = torch.where(has_lin, torch.exp(-safe_L.clamp(min=0)), 0.0)
    scale_att = torch.where(has_att, torch.exp(safe_L.clamp(max=0)), 0.0)
    den_scaled = D * scale_lin + scale_att
    safe_den_scaled = torch.where(den_scaled > 0, den_scaled, 1.0)
    lin_coeff = scale_lin / safe_den_scaled
    att_coeff = scale_att / safe_den_scaled
    att_coeff = torch.where(has_att & ~has_lin, 1.0, att_coeff)
    return lin_coeff, att_coeff, has_lin, has_att, has_mass


def _blend_value_f64_ref(num_lin, o_fox, log_norm_fox, lin_coeff, att_coeff, has_lin, has_att):
    """Compute the FP64 weighted value with log/expm1 for large mass differences."""
    n = num_lin.double()
    o = o_fox.double()
    L = log_norm_fox.unsqueeze(-1).double()
    active_n = has_lin & (n != 0)
    active_o = has_att & (o != 0)
    safe_abs_n = torch.where(active_n, n.abs(), 1.0)
    safe_abs_o = torch.where(active_o, o.abs(), 1.0)
    relative_delta = (safe_abs_o - safe_abs_n) / safe_abs_n
    use_log1p = (relative_delta > -0.5) & (relative_delta < 1.0)
    log_ratio = torch.where(
        use_log1p,
        torch.log1p(relative_delta),
        safe_abs_o.log() - safe_abs_n.log(),
    )
    q = log_ratio + L
    dominant = torch.where(q > 0, o * att_coeff, n * lin_coeff)
    factor = torch.where(
        (n < 0) == (o < 0),
        1.0 + torch.exp(-q.abs()),
        -torch.expm1(-q.abs()),
    )
    both = dominant * factor
    one_or_both = torch.where(
        active_n & active_o,
        both,
        torch.where(active_n, n * lin_coeff, o * att_coeff),
    )
    return torch.where(active_n | active_o, one_or_both, 0.0)


class _AttentionWeightBlend(torch.autograd.Function):
    """Blend reported attention weights with explicit endpoint gradients."""

    @staticmethod
    def forward(ctx, num_lin, o_fox, denom_lin, log_norm_fox):
        lin_coeff, att_coeff, has_lin, has_att, has_mass = _blend_terms_ref(
            denom_lin,
            log_norm_fox,
        )
        mixed = _blend_value_f64_ref(
            num_lin,
            o_fox,
            log_norm_fox,
            lin_coeff,
            att_coeff,
            has_lin,
            has_att,
        )
        # An active zero/zero row is invalid; padding must be substituted by
        # the caller with D=1, N=O=0 before entering the primitive.
        mixed = torch.where(has_mass, mixed, torch.full_like(mixed, float("nan")))
        ctx.save_for_backward(
            o_fox,
            num_lin,
            denom_lin,
            mixed,
            lin_coeff,
            att_coeff,
        )
        ctx.input_dtypes = (
            num_lin.dtype,
            o_fox.dtype,
            denom_lin.dtype,
            log_norm_fox.dtype,
        )
        return mixed.to(dtype=num_lin.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        (
            o_fox,
            num_lin,
            denom_lin,
            mixed,
            lin_coeff,
            att_coeff,
        ) = ctx.saved_tensors
        g = grad_out.double()
        dnum = g * lin_coeff
        dofox = g * att_coeff
        ddenom = -lin_coeff * (g * mixed).sum(dim=-1, keepdim=True)
        dlog_base = denom_lin.double() * o_fox.double() - num_lin.double()
        dlog = (lin_coeff * att_coeff * g * dlog_base).sum(dim=-1)
        invalid_row = torch.isnan(mixed).any(dim=-1, keepdim=True)
        invalid = invalid_row
        dnum = torch.where(invalid, torch.full_like(dnum, float("nan")), dnum)
        dofox = torch.where(invalid, torch.full_like(dofox, float("nan")), dofox)
        ddenom = torch.where(invalid, torch.full_like(ddenom, float("nan")), ddenom)
        dlog = torch.where(invalid_row.squeeze(-1), torch.full_like(dlog, float("nan")), dlog)
        dtypes = ctx.input_dtypes
        return (
            dnum.to(dtypes[0]),
            dofox.to(dtypes[1]),
            ddenom.to(dtypes[2]),
            dlog.to(dtypes[3]),
        )


class RoPELinearBranchObstructionError(ValueError):
    """Raised when SO(2) RoPE or negative linear-branch inner products enter hybrid blending.

    The scalar exponential-branch log-mass shift (+scale * q^T b_k) preserves hybrid
    softmax/linear mass ratios strictly on the exponential branch. Applying SO(2) RoPE
    to linear-branch features can produce negative inner products, violating positive
    linear-branch mass and hybrid blending convexity.
    """


def _guard_linear_branch_rope(
    *,
    linear_branch_uses_rope: bool = False,
    linear_dot_products: Optional[torch.Tensor] = None,
) -> None:
    if not isinstance(linear_branch_uses_rope, bool):
        raise TypeError("linear_branch_uses_rope must be bool")
    if linear_branch_uses_rope:
        raise RoPELinearBranchObstructionError(
            "SO(2) RoPE cannot be folded into a scalar k_bias log-mass shift on Ark's "
            "positive-kernel linear branch (signed inner products break positive mass)."
        )
    if linear_dot_products is not None:
        if not bool(torch.isfinite(linear_dot_products).all().item()):
            raise RoPELinearBranchObstructionError("linear_dot_products must be finite")
        if float(linear_dot_products.detach().to(torch.float64).min().item()) < 0.0:
            raise RoPELinearBranchObstructionError(
                "Negative linear-branch inner product violates positive-kernel mass contract."
            )


def compute_kbias_log_mass_gauge_shift(
    query: torch.Tensor,
    k_bias: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Compute the exponential-branch log-mass shift scale * (q . b_k) for centered keys.

    Supports query [B, T, Hq, Dk] and k_bias [Dk], [Hkv, Dk], or [B, 1, Hkv, Dk]
    (broadcasting over batch/time/GQA groups). Computed in FP64 working precision
    and returned as FP32 [B, T, Hq] so centered keys k_tilde = k - b_k preserve
    exact hybrid exponential/linear branch mass ratios.
    """
    if not math.isfinite(float(scale)):
        raise ValueError(f"scale must be finite, got {scale!r}")
    if query.ndim != 4:
        raise ValueError(f"query must have shape [B,T,Hq,Dk], got {tuple(query.shape)}")
    B, T, Hq, Dk = query.shape
    if k_bias.ndim == 1:
        if k_bias.shape != (Dk,):
            raise ValueError(f"1D k_bias must have shape ({Dk},), got {tuple(k_bias.shape)}")
        kb = k_bias.view(1, 1, 1, Dk)
    elif k_bias.ndim == 2:
        Hkv, dk_b = k_bias.shape
        if dk_b != Dk or Hq % Hkv != 0:
            raise ValueError(f"2D k_bias shape {tuple(k_bias.shape)} incompatible with Hq={Hq}, Dk={Dk}")
        kb = k_bias.repeat_interleave(Hq // Hkv, dim=0).view(1, 1, Hq, Dk)
    elif k_bias.ndim == 4:
        if k_bias.shape[0] not in (1, B) or k_bias.shape[1] not in (1, T) or k_bias.shape[3] != Dk:
            raise ValueError(f"4D k_bias shape {tuple(k_bias.shape)} incompatible with query {tuple(query.shape)}")
        Hkv = k_bias.shape[2]
        if Hq % Hkv != 0:
            raise ValueError(f"Hq={Hq} must be divisible by k_bias heads {Hkv}")
        kb = k_bias.repeat_interleave(Hq // Hkv, dim=2)
    else:
        raise ValueError(f"k_bias must be 1D, 2D, or 4D, got ndim={k_bias.ndim}")
    dot = (query.double() * kb.double()).sum(dim=-1)
    return (dot * float(scale)).to(dtype=torch.float32)


def _blend_attention_weights(
    num_lin,
    o_fox,
    denom_lin,
    log_norm_fox,
    *,
    kbias_log_mass_shift: Optional[torch.Tensor] = None,
    linear_branch_uses_rope: bool = False,
    linear_dot_products: Optional[torch.Tensor] = None,
):
    _guard_linear_branch_rope(
        linear_branch_uses_rope=linear_branch_uses_rope,
        linear_dot_products=linear_dot_products,
    )
    _validate_blend_shapes(num_lin, o_fox, denom_lin, log_norm_fox)
    effective_log_norm_fox = log_norm_fox
    if kbias_log_mass_shift is not None:
        if kbias_log_mass_shift.shape != log_norm_fox.shape:
            raise ValueError(
                f"kbias_log_mass_shift must have shape {tuple(log_norm_fox.shape)}, "
                f"got {tuple(kbias_log_mass_shift.shape)}"
            )
        if kbias_log_mass_shift.device != log_norm_fox.device:
            raise ValueError("kbias_log_mass_shift must be on the same device as log_norm_fox")
        if not bool(torch.isfinite(kbias_log_mass_shift).all().item()):
            raise ValueError("kbias_log_mass_shift must be finite")
        # Preserve -inf for empty exponential rows while shifting active rows by +s * (q . b_k).
        has_att = torch.isfinite(log_norm_fox)
        shifted = (log_norm_fox.double() + kbias_log_mass_shift.double()).to(dtype=log_norm_fox.dtype)
        effective_log_norm_fox = torch.where(has_att, shifted, log_norm_fox)
    _require_supported_blend_dtypes(
        num_lin=num_lin,
        o_fox=o_fox,
        denom_lin=denom_lin,
        log_norm_fox=effective_log_norm_fox,
    )
    _validate_blend_inputs(denom_lin, effective_log_norm_fox)
    return _AttentionWeightBlend.apply(
        num_lin,
        o_fox,
        denom_lin,
        effective_log_norm_fox,
    )


def check_attention_matrix_size(
    batch: int,
    heads: int,
    queries: int,
    keys: int,
    max_elements: Optional[int] = None,
) -> None:
    n_elements = batch * heads * queries * keys
    if max_elements is not None and n_elements > max_elements:
        gib = n_elements * 4 / 2**30
        raise ValueError(
            "Requested Ark attention matrix is too large: "
            f"{n_elements:,} fp32 elements ({gib:.2f} GiB), limit={max_elements:,}. "
            "Pass a larger attention_max_elements value only if the allocation is intentional."
        )


def _grouped_query_key_matmul(
    q: torch.Tensor,
    k: torch.Tensor,
) -> torch.Tensor:
    """Return query-headed scores without materializing repeated GQA keys."""
    h_q = q.shape[2]
    h_k = k.shape[2]
    if h_q % h_k != 0:
        raise ValueError(f"query heads ({h_q}) must be divisible by key heads ({h_k})")
    groups = h_q // h_k
    q_grouped = rearrange(q.float(), "b q (h g) d -> b h g q d", h=h_k, g=groups)
    k_grouped = rearrange(k.float(), "b k h d -> b h 1 d k")
    scores = torch.matmul(q_grouped, k_grouped)
    return rearrange(scores, "b h g q k -> b (h g) q k")


def materialize_mixture_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    q_feature: torch.Tensor,
    k_feature: torch.Tensor,
    logf_cumsum: torch.Tensor,
    is_softmax: torch.Tensor,
    log_norm_soft: torch.Tensor,
    *,
    scale: float,
    use_nope: bool,
) -> torch.Tensor:
    """Return the effective fp32 [B, Hq, T, T] mixture weights before V."""
    _, length, h_q, _ = q.shape
    causal = torch.ones(length, length, dtype=torch.bool, device=q.device).tril()
    causal = causal.view(1, 1, length, length)

    h_kv = k.shape[2]
    if logf_cumsum.shape[-1] not in (h_kv, h_q):
        raise ValueError("decay heads must match KV or query heads")
    causal = causal.unsqueeze(2)
    route_soft = rearrange(is_softmax.to(torch.bool), "b k h -> b h 1 1 k")
    decay = rearrange(logf_cumsum.float(), "b t (h g) -> b h g t", h=h_kv)
    decay = decay[..., :, None] - decay[..., None, :]
    causal_decay = decay.masked_fill(~causal, 0.0)

    linear_mask = causal & ~route_soft
    linear = _grouped_query_key_matmul(q_feature, k_feature) * float(scale)
    linear = rearrange(linear, "b (h g) q k -> b h g q k", h=h_kv)
    linear = linear.masked_fill(~linear_mask, 0) * causal_decay.exp()
    linear = rearrange(linear, "b h g q k -> b q (h g) k")
    denom_lin = linear.sum(dim=-1, keepdim=True)

    soft_mask = causal & route_soft
    soft_logits = _grouped_query_key_matmul(q, k) * float(scale)
    soft_logits = rearrange(soft_logits, "b (h g) q k -> b h g q k", h=h_kv)
    if not use_nope:
        soft_logits = soft_logits + decay
    soft = (
        soft_logits.masked_fill(
            ~soft_mask,
            torch.finfo(soft_logits.dtype).min,
        )
        .softmax(dim=-1)
        .masked_fill(~soft_mask, 0)
    )
    soft = rearrange(soft, "b h g q k -> b q (h g) k")

    # ReLU may leave a query with no overlap in either routed branch.  Keep
    # the strict low-level blend contract, but zero-extend this valid
    # model-level case with an inert unit-mass row.  This path is tensor-only
    # so output-attention materialization does not add a host synchronization.
    zero_mass = (denom_lin.squeeze(-1) == 0) & torch.isneginf(log_norm_soft)
    zero_mass_vector = zero_mass[..., None]
    linear = torch.where(zero_mass_vector, torch.zeros_like(linear), linear)
    soft = torch.where(zero_mass_vector, torch.zeros_like(soft), soft)
    denom_lin = torch.where(
        zero_mass_vector, torch.ones_like(denom_lin), denom_lin
    )

    mixed = _blend_attention_weights(
        num_lin=linear,
        o_fox=soft,
        denom_lin=denom_lin,
        log_norm_fox=log_norm_soft,
    )
    return rearrange(mixed, "b q h k -> b h q k")
