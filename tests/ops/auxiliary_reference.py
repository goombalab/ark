"""Eager auxiliary-alignment references used by tests and diagnostics.

Production uses the fused alignment operator. These references retain the
original arithmetic, endpoint gradients, and feature-map precision contract.
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F

from fla.models.ark.ark_aux_loss import _LOG_FEATURE_CODES


def log_zero_absent(x: torch.Tensor) -> torch.Tensor:
    """log(x) with exact absent-mass semantics: x <= 0 -> -inf with an EXACT
    ZERO gradient (the outer where multiplies the log branch by an exact 0;
    the inner where keeps the log argument positive so no NaN can reach
    autograd). Unlike a clamped log there is no floor: positive x keeps its full
    range.  Contract: see the module docstring (eps-free mix_vs_quadratic_KL
    path)."""
    pos = x > 0
    return torch.where(pos, torch.log(torch.where(pos, x, 1.0)), float("-inf"))



def mix_vs_quadratic_KL(
    p_softmax: torch.Tensor,
    p_linear: torch.Tensor,
    logits_att: torch.Tensor,
    logits_lin: torch.Tensor,
) -> torch.Tensor:
    """Epsilon-free KL(quad || mix) over the key axis (dim=2).

    Implements the module-docstring contract: per-key max-shift mixture with
    the router probabilities entering linearly (-> exact one-sided dp at the
    simplex boundary), exact -inf absent-mass handling for the linear branch
    (logits_lin may be -inf: absent v == 0 keys and masked positions on the
    eps-free path), and per-key/per-row has-mass exclusion. Active attention
    logits must be finite; causally masked positions may use -inf."""
    neg_inf = float("-inf")
    log_quad_probs = F.log_softmax(logits_att.detach(), dim=2)
    log_att_probs = F.log_softmax(logits_att, dim=2)

    # Per-row linear-branch presence.  Rows with no lin mass anywhere reduce
    # to the pure-softmax mixture; their logsumexp input is replaced by a
    # constant so no NaN reaches autograd (torch.logsumexp of an all--inf
    # row backpropagates NaN).
    has_lin = logits_lin.detach().amax(dim=2, keepdim=True) > neg_inf
    lse_lin = torch.logsumexp(torch.where(has_lin, logits_lin, 0.0), dim=2, keepdim=True)
    log_lin_probs = torch.where(has_lin, logits_lin - lse_lin, neg_inf)

    # Per-key max shift.  m is a pure numerical shift (the exact mixture is
    # independent of it), so it is detached; exp underflow to exact 0 is the
    # true limit at storage precision (no floor).
    m = torch.maximum(log_att_probs, log_lin_probs).detach()
    m = torch.where(m == neg_inf, 0.0, m)
    att_w = torch.exp(log_att_probs - m)  # A_k in [0, 1]; may underflow
    lin_w = torch.exp(log_lin_probs - m)  # L_k; exact 0 for absent mass
    # p enters LINEARLY -> autograd yields the exact one-sided derivative at
    # the boundary: d mix / d p_l = L / (p_s*A + p_l*L) = exp(ll - mix),
    # nonzero at p_l == 0 when the ratio is representable. The lin term is an exact
    # algebraic zero, so mix = log(p_s) + la exactly.
    mix_mass = p_softmax * att_w + p_linear * lin_w
    has_mass = mix_mass.detach() > 0
    mix_logp = torch.where(
        has_mass, m + torch.log(torch.where(has_mass, mix_mass, 1.0)), neg_inf
    )
    row_has_mass = has_mass.any(dim=2, keepdim=True)
    lse_mix = torch.logsumexp(torch.where(row_has_mass, mix_logp, 0.0), dim=2, keepdim=True)
    mix_logp = mix_logp - lse_mix

    # KL(quad || mix) with a detached target. Excluding zero-mixture keys
    # is a finite-precision convention, not the exact KL limit when the
    # target retains positive mass at such a key.
    kl = torch.where(
        has_mass,
        log_quad_probs.exp() * (log_quad_probs - mix_logp),
        0.0,
    )
    return kl.sum(dim=2).mean()



def mix_logits_vs_quadratic_KL(
    router_logits: torch.Tensor,
    logits_att: torch.Tensor,
    logits_lin: torch.Tensor,
) -> torch.Tensor:
    """KL(quad || mix) with the router evaluated directly in logit space.

    This is algebraically identical to ``mix_vs_quadratic_KL`` with
    ``p_softmax = sigmoid(router_logits)`` and
    ``p_linear = sigmoid(-router_logits)``.  Keeping the two probabilities as
    ``logsigmoid(±z)`` avoids both rounded probability endpoints and the
    unbounded ``A / (p*A + (1-p)*L)`` score-space VJP.  The resulting logit
    VJP is bounded in magnitude by one per mixture log-probability.
    """

    log_quad_probs = F.log_softmax(logits_att.detach(), dim=2)
    log_att_probs = F.log_softmax(logits_att, dim=2)

    has_lin = logits_lin.detach().amax(dim=2, keepdim=True) > float("-inf")
    lse_lin = torch.logsumexp(
        torch.where(has_lin, logits_lin, 0.0),
        dim=2,
        keepdim=True,
    )
    log_lin_probs = torch.where(
        has_lin,
        logits_lin - lse_lin,
        float("-inf"),
    )

    logits32 = router_logits.float()
    log_softmax_weight = F.logsigmoid(logits32).unsqueeze(1).unsqueeze(-1)
    log_linear_weight = F.logsigmoid(-logits32).unsqueeze(1).unsqueeze(-1)
    mix_logp = torch.logaddexp(
        log_softmax_weight + log_att_probs,
        log_linear_weight + log_lin_probs,
    )
    mix_logp = mix_logp - torch.logsumexp(mix_logp, dim=2, keepdim=True)
    kl = log_quad_probs.exp() * (log_quad_probs - mix_logp)
    return kl.sum(dim=2).mean()



def _log_feature_and_log_jacobian(
    preactivation: torch.Tensor,
    feature_code: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    value = preactivation.float()
    finite = torch.isfinite(value)
    invalid = torch.full_like(value, torch.nan)
    if feature_code == _LOG_FEATURE_CODES["exp"]:
        return (
            torch.where(finite, value, invalid),
            torch.where(finite, torch.zeros_like(value), invalid),
        )
    if feature_code == _LOG_FEATURE_CODES["1+elu"]:
        nonnegative = value >= 0.0
        positive = value.clamp_min(0.0)
        log_feature = torch.where(
            nonnegative,
            torch.log1p(positive),
            value,
        )
        log_jacobian = torch.where(
            nonnegative,
            -torch.log1p(positive),
            torch.zeros_like(value),
        )
        return (
            torch.where(finite, log_feature, invalid),
            torch.where(finite, log_jacobian, invalid),
        )
    raise ValueError(f"unsupported auxiliary log-feature code {feature_code}")



def _signed_exp_product(
    value: torch.Tensor,
    log_factor: torch.Tensor,
) -> torch.Tensor:
    """Return ``value * exp(log_factor)`` without premature underflow."""

    # Re-exponentiating log(finfo.max) can round to infinity.  When the
    # nonpositive factor is representable as a normal FP32 value, ordinary
    # multiplication is both safe (factor <= 1) and exact at that boundary.
    # Reserve the signed-log path for the subnormal tail it is needed to
    # rescue.
    direct = value * torch.exp(log_factor)
    log_product = torch.sign(value) * torch.exp(
        torch.log(value.abs()) + log_factor
    )
    result = torch.where(
        # Keep a conservative margin above log(FP32 tiny) (~-87.34); CUDA's
        # approximate exp may flush values at that exact boundary.
        log_factor >= -80.0,
        direct,
        log_product,
    )
    return torch.where(value == 0.0, torch.zeros_like(result), result)



def _fp32_sum(value: torch.Tensor, dim: int) -> torch.Tensor:
    return value.sum(dim=dim, dtype=torch.float32)


class _LogFeatureLinearEager(torch.autograd.Function):
    """Full-range feature dot with an FP32 preactivation VJP."""

    @staticmethod
    def forward(
        ctx,
        q_log: torch.Tensor,
        k_log: torch.Tensor,
        linear_scale: float,
        feature_code: int,
    ) -> torch.Tensor:
        q32, _ = _log_feature_and_log_jacobian(q_log, feature_code)
        k32, _ = _log_feature_and_log_jacobian(k_log, feature_code)
        k_high_range = (
            k32.abs().amax(dim=-1, keepdim=True)
            > torch.finfo(torch.float32).max / 2.0
        )
        rows = []
        for query_idx in range(q32.shape[1]):
            q_row = q32[:, query_idx : query_idx + 1]
            q_high_range = (
                q_row.abs().amax(dim=-1, keepdim=True)
                > torch.finfo(torch.float32).max / 2.0
            )
            use_half = q_high_range[:, :, None] | k_high_range[:, None]
            pair_raw = q_row[:, :, None] + k32[:, None]
            pair_half = 0.5 * q_row[:, :, None] + 0.5 * k32[:, None]
            pair = torch.where(use_half, pair_half, pair_raw)
            pair_scale = torch.where(use_half, 2.0, 1.0)
            maximum = pair.amax(dim=-1, keepdim=True)
            delta = (pair - maximum) * pair_scale
            rows.append(
                (maximum * pair_scale).squeeze(-1)
                + torch.logsumexp(delta, dim=-1)
            )
        log_dot = torch.cat(rows, dim=1)
        ctx.save_for_backward(q_log, k_log)
        ctx.feature_code = int(feature_code)
        return log_dot + math.log(float(linear_scale))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q_log, k_log = ctx.saved_tensors
        q32, q_log_jacobian = _log_feature_and_log_jacobian(
            q_log,
            ctx.feature_code,
        )
        k32, k_log_jacobian = _log_feature_and_log_jacobian(
            k_log,
            ctx.feature_code,
        )
        grad32 = grad_output.float()
        dq = torch.zeros_like(q32)
        dk_contributions = []
        k_high_range = (
            k32.abs().amax(dim=-1, keepdim=True)
            > torch.finfo(torch.float32).max / 2.0
        )

        # The exact derivative is the feature-axis softmax of q_log + k_log.
        # Form it one sampled query at a time: this avoids both the unstable
        # staged 1/dot -> matmul -> EXP-Jacobian cancellation and a full
        # [B,Q,T,H,G,D] materialization at the real 8192-token shape.
        for query_idx in range(q32.shape[1]):
            q_row = q32[:, query_idx : query_idx + 1]
            q_high_range = (
                q_row.abs().amax(dim=-1, keepdim=True)
                > torch.finfo(torch.float32).max / 2.0
            )
            use_half = q_high_range[:, :, None] | k_high_range[:, None]
            pair_raw = q_row[:, :, None] + k32[:, None]
            pair_half = 0.5 * q_row[:, :, None] + 0.5 * k32[:, None]
            pair = torch.where(use_half, pair_half, pair_raw)
            pair_scale = torch.where(use_half, 2.0, 1.0)
            # Recompute a max-shifted softmax instead of subtracting the saved
            # FP32 logsumexp.  At a large common offset the latter has already
            # rounded away log(D), yielding weights that sum to D instead of 1.
            maximum = pair.amax(dim=-1, keepdim=True)
            delta = (pair - maximum) * pair_scale
            numerator = torch.exp(delta)
            log_weight = delta - torch.log(
                numerator.sum(dim=-1, keepdim=True)
            )
            upstream = grad32[
                :, query_idx : query_idx + 1, :, :, :, None
            ]
            dq_contribution = _signed_exp_product(
                upstream,
                log_weight
                + q_log_jacobian[
                    :, query_idx : query_idx + 1, None
                ],
            )
            dq[:, query_idx : query_idx + 1] = _fp32_sum(
                dq_contribution,
                dim=2,
            )
            dk_contribution_all_groups = _signed_exp_product(
                upstream,
                log_weight + k_log_jacobian[:, None],
            ).squeeze(1)
            group_count = (
                q32.shape[3]
                if k32.shape[3] == 1 and q32.shape[3] != 1
                else 1
            )
            for group_idx in range(group_count):
                dk_contribution = (
                    dk_contribution_all_groups[
                        :, :, :, group_idx : group_idx + 1
                    ]
                    if group_count != 1
                    else dk_contribution_all_groups
                )
                dk_contributions.append(dk_contribution)

        dk = _fp32_sum(
            torch.stack(dk_contributions, dim=0),
            dim=0,
        )

        return dq.to(q_log.dtype), dk.to(k_log.dtype), None, None



def _compute_regular_linear_logits_eager(
    *,
    q_feature: torch.Tensor,
    k_feature: torch.Tensor,
    idx: torch.Tensor,
    num_kv_heads: int,
    linear_scale: float,
) -> torch.Tensor:
    B, T, Hq, D = q_feature.shape
    G = Hq // num_kv_heads
    if k_feature.shape[2] == Hq:
        k_feature = k_feature.reshape(B, T, num_kv_heads, G, D)
    elif k_feature.shape[2] == num_kv_heads:
        k_feature = k_feature.unsqueeze(3).expand(B, T, num_kv_heads, G, D)
    else:
        raise ValueError(
            f"k_feature heads={k_feature.shape[2]} incompatible "
            f"with Hq={Hq}, Hkv={num_kv_heads}"
        )
    bidx = torch.arange(B, device=q_feature.device)[:, None]
    q_feature = q_feature[bidx, idx].reshape(
        B, idx.shape[1], num_kv_heads, G, D
    )
    linear_kernel = torch.einsum(
        "bqhgd,bthgd->bqthg", q_feature, k_feature
    )
    return log_zero_absent(linear_kernel * float(linear_scale))



def _compute_logspace_linear_logits_eager(
    *,
    q_feature_preactivation: torch.Tensor,
    k_feature_preactivation: torch.Tensor,
    idx: torch.Tensor,
    num_kv_heads: int,
    linear_scale: float,
    feature_map: str,
) -> torch.Tensor:
    B, T, Hq, D = q_feature_preactivation.shape
    G = Hq // num_kv_heads
    if k_feature_preactivation.shape[2] == Hq:
        k_feature_preactivation = k_feature_preactivation.reshape(
            B, T, num_kv_heads, G, D
        )
    elif k_feature_preactivation.shape[2] == num_kv_heads:
        # The eager VJP owns the cancellation-safe group reduction.
        k_feature_preactivation = k_feature_preactivation.unsqueeze(3)
    else:
        raise ValueError(
            f"k_feature_preactivation heads={k_feature_preactivation.shape[2]} incompatible "
            f"with Hq={Hq}, Hkv={num_kv_heads}"
        )
    bidx = torch.arange(B, device=q_feature_preactivation.device)[:, None]
    q_feature_preactivation = q_feature_preactivation[bidx, idx].reshape(
        B, idx.shape[1], num_kv_heads, G, D
    )
    scale = float(linear_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("linear_scale must be finite and positive")
    try:
        feature_code = _LOG_FEATURE_CODES[feature_map]
    except KeyError as exc:
        raise ValueError(
            f"auxiliary log-feature path does not support {feature_map!r}"
        ) from exc
    if (
        k_feature_preactivation.shape[3] == q_feature_preactivation.shape[3]
        and k_feature_preactivation.shape[3] > 1
        and k_feature_preactivation.stride(3) == 0
        and not k_feature_preactivation.is_leaf
    ):
        k_feature_preactivation = k_feature_preactivation.narrow(3, 0, 1)
    return _LogFeatureLinearEager.apply(
        q_feature_preactivation,
        k_feature_preactivation,
        scale,
        feature_code,
    )



def compute_alignment_eager(
    self,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    q_feature: Optional[torch.Tensor],
    k_feature: Optional[torch.Tensor],
    logf_cumsum: torch.Tensor,
    router_scores: Optional[torch.Tensor] = None,
    router_logits: Optional[torch.Tensor] = None,
    linear_scale: float,
    idx: torch.Tensor,
    q_feature_preactivation: Optional[torch.Tensor] = None,
    k_feature_preactivation: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute the complete eager auxiliary alignment reference."""

    # In logits mode this tensor provides shape/stride metadata only;
    # the fused kernel does not read it as a probability.
    if router_scores is None:
        if router_logits is None:
            raise ValueError("router_logits or router_scores is required")
        router_scores = router_logits
    use_preactivations = self._use_feature_preactivations(
        q_feature,
        k_feature,
        q_feature_preactivation,
        k_feature_preactivation,
    )
    B, T, Hq, D = q.shape
    Hkv = k.shape[2]
    assert Hq % Hkv == 0, f"Hq={Hq} must be divisible by Hkv={Hkv}"
    G = Hq // Hkv
    Qn = idx.shape[1]
    bidx = torch.arange(B, device=q.device)[:, None]
    causal_mask = (
        torch.arange(T, device=q.device)[None, None, :, None, None]
        <= idx[:, :, None, None, None]
    )
    neg_inf = torch.finfo(q.dtype).min
    if logf_cumsum.shape != (B, T, Hkv) and logf_cumsum.shape != (B, T, Hq):
        raise ValueError("decay must have shape [B,T,Hkv] or [B,T,Hq]")
    decay_groups = logf_cumsum.shape[-1] // Hkv
    decay = (
        logf_cumsum[bidx, idx].reshape(B, Qn, Hkv, decay_groups).unsqueeze(2)
        - logf_cumsum.reshape(B, T, Hkv, decay_groups).unsqueeze(1)
    ).float()

    q_selected = q[bidx, idx].reshape(B, Qn, Hkv, G, D)
    logits_att = (
        torch.einsum("bqhgd,bthd->bqthg", q_selected, k)
        / math.sqrt(D)
    )
    logits_att = torch.where(
        causal_mask,
        logits_att + decay,
        neg_inf,
    )

    if use_preactivations:
        assert q_feature_preactivation is not None
        assert k_feature_preactivation is not None
        logits_lin = _compute_logspace_linear_logits_eager(
            q_feature_preactivation=q_feature_preactivation,
            k_feature_preactivation=k_feature_preactivation,
            idx=idx,
            num_kv_heads=Hkv,
            linear_scale=linear_scale,
            feature_map=self.feature_map or "exp",
        )
    else:
        assert q_feature is not None and k_feature is not None
        logits_lin = _compute_regular_linear_logits_eager(
            q_feature=q_feature,
            k_feature=k_feature,
            idx=idx,
            num_kv_heads=Hkv,
            linear_scale=linear_scale,
        )

    logits_lin = torch.where(
        causal_mask,
        logits_lin + decay,
        float("-inf"),
    )
    if router_logits is not None:
        if router_logits.shape != router_scores.shape:
            raise ValueError(
                "router_logits must match router_scores shape, got "
                f"{tuple(router_logits.shape)} vs {tuple(router_scores.shape)}"
            )
        return mix_logits_vs_quadratic_KL(
            router_logits,
            logits_att,
            logits_lin,
        )
    p_softmax = router_scores.unsqueeze(1).unsqueeze(-1)
    p_linear = (1.0 - router_scores).unsqueeze(1).unsqueeze(-1)
    return mix_vs_quadratic_KL(
        p_softmax,
        p_linear,
        logits_att,
        logits_lin,
    )

