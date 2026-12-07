"""Full-range log-feature auxiliary kernel and fused VJP.

Computes

    log(sum_d phi(q[..., d]) * phi(k[..., d])) + log(scale)

for ``phi = exp`` and ``phi = 1 + ELU`` without materializing a raw feature
dot, a potentially subnormal shifted dot, or the full
``[B, Q, T, H, G, D]`` pair tensor.  Autograd retains only the inputs and their
canonical FP32 log-features, whose storage is
``O(B * H * D * (Q * G + T * K_GROUPS))``.  Backward recomputes one length-D
log-weight vector at a time and stages one FP32 value per partial sum.
Query reductions use one partial per token for short sequences and one
partial per tile for longer sequences.  The backward is the exact
feature-axis softmax VJP multiplied by ``d log(phi(x)) / dx`` and therefore
never exposes the overflowing ``1 / dot`` intermediate that a decomposed
autograd chain would create.  It combines the signed cotangent, softmax
log-weight, and log-Jacobian before exponentiation, so a large finite
cotangent can recover a gradient whose weight or 1+ELU Jacobian would
underflow if materialized first.
"""

from __future__ import annotations

from functools import lru_cache

import math
from typing import Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from fla.utils import host_cdiv, host_next_power_of_2


_FEATURE_EXP = 0
_FEATURE_ONE_PLUS_ELU = 1
_FEATURE_CODES = {
    "exp": _FEATURE_EXP,
    "1+elu": _FEATURE_ONE_PLUS_ELU,
}


@triton.jit
def _log1p_nonnegative(value):
    """Accurate log1p for nonnegative FP32 values."""

    return libdevice.log1p(value)


@triton.jit
def _log_feature(value, FEATURE_CODE: tl.constexpr):
    # Triton 3.7+ rejects ordinary Python globals referenced from JIT code.
    if FEATURE_CODE == 0:
        mapped = value
    else:
        # 1 + ELU(x) is exp(x) for x < 0 and 1 + x otherwise.
        nonnegative = tl.maximum(value, 0.0)
        mapped = tl.where(
            value < 0.0,
            value,
            _log1p_nonnegative(nonnegative),
        )
    # Every model preactivation must be finite.  In particular, -inf would
    # otherwise look like a legitimate zero feature and silently hide an
    # upstream numerical failure.  Poison the affected contraction row for
    # all three IEEE nonfinite classes.
    finite = (value == value) & (tl.abs(value) != float("inf"))
    return tl.where(finite, mapped, float("nan"))


@triton.jit
def _log_feature_log_jacobian_from_log(
    log_feature,
    FEATURE_CODE: tl.constexpr,
):
    """Recover ``log(d log(phi(x)) / dx)`` from canonical log-features."""

    if FEATURE_CODE == 0:
        return tl.zeros(log_feature.shape, tl.float32)
    # For 1+ELU, log(phi(x)) == x < 0 on the exponential branch and is
    # log1p(x) >= 0 otherwise. Thus the exact log-Jacobian is 0 or -log(phi).
    return tl.where(log_feature < 0.0, 0.0, -log_feature)


@triton.jit(do_not_specialize=["N_QUERY", "N_KEYS"])
def _materialize_log_feature_pair_kernel(
    query_input, query_log, key_input, key_log, N_QUERY, N_KEYS,
    FEATURE_CODE: tl.constexpr, BLOCK: tl.constexpr,
):
    """Materialize canonical FP32 query and key log-features in one launch."""
    block = tl.program_id(0).to(tl.int64)
    query_blocks = tl.cdiv(N_QUERY, BLOCK)
    is_query = block < query_blocks
    block = tl.where(is_query, block, block - query_blocks)
    preactivation = tl.where(is_query, query_input, key_input)
    log_feature = tl.where(is_query, query_log, key_log)
    limit = tl.where(is_query, N_QUERY, N_KEYS)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    present = offsets < limit
    value = tl.load(preactivation + offsets, mask=present, other=0.0).to(tl.float32)
    tl.store(log_feature + offsets, _log_feature(value, FEATURE_CODE), mask=present)


@triton.jit
def _signed_exp_product(value, log_factor):
    """Return ``value * exp(log_factor)`` without premature underflow."""

    sign = tl.where(value > 0.0, 1.0, tl.where(value < 0.0, -1.0, 0.0))
    log_product = sign * tl.exp(tl.log(tl.abs(value)) + log_factor)
    # exp(log(finfo.max)) can round to infinity.  A normal nonpositive
    # multiplier is <= 1, so direct multiplication cannot overflow a finite
    # FP32 cotangent.  Use signed-log multiplication only in the subnormal
    # tail where forming the factor first would lose a recoverable gradient.
    direct = value * tl.exp(log_factor)
    result = tl.where(
        # Conservative margin above log(FP32 tiny) (~-87.34): libdevice's
        # approximate exp can already flush at that exact boundary.
        log_factor >= -80.0,
        direct,
        log_product,
    )
    result = tl.where(value == 0.0, 0.0, result)
    return tl.where(value != value, value, result)


@triton.jit
def _finite_or_flag(term, has_nan, has_pos_inf, has_neg_inf):
    """Split one term into a finite value and explicit IEEE exception flags."""

    is_nan = term != term
    is_pos_inf = term == float("inf")
    is_neg_inf = term == float("-inf")
    finite = tl.where(is_nan | is_pos_inf | is_neg_inf, 0.0, term)
    return (
        finite.to(tl.float32),
        has_nan | is_nan,
        has_pos_inf | is_pos_inf,
        has_neg_inf | is_neg_inf,
    )


@triton.jit
def _restore_nonfinite(result, has_nan, has_pos_inf, has_neg_inf):
    """Restore deterministic IEEE sum semantics after finite accumulation."""

    result = tl.where(has_neg_inf, float("-inf"), result)
    result = tl.where(has_pos_inf, float("inf"), result)
    return tl.where(
        has_nan | (has_pos_inf & has_neg_inf),
        float("nan"),
        result,
    )


@triton.jit(do_not_specialize=["T"])
def _exp_aux_log_fwd_kernel(
    q_log,
    k_log,
    out,
    sq_b,
    sq_q,
    sq_h,
    sq_g,
    sq_d,
    sk_b,
    sk_t,
    sk_h,
    sk_g,
    sk_d,
    so_t,
    so_h,
    so_g,
    T,
    H,
    G,
    Q: tl.constexpr,
    D: tl.constexpr,
    LOG_SCALE: tl.constexpr,
    K_GROUPS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Tile sampled queries together so every key tile is loaded once and
    # reused across BLOCK_Q rows.  The old scalar-query mapping reloaded the
    # same key tile Q times and launched B*Q*H*G*cdiv(T, BLOCK_T) CTAs.
    row = tl.program_id(0)
    query_block = row % tl.cdiv(Q, BLOCK_Q)
    row //= tl.cdiv(Q, BLOCK_Q)
    t = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    g = row % G
    row //= G
    h = row % H
    batch = row // H
    kg = 0 if K_GROUPS == 1 else g
    d = tl.arange(0, BLOCK_D)
    k_log_value = tl.load(
        k_log
        + batch * sk_b
        + t[:, None] * sk_t
        + h * sk_h
        + kg * sk_g
        + d[None, :] * sk_d,
        mask=(t[:, None] < T) & (d[None, :] < D),
        other=0.0,
    ).to(tl.float32)
    k_is_finite = tl.min(
        tl.where(
            d[None, :] < D,
            (k_log_value == k_log_value)
            & (tl.abs(k_log_value) != float("inf")),
            True,
        ),
        axis=1,
    ) != 0
    k_high_range = tl.max(
        tl.where(d[None, :] < D, tl.abs(k_log_value), 0.0),
        axis=1,
    ) > 1.7014117331926443e38
    # Process the small sampled-query tile serially while retaining the key
    # tile. This reuses keys without materializing a BLOCK_Q x BLOCK_T x D
    # tensor, which would sharply increase registers and reduce occupancy.
    for query_offset in tl.range(0, BLOCK_Q, loop_unroll_factor=1):
        query = query_block * BLOCK_Q + query_offset
        query_valid = query < Q
        q_log_value = tl.load(
            q_log
            + batch * sq_b
            + query * sq_q
            + h * sq_h
            + g * sq_g
            + d * sq_d,
            mask=query_valid & (d < D),
            other=0.0,
        ).to(tl.float32)
        q_is_finite = tl.min(
            tl.where(
                d < D,
                (q_log_value == q_log_value)
                & (tl.abs(q_log_value) != float("inf")),
                True,
            ),
            axis=0,
        ) != 0
        q_high_range = tl.max(
            tl.where(d < D, tl.abs(q_log_value), 0.0),
            axis=0,
        ) > 1.7014117331926443e38
        use_half = q_high_range | k_high_range
        pair_raw = q_log_value[None, :] + k_log_value
        pair_half = tl.fma(
            q_log_value[None, :],
            0.5,
            k_log_value * 0.5,
        )
        pair = tl.where(
            d[None, :] < D,
            tl.where(use_half[:, None], pair_half, pair_raw),
            float("-inf"),
        )
        pair_scale = tl.where(use_half, 2.0, 1.0)
        maximum = tl.max(pair, axis=1)
        delta = (pair - maximum[:, None]) * pair_scale[:, None]
        log_denominator = tl.log(tl.sum(tl.exp(delta), axis=1))
        log_dot = maximum * pair_scale + log_denominator
        tl.store(
            out
            + ((batch.to(tl.int64) * Q + query) * T + t) * so_t
            + h * so_h
            + g * so_g,
            tl.where(
                q_is_finite & k_is_finite,
                log_dot + LOG_SCALE,
                float("nan"),
            ),
            mask=query_valid & (t < T),
        )


@triton.jit
def _recompute_log_weight_vector(
    q_log_value,
    k_log_value,
    feature_mask,
):
    """Recompute one feature-axis log-softmax exactly as forward does.

    Backward deliberately recomputes this small vector instead of retaining the
    full ``[B,Q,T,H,G,D]`` tensor.  Keeping the arithmetic identical to the
    forward kernel preserves the exact VJP contract while making saved storage
    linear in the input/output sizes.
    """

    q_high_range = tl.max(
        tl.where(feature_mask, tl.abs(q_log_value), 0.0),
        axis=0,
    ) > 1.7014117331926443e38
    k_high_range = tl.max(
        tl.where(feature_mask, tl.abs(k_log_value), 0.0),
        axis=0,
    ) > 1.7014117331926443e38
    use_half = q_high_range | k_high_range
    pair_raw = q_log_value + k_log_value
    pair_half = tl.fma(q_log_value, 0.5, k_log_value * 0.5)
    pair = tl.where(
        feature_mask,
        tl.where(use_half, pair_half, pair_raw),
        float("-inf"),
    )
    pair_scale = tl.where(use_half, 2.0, 1.0)
    maximum = tl.max(pair, axis=0)
    delta = (pair - maximum) * pair_scale
    log_denominator = tl.log(tl.sum(tl.exp(delta), axis=0))
    return delta - log_denominator


@triton.jit(do_not_specialize=["sk_b", "sgo_b", "sgo_q", "sdk_b"])
def _exp_aux_log_bwd_k_kernel(
    q_log,
    k_log,
    grad_out,
    risk,
    inverse_scale,
    dk,
    sq_b,
    sq_q,
    sq_h,
    sq_g,
    sq_d,
    sk_b,
    sk_t,
    sk_h,
    sk_g,
    sk_d,
    sgo_b,
    sgo_q,
    sgo_t,
    sgo_h,
    sgo_g,
    sdk_b,
    sdk_t,
    sdk_h,
    sdk_g,
    sdk_d,
    H,
    D: tl.constexpr,
    Q: tl.constexpr,
    FEATURE_CODE: tl.constexpr,
    K_GROUPS: tl.constexpr,
    REDUCE_GROUPS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Grid X contains exactly T programs.  Keeping ``t`` scalar avoids a
    # synthetic singleton tile (and unsupported tensor row indexing) while
    # retaining one independently and deterministically reduced key row per
    # program.
    t = tl.program_id(0)
    row = tl.program_id(1)
    kg = row % K_GROUPS
    row //= K_GROUPS
    h = row % H
    batch = row // H
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    k_log_value = tl.load(
        k_log
        + batch * sk_b
        + t * sk_t
        + h * sk_h
        + kg * sk_g
        + d * sk_d,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    k_log_jacobian = _log_feature_log_jacobian_from_log(
        k_log_value, FEATURE_CODE,
    )
    headroom_row = ((batch.to(tl.int64) * tl.num_programs(0) + t) * H + h) * K_GROUPS + kg
    needs_headroom = tl.load(risk + headroom_row)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    has_nan = tl.zeros((BLOCK_D,), dtype=tl.int1)
    has_pos_inf = tl.zeros((BLOCK_D,), dtype=tl.int1)
    has_neg_inf = tl.zeros((BLOCK_D,), dtype=tl.int1)
    output_scale = tl.full((BLOCK_D,), 1.0, tl.float32)
    if needs_headroom:
        output_scale = tl.full((BLOCK_D,), 1.0, tl.float32) * inverse_scale
    large_threshold = 1.7014117331926443e38 / inverse_scale
    # Sum large terms with headroom before adding small terms that
    # could otherwise round away before the large terms cancel.
    for phase in tl.range(0, 1 + needs_headroom.to(tl.int32), loop_unroll_factor=1):
        if phase == 1:
            unscale = tl.abs(acc) <= large_threshold
            acc *= tl.where(unscale, inverse_scale, 1.0)
            output_scale = tl.where(unscale, 1.0, output_scale)
        for reduction_idx in tl.range(
            0,
            Q * REDUCE_GROUPS,
            loop_unroll_factor=1,
        ):
            query = reduction_idx // REDUCE_GROUPS
            reduce_group = reduction_idx % REDUCE_GROUPS
            g = reduce_group if K_GROUPS == 1 else kg
            upstream = tl.load(
                grad_out
                + batch * sgo_b
                + query * sgo_q
                + t * sgo_t
                + h * sgo_h
                + g * sgo_g,
            ).to(tl.float32)
            # Skip zero cotangents from the causal mask, while propagating NaN
            # and infinities through the explicit flags.
            if upstream != 0.0:
                q_log_value = tl.load(
                    q_log
                    + batch * sq_b
                    + query * sq_q
                    + h * sq_h
                    + g * sq_g
                    + d * sq_d,
                    mask=d < D,
                    other=0.0,
                ).to(tl.float32)
                log_weight = _recompute_log_weight_vector(q_log_value, k_log_value, d < D)
                contribution = _signed_exp_product(upstream, log_weight + k_log_jacobian)
                contribution = tl.where(mask, contribution, 0.0)
                finite, has_nan, has_pos_inf, has_neg_inf = _finite_or_flag(
                    contribution,
                    has_nan,
                    has_pos_inf,
                    has_neg_inf,
                )
                if needs_headroom:
                    large = tl.abs(finite) >= large_threshold
                    term = tl.where(large == (phase == 0), finite, 0.0)
                    acc += term / output_scale
                else:
                    acc += finite
    acc *= output_scale
    acc = _restore_nonfinite(
        acc,
        has_nan,
        has_pos_inf,
        has_neg_inf,
    )
    tl.store(
        dk
        + batch * sdk_b
        + t * sdk_t
        + h * sdk_h
        + kg * sdk_g
        + d * sdk_d,
        acc,
        mask=mask,
    )


@triton.jit(do_not_specialize=["T", "NT", "sk_b", "sgo_b", "sgo_q"])
def _exp_aux_log_bwd_q_partial_kernel(
    q_log,
    k_log,
    grad_out,
    risk,
    inverse_scale,
    partials,
    exception_flags,
    sq_b,
    sq_q,
    sq_h,
    sq_g,
    sq_d,
    sk_b,
    sk_t,
    sk_h,
    sk_g,
    sk_d,
    sgo_b,
    sgo_q,
    sgo_t,
    sgo_h,
    sgo_g,
    T,
    H,
    G,
    D: tl.constexpr,
    Q: tl.constexpr,
    FEATURE_CODE: tl.constexpr,
    K_GROUPS: tl.constexpr,
    NT,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    token_tile = tl.program_id(1)
    decoded = row
    g = decoded % G
    decoded //= G
    h = decoded % H
    decoded //= H
    query = decoded % Q
    batch = decoded // Q
    kg = 0 if K_GROUPS == 1 else g
    d = tl.arange(0, BLOCK_D)
    q_log_value = tl.load(
        q_log
        + batch * sq_b
        + query * sq_q
        + h * sq_h
        + g * sq_g
        + d * sq_d,
        mask=d < D,
        other=0.0,
    ).to(tl.float32)
    q_log_jacobian = _log_feature_log_jacobian_from_log(
        q_log_value, FEATURE_CODE,
    )
    needs_headroom = tl.load(risk + row)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    has_nan = tl.zeros((BLOCK_D,), dtype=tl.int1)
    has_pos_inf = tl.zeros((BLOCK_D,), dtype=tl.int1)
    has_neg_inf = tl.zeros((BLOCK_D,), dtype=tl.int1)
    output_scale = tl.full((BLOCK_D,), 1.0, tl.float32)
    if needs_headroom:
        output_scale = tl.full((BLOCK_D,), 1.0, tl.float32) * inverse_scale
    large_threshold = 1.7014117331926443e38 / inverse_scale
    # Rows that need headroom use one program across all tokens so large
    # terms can cancel across tiles before the small terms are added.
    token_start = tl.where(needs_headroom, 0, token_tile * BLOCK_T)
    token_end = tl.where(
        needs_headroom,
        tl.where(token_tile == 0, T, 0),
        tl.minimum(token_start + BLOCK_T, T),
    )
    # Sum large terms with headroom before adding small terms that
    # could otherwise round away before the large terms cancel.
    for phase in tl.range(0, 1 + needs_headroom.to(tl.int32), loop_unroll_factor=1):
        if phase == 1:
            unscale = tl.abs(acc) <= large_threshold
            acc *= tl.where(unscale, inverse_scale, 1.0)
            output_scale = tl.where(unscale, 1.0, output_scale)
        for t in tl.range(token_start, token_end, loop_unroll_factor=1):
            upstream = tl.load(
                grad_out
                + batch * sgo_b
                + query * sgo_q
                + t * sgo_t
                + h * sgo_h
                + g * sgo_g,
            ).to(tl.float32)
            # Skip zero cotangents from the causal mask, while propagating NaN
            # and infinities through the explicit flags.
            if upstream != 0.0:
                k_log_value = tl.load(
                    k_log
                    + batch * sk_b
                    + t * sk_t
                    + h * sk_h
                    + kg * sk_g
                    + d * sk_d,
                    mask=d < D,
                    other=0.0,
                ).to(tl.float32)
                log_weight = _recompute_log_weight_vector(q_log_value, k_log_value, d < D)
                contribution = _signed_exp_product(upstream, log_weight + q_log_jacobian)
                contribution = tl.where(d < D, contribution, 0.0)
                finite, has_nan, has_pos_inf, has_neg_inf = _finite_or_flag(
                    contribution,
                    has_nan,
                    has_pos_inf,
                    has_neg_inf,
                )
                if needs_headroom:
                    large = tl.abs(finite) >= large_threshold
                    term = tl.where(large == (phase == 0), finite, 0.0)
                    acc += term / output_scale
                else:
                    acc += finite
    acc *= output_scale
    element = (row * NT + token_tile) * D + d
    tl.store(partials + element, acc, mask=d < D)
    flags = (
        has_nan.to(tl.int32)
        | (has_pos_inf.to(tl.int32) << 1)
        | (has_neg_inf.to(tl.int32) << 2)
    )
    tl.store(exception_flags + element, flags, mask=d < D)


@triton.jit(do_not_specialize=["NT"])
def _exp_aux_log_bwd_q_finalize_kernel(
    partials,
    exception_flags,
    dq,
    sdq_b,
    sdq_q,
    sdq_h,
    sdq_g,
    sdq_d,
    H,
    G,
    D: tl.constexpr,
    Q: tl.constexpr,
    NT,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    decoded = row
    g = decoded % G
    decoded //= G
    h = decoded % H
    decoded //= H
    query = decoded % Q
    batch = decoded // Q
    d = tl.arange(0, BLOCK_D)
    present = d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    flags = tl.zeros((BLOCK_D,), dtype=tl.int32)
    # Sum independent tile partials in a tree so several same-sign
    # rounding errors do not accumulate in a single sequential chain.
    tile_lanes = tl.arange(0, 16)
    for start in tl.range(0, NT, 16, loop_unroll_factor=1):
        token_tile = start + tile_lanes
        mask = (token_tile[:, None] < NT) & present[None, :]
        element = (row.to(tl.int64) * NT + token_tile[:, None]) * D + d[None, :]
        acc += tl.sum(tl.load(partials + element, mask=mask, other=0.0), axis=0)
        tile_flags = tl.load(exception_flags + element, mask=mask, other=0)
        flags |= tl.max(tile_flags & 1, axis=0)
        flags |= tl.max(tile_flags & 2, axis=0)
        flags |= tl.max(tile_flags & 4, axis=0)
    acc = _restore_nonfinite(
        acc,
        (flags & 1) != 0,
        (flags & 2) != 0,
        (flags & 4) != 0,
    )
    tl.store(
        dq
        + batch * sdq_b
        + query * sdq_q
        + h * sdq_h
        + g * sdq_g
        + d * sdq_d,
        acc,
        mask=d < D,
    )


def _validate(
    q_preactivation: torch.Tensor,
    k_preactivation: torch.Tensor,
    linear_scale: float,
    feature_code: int,
    q_feature_log: torch.Tensor | None = None,
    k_feature_log: torch.Tensor | None = None,
) -> None:
    if not q_preactivation.is_cuda or not k_preactivation.is_cuda:
        raise RuntimeError("log-feature auxiliary Triton kernel is CUDA-only")
    if q_preactivation.ndim != 5 or k_preactivation.ndim != 5:
        raise ValueError(
            "log-feature auxiliary tensors must have shape [B,Q/T,H,G,D]"
        )
    if (
        q_preactivation.shape[0] != k_preactivation.shape[0]
        or q_preactivation.shape[2] != k_preactivation.shape[2]
        or q_preactivation.shape[4] != k_preactivation.shape[4]
        or k_preactivation.shape[3] not in (1, q_preactivation.shape[3])
    ):
        raise ValueError(
            "incompatible log-feature auxiliary shapes: "
            f"{tuple(q_preactivation.shape)} and "
            f"{tuple(k_preactivation.shape)}"
        )
    if q_preactivation.device != k_preactivation.device:
        raise ValueError("log-feature auxiliary q/k tensors must share a device")
    if q_preactivation.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        raise TypeError(
            f"unsupported log-feature auxiliary dtype {q_preactivation.dtype}"
        )
    if k_preactivation.dtype != q_preactivation.dtype:
        raise TypeError("log-feature auxiliary q/k tensors must share a dtype")
    if any(int(size) < 1 for size in q_preactivation.shape):
        raise ValueError(
            "log-feature auxiliary q dimensions must all be positive"
        )
    if int(k_preactivation.shape[1]) < 1:
        raise ValueError(
            "log-feature auxiliary token dimension must be positive"
        )
    key_reduction_terms = int(q_preactivation.shape[1]) * (
        int(q_preactivation.shape[3])
        if int(k_preactivation.shape[3]) == 1
        else 1
    )
    if int(k_preactivation.shape[1]) > 131072 or key_reduction_terms > 131072:
        raise ValueError(
            "log-feature auxiliary reductions support at most 131072 "
            "terms"
        )
    if q_preactivation.shape[-1] > 256:
        raise ValueError("log-feature auxiliary dimension must be in [1, 256]")
    if int(feature_code) not in _FEATURE_CODES.values():
        raise ValueError(f"unsupported log-feature code {feature_code}")
    if not math.isfinite(float(linear_scale)) or float(linear_scale) <= 0.0:
        raise ValueError("linear_scale must be finite and positive")
    if (q_feature_log is None) != (k_feature_log is None):
        raise ValueError("auxiliary q/k feature logs must be provided together")
    if q_feature_log is not None:
        if (
            q_feature_log.shape != q_preactivation.shape
            or k_feature_log.shape != k_preactivation.shape
        ):
            raise ValueError(
                "auxiliary feature logs must match their preactivation shapes"
            )
        if (
            q_feature_log.device != q_preactivation.device
            or k_feature_log.device != q_preactivation.device
        ):
            raise ValueError(
                "auxiliary feature logs must share the preactivation device"
            )
        if (
            q_feature_log.dtype != torch.float32
            or k_feature_log.dtype != torch.float32
        ):
            raise TypeError("auxiliary feature logs must use FP32 storage")


@lru_cache(maxsize=None)
def _is_h100(device: torch.device) -> bool:
    return "H100" in torch.cuda.get_device_name(device)


def _tile_shape(feature_dim: int) -> tuple[int, int, int]:
    block_d = host_next_power_of_2(feature_dim)
    if block_d <= 32:
        return 32, block_d, 4
    if block_d <= 64:
        return 16, block_d, 4
    return 8, block_d, 8


def _materialize_log_feature_pair(q, k, feature_code):
    """Prepare both canonical feature arrays with one independent-block launch."""
    q_source, k_source = q.detach().contiguous(), k.detach().contiguous()
    q_log = torch.empty_like(q_source, dtype=torch.float32, memory_format=torch.contiguous_format)
    k_log = torch.empty_like(k_source, dtype=torch.float32, memory_format=torch.contiguous_format)
    block = 1024
    grid = (host_cdiv(q_source.numel(), block) + host_cdiv(k_source.numel(), block),)
    _materialize_log_feature_pair_kernel[grid](
        q_source, q_log, k_source, k_log, q_source.numel(), k_source.numel(),
        FEATURE_CODE=int(feature_code), BLOCK=block, num_warps=4,
    )
    return q_log, k_log


def _run_fwd(
    q_preactivation: torch.Tensor,
    k_preactivation: torch.Tensor,
    q_feature_log: torch.Tensor,
    k_feature_log: torch.Tensor,
    linear_scale: float,
    feature_code: int,
) -> torch.Tensor:
    _validate(
        q_preactivation,
        k_preactivation,
        linear_scale,
        feature_code,
        q_feature_log,
        k_feature_log,
    )
    B, Q, H, G, D = q_preactivation.shape
    T = k_preactivation.shape[1]
    K_GROUPS = k_preactivation.shape[3]
    out = torch.empty(
        (B, Q, T, H, G),
        dtype=torch.float32,
        device=q_preactivation.device,
    )
    block_t, block_d, num_warps = _tile_shape(D)
    block_q = min(2, host_next_power_of_2(Q))
    if Q >= 4:
        block_t *= 2
    # Same pair reductions; fewer warps reduce instruction/CTA overhead on
    # the measured D128 H100 log-feature forward shape.
    if D == 128 and Q >= 4 and _is_h100(q_preactivation.device):
        num_warps = 4
    _exp_aux_log_fwd_kernel[
        (B * H * G * host_cdiv(Q, block_q), host_cdiv(T, block_t))
    ](
        q_feature_log,
        k_feature_log,
        out,
        *q_feature_log.stride(),
        *k_feature_log.stride(),
        *out.stride()[2:],
        T,
        H,
        G,
        Q=Q,
        D=D,
        LOG_SCALE=math.log(float(linear_scale)),
        K_GROUPS=K_GROUPS,
        BLOCK_Q=block_q,
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out


def _run_bwd(
    q_preactivation: torch.Tensor,
    k_preactivation: torch.Tensor,
    q_feature_log: torch.Tensor,
    k_feature_log: torch.Tensor,
    grad_out: torch.Tensor,
    feature_code: int,
    need_q: bool = True,
    need_k: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    # Scale adds a constant to the forward output and therefore does not enter
    # the q/k VJP.  It is validated by the forward wrapper.
    _validate(
        q_preactivation,
        k_preactivation,
        1.0,
        feature_code,
        q_feature_log,
        k_feature_log,
    )
    B, Q, H, G, D = q_preactivation.shape
    T = k_preactivation.shape[1]
    K_GROUPS = k_preactivation.shape[3]
    expected = (B, Q, T, H, G)
    if tuple(grad_out.shape) != expected:
        raise ValueError(
            f"log-feature auxiliary grad_out shape must be {expected}, got "
            f"{tuple(grad_out.shape)}"
        )
    if (
        grad_out.device != q_preactivation.device
        or grad_out.dtype != torch.float32
    ):
        raise TypeError(
            "log-feature auxiliary grad_out must be FP32 on the q/k device"
        )
    dq = torch.empty_like(
        q_preactivation,
        memory_format=torch.contiguous_format,
    ) if need_q else None
    dk = torch.empty_like(
        k_preactivation,
        memory_format=torch.contiguous_format,
    ) if need_k else None
    _, block_d, num_warps = _tile_shape(D)
    # Reduce short sequences directly over their token contributions;
    # longer sequences stage one partial per 256-token tile.
    q_block_t = 1 if T <= 32 else 256
    q_token_tiles = host_cdiv(T, q_block_t)
    q_rows = B * Q * H * G
    q_num_warps = 1 if block_d == 64 else num_warps
    k_num_warps = 1 if block_d == 64 else num_warps
    common = (q_feature_log, k_feature_log, grad_out)
    # Each feature VJP term is bounded by its incoming cotangent. Use a
    # power of two greater than the term count to reserve exponent headroom
    # only for rows whose finite inputs can overflow their FP32 sum.
    key_terms = Q * (G if K_GROUPS == 1 else 1)
    query_inverse_scale = float(1 << T.bit_length())
    key_inverse_scale = float(1 << key_terms.bit_length())
    magnitude = grad_out.abs()
    finite = magnitude != float("inf")
    if need_k:
        unsafe_key = finite & (magnitude >= torch.finfo(torch.float32).max / key_inverse_scale)
        key_dims = (1, 4) if K_GROUPS == 1 else (1,)
        key_risk = unsafe_key.any(dim=key_dims).contiguous()
        _exp_aux_log_bwd_k_kernel[
            (T, B * H * K_GROUPS)
        ](
            *common,
            key_risk,
            key_inverse_scale,
            dk,
            *q_feature_log.stride(),
            *k_feature_log.stride(),
            *grad_out.stride(),
            *dk.stride(),
            H,
            D=D,
            Q=Q,
            FEATURE_CODE=int(feature_code),
            K_GROUPS=K_GROUPS,
            REDUCE_GROUPS=G if K_GROUPS == 1 else 1,
            BLOCK_D=block_d,
            num_warps=k_num_warps,
        )
    if need_q:
        unsafe_query = finite & (magnitude >= torch.finfo(torch.float32).max / query_inverse_scale)
        query_risk = unsafe_query.any(dim=2).contiguous()
        q_partials = torch.empty(
            (q_rows, q_token_tiles, D),
            device=q_preactivation.device,
            dtype=torch.float32,
        )
        q_exception_flags = torch.empty(
            (q_rows, q_token_tiles, D),
            device=q_preactivation.device,
            dtype=torch.int32,
        )
        _exp_aux_log_bwd_q_partial_kernel[(q_rows, q_token_tiles)](
            *common,
            query_risk,
            query_inverse_scale,
            q_partials,
            q_exception_flags,
            *q_feature_log.stride(),
            *k_feature_log.stride(),
            *grad_out.stride(),
            T,
            H,
            G,
            D=D,
            Q=Q,
            FEATURE_CODE=int(feature_code),
            K_GROUPS=K_GROUPS,
            NT=q_token_tiles,
            BLOCK_T=q_block_t,
            BLOCK_D=block_d,
            num_warps=q_num_warps,
        )
        _exp_aux_log_bwd_q_finalize_kernel[(q_rows,)](
            q_partials,
            q_exception_flags,
            dq,
            *dq.stride(),
            H,
            G,
            D=D,
            Q=Q,
            NT=q_token_tiles,
            BLOCK_D=block_d,
            num_warps=q_num_warps,
        )
    return dq, dk


def _exp_aux_log_fwd_op(
    q_preactivation: torch.Tensor,
    k_preactivation: torch.Tensor,
    q_feature_log: torch.Tensor,
    k_feature_log: torch.Tensor,
    linear_scale: float,
    feature_code: int,
) -> torch.Tensor:
    return _run_fwd(
        q_preactivation,
        k_preactivation,
        q_feature_log,
        k_feature_log,
        linear_scale,
        feature_code,
    )


torch.library.define(
    "ark::exp_aux_log_fwd", torch.library.infer_schema(_exp_aux_log_fwd_op, mutates_args=()),
    tags=(torch.Tag.pt2_compliant_tag,),
)
torch.library.impl("ark::exp_aux_log_fwd", "default", _exp_aux_log_fwd_op)


@torch.library.register_fake("ark::exp_aux_log_fwd")
def _exp_aux_log_fwd_fake(
    q_preactivation,
    k_preactivation,
    q_feature_log,
    k_feature_log,
    linear_scale,
    feature_code,
):
    shape = (
        q_preactivation.shape[0],
        q_preactivation.shape[1],
        k_preactivation.shape[1],
        q_preactivation.shape[2],
        q_preactivation.shape[3],
    )
    return torch.empty(
        shape,
        dtype=torch.float32,
        device=q_preactivation.device,
    )


@torch.library.custom_op("ark::exp_aux_log_bwd", mutates_args=(),
    schema=(
        '(Tensor q_preactivation, Tensor k_preactivation, Tensor q_feature_log, Tensor k_feature_log, '
        'Tensor grad_out, int feature_code, bool need_q=True, bool need_k=True) -> (Tensor?, Tensor?)'
    ),
)
def _exp_aux_log_bwd_op(
    q_preactivation: torch.Tensor,
    k_preactivation: torch.Tensor,
    q_feature_log: torch.Tensor,
    k_feature_log: torch.Tensor,
    grad_out: torch.Tensor,
    feature_code: int,
    need_q: bool = True,
    need_k: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    return _run_bwd(
        q_preactivation,
        k_preactivation,
        q_feature_log,
        k_feature_log,
        grad_out,
        feature_code,
        need_q, need_k,
    )


@_exp_aux_log_bwd_op.register_fake
def _exp_aux_log_bwd_fake(
    q_preactivation,
    k_preactivation,
    q_feature_log,
    k_feature_log,
    grad_out,
    feature_code,
    need_q=True, need_k=True,
):
    return (
        torch.empty_like(
            q_preactivation,
            memory_format=torch.contiguous_format,
        ) if need_q else None,
        torch.empty_like(
            k_preactivation,
            memory_format=torch.contiguous_format,
        ) if need_k else None,
    )


def _setup_context(ctx, inputs, output):
    (
        q_preactivation,
        k_preactivation,
        q_feature_log,
        k_feature_log,
        _,
        feature_code,
    ) = inputs
    ctx.save_for_backward(
        q_preactivation,
        k_preactivation,
        q_feature_log,
        k_feature_log,
    )
    ctx.feature_code = int(feature_code)


def _backward(ctx, grad_out):
    (
        q_preactivation,
        k_preactivation,
        q_feature_log,
        k_feature_log,
    ) = ctx.saved_tensors
    return (
        *torch.ops.ark.exp_aux_log_bwd(
            q_preactivation,
            k_preactivation,
            q_feature_log,
            k_feature_log,
            grad_out,
            ctx.feature_code,
            ctx.needs_input_grad[0], ctx.needs_input_grad[1],
        ),
        None,
        None,
        None,
        None,
    )


torch.library.register_autograd(
    "ark::exp_aux_log_fwd",
    _backward,
    setup_context=_setup_context,
)


def log_positive_feature_dot_from_preactivations(
    q_preactivation: torch.Tensor,
    k_preactivation: torch.Tensor,
    linear_scale: float,
    feature_map: str,
) -> torch.Tensor:
    """Return the full-range log dot of positive query/key features."""

    try:
        feature_code = _FEATURE_CODES[feature_map]
    except KeyError as exc:
        raise ValueError(
            f"auxiliary log-feature kernel does not support {feature_map!r}"
        ) from exc
    if (
        k_preactivation.ndim == 5
        and q_preactivation.ndim == 5
        and k_preactivation.shape[3] == q_preactivation.shape[3]
        and k_preactivation.shape[3] > 1
        and k_preactivation.stride(3) == 0
        and not k_preactivation.is_leaf
    ):
        k_preactivation = k_preactivation.narrow(3, 0, 1)
    _validate(
        q_preactivation,
        k_preactivation,
        float(linear_scale),
        feature_code,
    )
    q_feature_log, k_feature_log = _materialize_log_feature_pair(
        q_preactivation, k_preactivation, feature_code,
    )
    return torch.ops.ark.exp_aux_log_fwd(
        q_preactivation,
        k_preactivation,
        q_feature_log,
        k_feature_log,
        float(linear_scale),
        feature_code,
    )


__all__ = ["log_positive_feature_dot_from_preactivations"]
