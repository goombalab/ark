"""Shared copy/gather stage for prefill cache metadata.

No prompt/batch dispatch: CUDA inference and autograd share the forward
kernel. Inputs and outputs may be strided, but output storage must not overlap
other outputs or the inputs. The cache constructs disjoint owned buffers.
The GPU adjoint combines copy, last-row, and gather derivatives; only CPU
execution uses the tensor reference. Integer positions have no gradients.
"""

import torch, triton
import triton.language as tl
from fla.debug_utils import debug_enabled
from fla.utils import host_cdiv


@triton.jit(do_not_specialize=["T", "S", "ls0", "is0", "os0", "ks0"])
def _prefill_metadata_kernel(
    L,
    I,
    O,
    A,
    K,
    Q,
    P,
    T,
    S,
    H: tl.constexpr,
    HK: tl.constexpr,
    HQ: tl.constexpr,
    ls0,
    ls1: tl.constexpr,
    ls2: tl.constexpr,
    is0,
    is1: tl.constexpr,
    is2: tl.constexpr,
    os0,
    os1: tl.constexpr,
    os2: tl.constexpr,
    as0: tl.constexpr,
    as1: tl.constexpr,
    ks0,
    ks1: tl.constexpr,
    ks2: tl.constexpr,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    ps0: tl.constexpr,
    BLOCK: tl.constexpr,
    EMPTY: tl.constexpr,
):
    b = tl.program_id(1).to(tl.int64)
    x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    t = x // H
    h = x % H
    v = tl.load(L + b * ls0 + t * ls1 + h * ls2, x < T * H, other=0.0)
    tl.store(O + b * os0 + t * os1 + h * os2, v, x < T * H)
    if T > 0:
        ti = x // HK
        hi = x % HK
        if EMPTY:
            # The shared packing stage has established every index is absent.
            packed_log = tl.full((BLOCK,), 0.0, tl.float32)
        else:
            idx = tl.load(I + b * is0 + ti * is1 + hi * is2, x < S * HK, other=-1)
            safe = tl.maximum(idx, 0)
            tl.device_assert(
                (x >= S * HK) | (safe < T), "prefill log index out of bounds"
            )
            z = tl.load(
                L + b * ls0 + safe * ls1 + (hi * (H // HK)) * ls2,
                (x < S * HK) & (idx >= 0) & (safe < T),
                other=0.0,
            )
            packed_log = tl.where(idx >= 0, z, 0.0).to(tl.float32)
        tl.store(K + b * ks0 + ti * ks1 + hi * ks2, packed_log, x < S * HK)
    h = x
    last = tl.load(L + b * ls0 + (T - 1) * ls1 + h * ls2, (h < H) & (T > 0), other=0.0)
    tl.store(A + b * as0 + h * as1, last, h < H)
    tl.store(Q + b * qs0 + h * qs1, T - 1, (h < HQ) & ((qs1 != 0) | (h == 0)))
    if tl.program_id(0) == 0:
        tl.store(P + b * ps0, T)


def _launch_metadata(
    log_cum, key_idx, log_out, last_out, logk_out, qpos, pos, *, retained_empty=False
):
    b, t, h = log_cum.shape
    s = key_idx.shape[1]
    hk = key_idx.shape[2]
    if b == 0:
        return
    elements = max(t * h, s * hk, h, qpos.shape[1] if qpos.ndim == 2 else 1)
    _prefill_metadata_kernel[(host_cdiv(elements, 256), b)](
        log_cum,
        key_idx,
        log_out,
        last_out,
        logk_out,
        qpos,
        pos,
        t,
        s,
        h,
        hk,
        (qpos.shape[1] if qpos.ndim == 2 else 1),
        *log_cum.stride(),
        *key_idx.stride(),
        *log_out.stride(),
        *last_out.stride(),
        *logk_out.stride(),
        qpos.stride(0), qpos.stride(1) if qpos.ndim == 2 else 0,
        *pos.stride(),
        256,
        retained_empty,
        enable_fp_fusion=False,
        debug=debug_enabled(),
    )


def write_prefill_metadata(
    log_cum,
    key_idx,
    log_out,
    last_out,
    logk_out,
    qpos,
    pos,
    *,
    retained_empty=False,
    packed_indices=False,
):
    if not log_cum.is_cuda:
        return _write_metadata_autograd(
            log_cum, key_idx, log_out, last_out, logk_out, qpos, pos
        )
    differentiable = torch.is_grad_enabled() and any(
        x.requires_grad for x in (log_cum, log_out, last_out, logk_out)
    )
    t, s = log_cum.shape[1], key_idx.shape[1]
    if differentiable and t:
        out, last, packed, query_pos, position = torch.ops.ark.prefill_metadata_fwd(
            log_cum, key_idx, retained_empty, packed_indices
        )
        log_out[:, :t].copy_(out)
        last_out.copy_(last)
        if s:
            logk_out[:, :s].copy_(packed)
        if qpos.shape == query_pos.shape:
            qpos.copy_(query_pos)
        else:
            qpos.fill_(t - 1)
        pos.copy_(position)
        return
    if differentiable:
        # There are no source rows or source derivatives. Preserve the
        # destination zero_ operation's autograd semantics for an empty input.
        last_out.zero_()
        qpos.fill_(-1)
        pos.zero_()
        return
    _launch_metadata(
        log_cum,
        key_idx,
        log_out,
        last_out,
        logk_out,
        qpos,
        pos,
        retained_empty=retained_empty,
    )


@torch.library.custom_op("ark::prefill_metadata_fwd", mutates_args=())
def _metadata_fwd_op(
    log: torch.Tensor,
    index: torch.Tensor,
    retained_empty: bool = False,
    packed_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, h = log.shape
    s, hk = index.shape[1:]
    out = torch.empty_like(log)
    last = log.new_empty((b, h))
    packed = torch.empty((b, s, hk), device=log.device, dtype=torch.float32)
    if t == 0:
        packed.zero_()
    qpos = torch.empty((b, h), device=log.device, dtype=torch.int32)
    pos = torch.empty((b,), device=log.device, dtype=torch.int64)
    _launch_metadata(
        log, index, out, last, packed, qpos, pos, retained_empty=retained_empty
    )
    return out, last, packed, qpos, pos


@_metadata_fwd_op.register_fake
def _metadata_fwd_fake(log, index, retained_empty=False, packed_indices=False):
    b, _, h = log.shape
    return (
        torch.empty_like(log),
        log.new_empty((b, h)),
        torch.empty(index.shape, device=log.device, dtype=torch.float32),
        torch.empty((b, h), device=log.device, dtype=torch.int32),
        torch.empty((b,), device=log.device, dtype=torch.int64),
    )


@triton.jit(do_not_specialize=["T", "S", "go0", "gk0", "si0", "oi0"])
def _metadata_gradient_kernel(
    GO,
    GA,
    GK,
    SORTED,
    ORDER,
    DL,
    B: tl.constexpr,
    T,
    S,
    H: tl.constexpr,
    HK: tl.constexpr,
    go0,
    go1: tl.constexpr,
    go2: tl.constexpr,
    ga0: tl.constexpr,
    ga1: tl.constexpr,
    gk0,
    gk1: tl.constexpr,
    gk2: tl.constexpr,
    si0,
    si1: tl.constexpr,
    si2: tl.constexpr,
    oi0,
    oi1: tl.constexpr,
    oi2: tl.constexpr,
    HAS_OUT: tl.constexpr,
    HAS_LAST: tl.constexpr,
    HAS_PACKED: tl.constexpr,
    ORDERED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = x < B * T * H
    b, t, h = x // (T * H), x // H % T, x % H
    storage: tl.constexpr = DL.dtype.element_ty
    # Keep duplicate-index accumulation above the storage precision, then
    # round once. Repeated storage rounding failed the baseline-budget error budget.
    work: tl.constexpr = (
        tl.float64 if storage == tl.float64 or storage == tl.float32 else tl.float32
    )
    result = tl.full((BLOCK,), 0.0, work)
    if HAS_PACKED:
        # Group equal source indices, then give each dense output element one
        # owner. Stable ordering handles duplicate indices deterministically;
        # unique packed-cache indices use the same computation.
        for head_offset in range(HK if H < HK else 1):
            if H // HK > 0:
                hk = h // (H // HK)
                participates = valid & (h % (H // HK) == 0) & (hk < HK)
            else:
                hk = tl.full((BLOCK,), head_offset, tl.int64)
                participates = valid & (h == 0)
            lo = tl.full((BLOCK,), 0, tl.int64)
            hi = tl.where(participates, S, 0).to(tl.int64)
            while tl.sum((lo < hi).to(tl.int32), 0) > 0:
                mid = (lo + hi) // 2
                index = tl.load(
                    SORTED + b * si0 + mid * si1 + hk * si2,
                    participates & (lo < hi) & (mid < S),
                    other=-1,
                )
                if ORDERED:
                    index = tl.where(index < 0, T, index)
                active = lo < hi
                lo = tl.where(active & (index < t), mid + 1, lo)
                hi = tl.where(active & (index >= t), mid, hi)
            j = lo
            index = tl.load(
                SORTED + b * si0 + j * si1 + hk * si2, participates & (j < S), other=-1
            )
            active = participates & (j < S) & (index == t)
            while tl.sum(active.to(tl.int32), 0) > 0:
                if ORDERED:
                    original = j
                else:
                    original = tl.load(
                        ORDER + b * oi0 + j * oi1 + hk * oi2, active, other=0
                    )
                contribution = (
                    tl.load(GK + b * gk0 + original * gk1 + hk * gk2, active, other=0)
                    .to(storage)
                    .to(work)
                )
                result = result + contribution
                j += 1
                index = tl.load(
                    SORTED + b * si0 + j * si1 + hk * si2, active & (j < S), other=-1
                )
                active = active & (j < S) & (index == t)
    if HAS_LAST:
        last = (
            tl.load(GA + b * ga0 + h * ga1, valid & (t == T - 1), other=0)
            .to(storage)
            .to(work)
        )
        result = result + last
    if HAS_OUT:
        copied = (
            tl.load(GO + b * go0 + t * go1 + h * go2, valid, other=0)
            .to(storage)
            .to(work)
        )
        result = result + copied
    tl.store(DL + x, result, valid)


@torch.library.custom_op("ark::prefill_metadata_bwd", mutates_args=())
def _metadata_bwd_op(
    go: torch.Tensor | None,
    ga: torch.Tensor | None,
    gk: torch.Tensor | None,
    index: torch.Tensor,
    t: int,
    h: int,
    dtype: torch.dtype,
    retained_empty: bool,
    packed_indices: bool,
) -> torch.Tensor:
    b, s, hk = index.shape
    result = torch.empty((b, t, h), device=index.device, dtype=dtype)
    if not result.numel():
        return result
    has_packed = gk is not None and s > 0 and not retained_empty
    if has_packed and not packed_indices:
        sorted_index, order = torch.sort(index, dim=1, stable=True)
    else:
        sorted_index = order = index
    strides = lambda x, n: (0,) * n if x is None else x.stride()
    _metadata_gradient_kernel[(host_cdiv(result.numel(), 256),)](
        go,
        ga,
        gk,
        sorted_index,
        order,
        result,
        b,
        t,
        s,
        h,
        hk,
        *strides(go, 3),
        *strides(ga, 2),
        *strides(gk, 3),
        *sorted_index.stride(),
        *order.stride(),
        go is not None,
        ga is not None,
        has_packed,
        packed_indices,
        256,
        enable_fp_fusion=False,
        num_warps=4,
    )
    return result


@_metadata_bwd_op.register_fake
def _metadata_bwd_fake(go, ga, gk, index, t, h, dtype, retained_empty, packed_indices):
    return torch.empty((index.shape[0], t, h), device=index.device, dtype=dtype)


def _metadata_setup(ctx, inputs, output):
    log, index, retained_empty, packed_indices = inputs
    # Cache indices can change during subsequent decode. Own the saved map.
    ctx.save_for_backward(index.clone())
    ctx.t, ctx.h, ctx.dtype = log.shape[1], log.shape[2], log.dtype
    ctx.retained_empty = retained_empty
    ctx.packed_indices = packed_indices
    ctx.set_materialize_grads(False)


def _metadata_backward(ctx, go, ga, gk, gq, gp):
    if go is None and ga is None and gk is None:
        return None, None, None, None
    (index,) = ctx.saved_tensors
    return (
        torch.ops.ark.prefill_metadata_bwd(
            go,
            ga,
            gk,
            index,
            ctx.t,
            ctx.h,
            ctx.dtype,
            ctx.retained_empty,
            ctx.packed_indices,
        ),
        None,
        None,
        None,
    )


def _metadata_bwd_setup(ctx, inputs, output):
    go, ga, gk, index, _, _, _, retained_empty, packed_indices = inputs
    ctx.save_for_backward(index)
    ctx.present = (go is not None, ga is not None, gk is not None)
    ctx.retained_empty = retained_empty
    ctx.packed_indices = packed_indices


def _metadata_double_backward(ctx, grad):
    (index,) = ctx.saved_tensors
    outputs = torch.ops.ark.prefill_metadata_fwd(
        grad, index, ctx.retained_empty, ctx.packed_indices
    )
    return (
        *(out if present else None for out, present in zip(outputs[:3], ctx.present)),
        None,
        None,
        None,
        None,
        None,
        None,
    )


torch.library.register_autograd(
    "ark::prefill_metadata_fwd", _metadata_backward, setup_context=_metadata_setup
)
torch.library.register_autograd(
    "ark::prefill_metadata_bwd",
    _metadata_double_backward,
    setup_context=_metadata_bwd_setup,
)


def _write_metadata_autograd(log_cum, key_idx, log_out, last_out, logk_out, qpos, pos):
    t_pre = log_cum.shape[1]
    t_dense = key_idx.shape[1]
    if t_pre > 0:
        log_out[:, :t_pre].copy_(log_cum)
        last_out.copy_(log_cum[:, -1, :])
    else:
        last_out.zero_()
    if t_dense > 0 and t_pre > 0:
        h_kv = key_idx.shape[2]
        g = log_cum.shape[2] // h_kv
        hq = torch.arange(h_kv, device=key_idx.device) * g
        values = log_cum[:, :, hq]
        idx = key_idx.clamp_min(0)
        logk_out[:, :t_dense].copy_(
            values.gather(1, idx).masked_fill(key_idx < 0, 0.0).to(torch.float32)
        )
    qpos.fill_(t_pre - 1)
    pos.fill_(t_pre)
