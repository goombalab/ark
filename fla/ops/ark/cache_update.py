"""Tensor-only Ark cache updates, bounds checks, and state publication."""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from fla.debug_utils import debug_enabled as validation_enabled
from fla.ops.ark.routing import logit_threshold
from fla.ops.utils.op import logsigmoid_triton
from fla.ops.ark.log_state_recurrence.retained_bounds import MAX_KEY_NORM, MAX_LOG_DECAY, MAX_VALUE, NORM_FLOOR
from fla.utils import host_cdiv, host_next_power_of_2


class CacheStepBuffers(NamedTuple):
    """Live cache tensors and the old position and decay used during append."""

    log_cum: torch.Tensor
    last_log_cum: torch.Tensor
    last_log_cum_snapshot: torch.Tensor
    q_pos_start: torch.Tensor
    k_buf: torch.Tensor
    v_buf: torch.Tensor
    key_idx: torch.Tensor
    logk_buf: torch.Tensor
    n_valid: torch.Tensor
    pos: torch.Tensor
    pos_snapshot: torch.Tensor


@triton.jit(do_not_specialize=["TOKENS", "CAPACITY"])
def _cache_capacity_kernel(
    POS, OK, N: tl.constexpr, STRIDE: tl.constexpr, TOKENS, CAPACITY, BLOCK: tl.constexpr
):
    valid = tl.full((), True, tl.int1)
    for start in range(tl.cdiv(N, BLOCK)):
        i = start * BLOCK + tl.arange(0, BLOCK)
        pos = tl.load(POS + i * STRIDE, i < N, 0)
        valid &= tl.min(((i >= N) | (pos + TOKENS <= CAPACITY)).to(tl.int32), 0) != 0
    tl.store(OK, valid)


def assert_cache_capacity(positions: torch.Tensor, tokens: int, capacity: int) -> None:
    """Keep the replay-time capacity predicate on device without intermediate tensors."""
    valid = torch.empty((), device=positions.device, dtype=torch.bool)
    _cache_capacity_kernel[(1,)](
        positions,
        valid,
        positions.numel(),
        positions.stride(0),
        tokens,
        capacity,
        host_next_power_of_2(min(256, max(1, positions.numel()))),
        num_warps=4,
    )
    torch._assert_async(valid, "StaticArkCache overflow")


def assert_grouped_last_dim(x: torch.Tensor, h_kv: int, *, name: str, atol: float = 1e-6) -> None:
    """
    Ensure x[..., H_q] is constant within each KV group (H_q / h_kv).
    Required for the logk cache layout [B, Tk, H_kv].
    """
    if not validation_enabled():
        return
    if x is None:
        return
    if x.ndim < 1:
        return
    h_q = x.shape[-1]
    assert h_q % h_kv == 0, f"{name}: expected last dim divisible by H_kv={h_kv}, got {h_q}"
    g_kv = h_q // h_kv
    if g_kv == 1:
        return
    xg = x.reshape(*x.shape[:-1], h_kv, g_kv)
    torch._assert_async(
        torch.isclose(xg, xg[..., :1], atol=atol, rtol=0.0).all(),
        f"{name}: values must match within each KV group " f"(H_q={h_q}, H_kv={h_kv}, group={g_kv})",
    )


@triton.jit
def _log_state_flags_kernel(mean, log_mass, flags, N: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    present = offsets < N
    mu = tl.load(mean + offsets, present, other=0.0)
    ell = tl.load(log_mass + offsets // V, present, other=0.0)
    valid = (
        (mu == mu)
        & (tl.abs(mu) != float("inf"))
        & (ell == ell)
        & (ell != float("inf"))
        & ((ell != -float("inf")) | (mu == 0.0))
    )
    tl.store(flags + tl.program_id(0), tl.min(tl.where(present, valid, True).to(tl.int32), axis=0))


def log_state_is_canonical(mean: torch.Tensor, log_mass: torch.Tensor) -> bool:
    """Preserve synchronous cache validation with one fused content pass."""
    if (
        mean.is_cuda
        and log_mass.device == mean.device
        and mean.dtype in (torch.float32, torch.float64)
        and log_mass.dtype in (torch.float32, torch.float64)
        and mean.is_contiguous()
        and log_mass.is_contiguous()
        and mean.numel() > 0
    ):
        blocks = host_cdiv(mean.numel(), 1024)
        flags = torch.empty((blocks,), device=mean.device, dtype=torch.int32)
        _log_state_flags_kernel[(blocks,)](mean, log_mass, flags, mean.numel(), mean.shape[-1], 1024)
        return bool(flags.all())
    return bool(
        torch.stack(
            (
                torch.isfinite(mean).all(),
                (torch.isfinite(log_mass) | torch.isneginf(log_mass)).all(),
                torch.where(torch.isneginf(log_mass)[..., None], mean == 0.0, torch.ones_like(mean, dtype=torch.bool)).all(),
            )
        ).all()
    )


@triton.jit
def _copy_recurrent_log_snapshot(
    snapshot_src, snapshot_dst, bhk, is_hk, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    feature = tl.arange(0, BLOCK_D)
    offsets = bhk[:, None] * D + feature[None, :]
    valid = is_hk[:, None] & (feature[None, :] < D)
    previous = tl.load(snapshot_src + offsets, valid, 0.)
    tl.store(snapshot_dst + offsets, previous, valid)


@triton.jit(do_not_specialize=["max_len", "logk_s0"])
def _static_cache_step_kernel(
    log_cum_ptr,
    last_log_cum_ptr,
    last_log_cum_in_ptr,
    q_pos_start_ptr,
    k_buf_ptr,
    v_buf_ptr,
    key_idx_ptr,
    logk_buf_ptr,
    n_valid_ptr,
    pos_ptr,
    pos_snapshot_ptr,
    f_new_ptr,
    k_new_ptr,
    v_new_ptr,
    is_softmax_ptr,
    f_s0,
    f_s1,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    sm_s0,
    sm_s1,
    max_len,
    H_q: tl.constexpr,
    H_kv: tl.constexpr,
    D,
    Dv,
    logk_s0,
    logk_s1,
    logk_s2,
    BLOCK_D: tl.constexpr,
    BLOCK_Dv: tl.constexpr,
    KV_DECAY: tl.constexpr,
    DEBUG: tl.constexpr = False,
    HEAD_TILE: tl.constexpr = 1,
    FUSE_POST: tl.constexpr = False,
    CHECK_CAPACITY: tl.constexpr = False,
    raw_f=None,
    raw_r=None,
    linear=None,
    RF0: tl.constexpr = 0,
    RF1: tl.constexpr = 0,
    RR0: tl.constexpr = 0,
    RR1: tl.constexpr = 0,
    HS: tl.constexpr = 1,
    STATE_TILE: tl.constexpr = 1,
    DIV: tl.constexpr = 1.0,
    THRESH: tl.constexpr = 0.0,
    retained_bound=None, snapshot_src=None, snapshot_dst=None,
    RELEASE_SCAN: tl.constexpr = False,
    WAIT_FOR_NORM: tl.constexpr = False,
    EARLY_SNAPSHOT: tl.constexpr = False,
    PAIRED_KV: tl.constexpr = False,
    prefetch_mean=None,
):
    if RELEASE_SCAN and not WAIT_FOR_NORM:
        tl.extra.cuda.gdc_launch_dependents()
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * HEAD_TILE + tl.arange(0, HEAD_TILE).to(tl.int64)
    live_head = h < H_kv
    if prefetch_mean is not None:
        # Bring the first contiguous state rows for each head into L2
        # while append and normalization are still running.
        for head in tl.static_range(H_kv):
            for block in tl.static_range(2):
                state_offset = (b * H_kv + head) * 128 * 128 + block * 32 * 128
                tl.inline_asm_elementwise(
                    """{
                        .reg .u32 thread;
                        .reg .pred issue;
                        mov.u32 thread, %tid.x;
                        setp.eq.u32 issue, thread, 0;
                        @issue cp.async.bulk.prefetch.L2.global [$1], $2;
                        mov.u32 $0, 0;
                    }""",
                    constraints="=r,l,r",
                    args=[(prefetch_mean + state_offset).to(tl.uint64), tl.full((), 16384, tl.int32)],
                    dtype=tl.int32, is_pure=False, pack=1,
                )

    # Per-request timeline position: pos_ptr is [B], so each request writes its log_cum / key_idx
    # at its OWN position. Required for dynamic-batching decode, where requests in one step are at
    # different sequence positions. A static / lockstep batch simply has all pos[b] equal, so this
    # is backward-compatible with the previous scalar behaviour.
    pos = tl.load(pos_ptr + b) if FUSE_POST else tl.load(pos_snapshot_ptr + b)
    # The first model layer checks replay capacity before updating the cache.
    if CHECK_CAPACITY:
        tl.device_assert(pos < max_len, "StaticArkCache overflow")
    if FUSE_POST:
        # One CTA owns every head of this request, including its old metadata.
        sh = tl.arange(0, STATE_TILE)
        f = tl.load(raw_f + b * RF0 + sh * RF1, sh < HS, 0.0).to(tl.float32)
        decay = logsigmoid_triton(f) / DIV
        tl.store(f_new_ptr + b * f_s0 + sh * f_s1, decay, sh < HS)
        r = tl.load(raw_r + b * RR0 + h * RR1, live_head, 0.0).to(tl.float32)
        is_sm = r > THRESH
        tl.store(is_softmax_ptr + b * sm_s0 + h * sm_s1, is_sm, live_head)
        sr = tl.load(raw_r + b * RR0 + (sh // (HS // H_kv)) * RR1, sh < HS, 0.0).to(tl.float32)
        tl.store(linear + b * HS + sh, ~(sr > THRESH), sh < HS)
        tl.store(pos_snapshot_ptr + b + tl.zeros_like(h), pos, h == 0)

    valid_pos = (pos >= 0) & (pos < max_len)
    safe_pos = tl.minimum(tl.maximum(pos, 0), max_len - 1)

    # -------- cumulative decay / query position (distinct decay heads) --------
    hq0 = h * (H_q // H_kv)
    if FUSE_POST:
        f_val = tl.gather(decay, tl.minimum(h * (HS // H_kv), STATE_TILE - 1), 0)
    else:
        f_val = tl.load(f_new_ptr + b * f_s0 + (h if KV_DECAY else hq0) * f_s1, live_head, 0.0).to(tl.float32)
    bhk = b * H_kv + h
    last_cum = tl.load(last_log_cum_ptr + bhk if FUSE_POST else last_log_cum_in_ptr + bhk, live_head, 0.0).to(tl.float32)
    if FUSE_POST:
        tl.store(last_log_cum_in_ptr + bhk, last_cum, live_head)
    # Preserve the FP32 rounding boundary of the separately stored decay.
    new_cum = tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[last_cum, f_val], dtype=tl.float32, is_pure=True, pack=1
    )
    pos_off_hk = (b * max_len + safe_pos) * H_kv + h
    tl.store(log_cum_ptr + pos_off_hk, new_cum, mask=live_head & valid_pos)
    tl.store(last_log_cum_ptr + bhk, new_cum, mask=live_head & valid_pos)
    tl.store(q_pos_start_ptr + b + tl.zeros_like(h), safe_pos.to(tl.int32), mask=(h == 0) & valid_pos)

    # -------- KV append path (H_kv) --------
    is_hk = h < H_kv

    sm_off = b * sm_s0 + h * sm_s1
    if not FUSE_POST:
        is_sm = tl.load(is_softmax_ptr + sm_off, mask=is_hk, other=0).to(tl.int1)

    slot_i32 = tl.load(n_valid_ptr + bhk, mask=is_hk, other=0)
    slot = slot_i32.to(tl.int64)
    valid_slot = (slot >= 0) & (slot < max_len)
    safe_slot = tl.minimum(tl.maximum(slot, 0), max_len - 1)
    if DEBUG:
        tl.device_assert((pos >= 0) & (pos < max_len), "Ark cache position out of bounds")
        tl.device_assert(~is_sm | valid_slot, "Ark retained slot out of bounds")
    write_kv = is_hk & is_sm & valid_slot & valid_pos

    slot_off = (b * max_len + safe_slot) * H_kv + h
    tl.store(key_idx_ptr + slot_off, pos, mask=write_kv)

    # Store per-cache-entry log_cum for this KV head group.
    logk_off = b * logk_s0 + safe_slot * logk_s1 + h * logk_s2
    tl.store(logk_buf_ptr + logk_off, new_cum, mask=write_kv)

    if EARLY_SNAPSHOT and snapshot_dst is not None:
        # The previous recurrent state is ready while Q/K normalize.
        _copy_recurrent_log_snapshot(snapshot_src, snapshot_dst, bhk, is_hk, D, BLOCK_D)

    d_offs = tl.arange(0, BLOCK_D)
    k_new_base = b * k_s0 + h * k_s1
    k_buf_base = ((b * max_len + safe_slot) * H_kv + h) * D
    if WAIT_FOR_NORM:
        # The scan may load Q early, so release it only after both norms are visible.
        tl.extra.cuda.gdc_wait()
        if RELEASE_SCAN:
            tl.extra.cuda.gdc_launch_dependents()
    if PAIRED_KV:
        tl.static_assert(FUSE_POST and retained_bound is None and BLOCK_D == BLOCK_Dv)
        tl.static_assert(k_new_ptr.dtype.element_ty == v_new_ptr.dtype.element_ty)
        tl.static_assert(k_buf_ptr.dtype.element_ty == v_buf_ptr.dtype.element_ty)
        lanes = tl.arange(0, 2 * BLOCK_D)
        is_value = lanes >= BLOCK_D
        feature = lanes % BLOCK_D
        k_src = k_new_ptr + k_new_base[:, None] + feature[None, :] * k_s2
        v_new_base = b * v_s0 + h * v_s1
        v_src = v_new_ptr + v_new_base[:, None] + feature[None, :] * v_s2
        source = tl.where(is_value[None, :], v_src, k_src)
        mask = write_kv[:, None] & (feature[None, :] < tl.where(is_value[None, :], Dv, D))
        payload = tl.load(source, mask, 0.)
        v_buf_base = ((b * max_len + safe_slot) * H_kv + h) * Dv
        k_dst = k_buf_ptr + k_buf_base[:, None] + feature[None, :]
        v_dst = v_buf_ptr + v_buf_base[:, None] + feature[None, :]
        tl.store(tl.where(is_value[None, :], v_dst, k_dst), payload, mask)
    else:
        k_vals = tl.load(
            k_new_ptr + k_new_base[:, None] + d_offs[None, :] * k_s2,
            mask=(d_offs[None, :] < D) & write_kv[:, None],
            other=0.0,
        )
        tl.store(k_buf_ptr + k_buf_base[:, None] + d_offs[None, :], k_vals, mask=(d_offs[None, :] < D) & write_kv[:, None])

        dv_offs = tl.arange(0, BLOCK_Dv)
        v_new_base = b * v_s0 + h * v_s1
        v_buf_base = ((b * max_len + safe_slot) * H_kv + h) * Dv
        v_vals = tl.load(
            v_new_ptr + v_new_base[:, None] + dv_offs[None, :] * v_s2,
            mask=(dv_offs[None, :] < Dv) & write_kv[:, None],
            other=0.0,
        )
        tl.store(v_buf_ptr + v_buf_base[:, None] + dv_offs[None, :], v_vals, mask=(dv_offs[None, :] < Dv) & write_kv[:, None])

    if retained_bound is not None:
        # The appended row is already in registers. Publish its contribution
        # to the monotone bound before the scan reads the new cache prefix.
        prev_log = tl.load(
            logk_buf_ptr + b * logk_s0 + (safe_slot - 1) * logk_s1 + h * logk_s2,
            write_kv & (slot > 0), 0.,
        )
        key = k_vals.to(tl.float32)
        value = v_vals.to(tl.float32)
        norm = tl.maximum(NORM_FLOOR, 2. * tl.sqrt(tl.sum(key * key, 1)), propagate_nan=tl.PropagateNan.ALL)
        safe = (norm < MAX_KEY_NORM) & (tl.abs(new_cum) < MAX_LOG_DECAY)
        safe &= tl.min((tl.abs(value) <= MAX_VALUE).to(tl.int32), 1) != 0
        safe &= (slot == 0) | (new_cum <= prev_log)
        old_bound = tl.load(retained_bound + bhk, write_kv, 0.)
        bound = tl.maximum(old_bound, tl.where(safe, norm, float("inf")))
        tl.store(retained_bound + bhk, bound, write_kv)

    if not EARLY_SNAPSHOT and snapshot_dst is not None:
        _copy_recurrent_log_snapshot(snapshot_src, snapshot_dst, bhk, is_hk, D, BLOCK_D)

    # The slot load is replicated across warps, and every warp uses it to
    # address its K/V lanes. Publishing the count earlier lets a late warp
    # read the incremented count and write part of the vector to the next
    # slot. Finish the payload accesses before publishing the count.
    tl.debug_barrier()
    tl.store(n_valid_ptr + bhk, slot_i32 + 1, mask=write_kv)
    tl.store(pos_ptr + b + tl.zeros_like(h), pos + valid_pos.to(pos.dtype), mask=h == 0)


@triton.jit
def _snapshot_cache_step_kernel(
    POS, LAST, LAST_SNAPSHOT, POS_SNAPSHOT,
    B: tl.constexpr, PS: tl.constexpr,
    LS0: tl.constexpr, LS1: tl.constexpr, SS0: tl.constexpr, SS1: tl.constexpr,
    H_META: tl.constexpr, COPY_LAST: tl.constexpr, BLOCK: tl.constexpr,
):
    if COPY_LAST:
        for start in range(tl.cdiv(B * H_META, BLOCK)):
            i = start * BLOCK + tl.arange(0, BLOCK)
            live = i < B * H_META
            b, h = i // H_META, i % H_META
            previous = tl.load(LAST + b * LS0 + h * LS1, live, 0)
            tl.store(LAST_SNAPSHOT + b * SS0 + h * SS1, previous, live)
    for start in range(tl.cdiv(B, BLOCK)):
        b = start * BLOCK + tl.arange(0, BLOCK)
        old_pos = tl.load(POS + b * PS, b < B, 0)
        tl.store(POS_SNAPSHOT + b, old_pos, b < B)


def _prepare_static_cache_step(pos, last, snapshot, pos_snapshot):
    """Snapshot the inputs shared by the in-place cache-update blocks."""
    if pos.device.type != "cuda":
        raise RuntimeError("StaticArkLayerState.step requires CUDA cache buffers")
    if snapshot.shape != last.shape or snapshot.dtype != last.dtype or snapshot.device != last.device:
        raise ValueError("cache snapshot must match the current cumulative decay")
    if pos_snapshot.shape != pos.shape or pos_snapshot.dtype != pos.dtype:
        raise ValueError("position snapshot must match the current position")

    def unsafe_overlap(src, dst):
        return torch._C._overlaps(src, dst) and not (src.data_ptr() == dst.data_ptr() and src.stride() == dst.stride())

    if unsafe_overlap(last, snapshot) or unsafe_overlap(pos, pos_snapshot):
        raise RuntimeError("input and output refer to a single memory location; clone before committing")
    autograd_copy = torch.is_grad_enabled() and (last.requires_grad or snapshot.requires_grad)
    _snapshot_cache_step_kernel[(1,)](
        pos, last, snapshot, pos_snapshot,
        pos.shape[0], pos.stride(0), *last.stride(), *snapshot.stride(),
        last.shape[1], not autograd_copy,
        BLOCK=min(2048, max(256, host_next_power_of_2(last.numel()))),
        num_warps=4,
    )
    if autograd_copy:
        snapshot.copy_(last)


def _call_cache_step_kernel_eager(
    buffers: CacheStepBuffers,
    f_new: Optional[torch.Tensor],
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    is_softmax: Optional[torch.Tensor],
    query_heads: int,
    *,
    raw_decay: Optional[torch.Tensor] = None,
    router_logits: Optional[torch.Tensor] = None,
    decay_out: Optional[torch.Tensor] = None,
    softmax_mask_out: Optional[torch.Tensor] = None,
    linear_mask_out: Optional[torch.Tensor] = None,
    normalizer: float = 1.0,
    threshold: float = 0.5,
    check_capacity: bool = False,
    retained_bound: Optional[torch.Tensor] = None,
    snapshot_src: Optional[torch.Tensor] = None,
    snapshot_dst: Optional[torch.Tensor] = None,
    release_scan: bool = False,
    wait_for_norm: bool = False,
    prefetch_mean: Optional[torch.Tensor] = None,
) -> None:
    (
        log_cum,
        last_log_cum,
        last_log_cum_snapshot,
        q_pos_start,
        k_buf,
        v_buf,
        key_idx,
        logk_buf,
        n_valid,
        pos,
        pos_snapshot,
    ) = buffers
    B, H_kv, D = k_new.shape
    H_q, Dv = query_heads, v_new.shape[-1]
    max_len = log_cum.shape[1]
    fused = raw_decay is not None
    if fused:
        if f_new is not None or is_softmax is not None:
            raise ValueError("fused cache update accepts output destinations, not completed decay/route inputs")
        if any(t is None for t in (router_logits, decay_out, softmax_mask_out, linear_mask_out)):
            raise ValueError("fused cache update requires raw logits and all output destinations")
        f_new, is_softmax = decay_out, softmax_mask_out
    else:
        if any(t is not None for t in (router_logits, decay_out, softmax_mask_out, linear_mask_out)):
            raise ValueError("fused cache-update arguments require raw_decay")
        if f_new is None or is_softmax is None:
            raise ValueError("ordinary cache update requires completed decay and route inputs")
    options = {}
    if fused:
        raw_f, raw_r = raw_decay, router_logits
        linear = linear_mask_out
        divisor = normalizer
        hs = raw_f.shape[-1]
        if (
            raw_f.shape != (B, 1, hs)
            or raw_r.shape != (B, 1, H_kv)
            or hs % H_kv
            or f_new.shape != (B, hs)
            or linear.shape != (B, 1, hs, 1)
            or not linear.is_contiguous()
            or is_softmax.shape != (B, H_kv)
            or not is_softmax.is_contiguous()
            or divisor <= 0
        ):
            raise ValueError("invalid fused postprocessing shapes or layout")
        if (
            raw_f.dtype != raw_r.dtype
            or raw_r.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or linear.dtype != torch.bool
            or is_softmax.dtype != torch.bool
            or f_new.dtype != torch.float32
            or any(t.device != k_new.device for t in (raw_f, raw_r, linear, f_new, is_softmax))
        ):
            raise ValueError("invalid fused postprocessing dtype or device")
        if any(torch._C._overlaps(src, dst) for src in (raw_f, raw_r) for dst in (linear, f_new, is_softmax)):
            raise ValueError("fused postprocessing input/output alias")
        options = dict(
            raw_f=raw_f,
            raw_r=raw_r,
            linear=linear,
            RF0=raw_f.stride(0),
            RF1=raw_f.stride(2),
            RR0=raw_r.stride(0),
            RR1=raw_r.stride(2),
            HS=hs,
            STATE_TILE=host_next_power_of_2(hs),
            DIV=divisor,
            THRESH=logit_threshold(threshold),
        )
    else:
        _prepare_static_cache_step(pos, last_log_cum, last_log_cum_snapshot, pos_snapshot)

    BLOCK_D = host_next_power_of_2(D)
    BLOCK_Dv = host_next_power_of_2(Dv)

    f_s0, f_s1 = f_new.stride()
    k_s0, k_s1, k_s2 = k_new.stride()
    v_s0, v_s1, v_s2 = v_new.stride()
    sm_s0, sm_s1 = is_softmax.stride()

    if wait_for_norm:
        options["launch_pdl"] = True

    if prefetch_mean is not None and prefetch_mean.data_ptr() % 16:
        prefetch_mean = None

    # One block owns a KV head and its shared decay timeline entry.
    _static_cache_step_kernel[(B, 1 if fused else H_kv)](
        log_cum,
        last_log_cum,
        last_log_cum_snapshot,
        q_pos_start,
        k_buf,
        v_buf,
        key_idx,
        logk_buf,
        n_valid,
        pos,
        pos_snapshot,
        f_new,
        k_new,
        v_new,
        is_softmax,
        f_s0,
        f_s1,
        k_s0,
        k_s1,
        k_s2,
        v_s0,
        v_s1,
        v_s2,
        sm_s0,
        sm_s1,
        max_len,
        H_q,
        H_kv,
        D,
        Dv,
        logk_buf.stride(0),
        logk_buf.stride(1),
        logk_buf.stride(2),
        BLOCK_D=BLOCK_D,
        BLOCK_Dv=BLOCK_Dv,
        KV_DECAY=f_new.shape[-1] == H_kv,
        DEBUG=validation_enabled(),
        CHECK_CAPACITY=check_capacity,
        debug=validation_enabled() or check_capacity,
        HEAD_TILE=host_next_power_of_2(H_kv) if fused else 1,
        FUSE_POST=fused,
        retained_bound=retained_bound, snapshot_src=snapshot_src, snapshot_dst=snapshot_dst,
        RELEASE_SCAN=release_scan, WAIT_FOR_NORM=wait_for_norm,
        EARLY_SNAPSHOT=wait_for_norm and snapshot_dst is not None,
        prefetch_mean=prefetch_mean,
        PAIRED_KV=(
            fused and wait_for_norm and retained_bound is None
            and B == 16 and H_kv == 4 and D == Dv == 128
            and 1024 <= max_len <= 1288
            and k_new.dtype == v_new.dtype == k_buf.dtype == v_buf.dtype == torch.bfloat16
        ),
        **options,
    )


@torch.library.custom_op(
    "ark::cache_decode_step",
    mutates_args=("buffers", "decay_out", "softmax_mask_out", "linear_mask_out", "retained_bound", "snapshot_dst"),
)
def _cache_decode_step(
    buffers: list[torch.Tensor],
    decay: Optional[torch.Tensor],
    keys: torch.Tensor,
    values: torch.Tensor,
    route: Optional[torch.Tensor],
    query_heads: int,
    raw_decay: Optional[torch.Tensor],
    router_logits: Optional[torch.Tensor],
    decay_out: Optional[torch.Tensor],
    softmax_mask_out: Optional[torch.Tensor],
    linear_mask_out: Optional[torch.Tensor],
    normalizer: float,
    threshold: float,
    check_capacity: bool,
    retained_bound: Optional[torch.Tensor],
    snapshot_src: Optional[torch.Tensor],
    snapshot_dst: Optional[torch.Tensor],
    release_scan: bool,
    wait_for_norm: bool,
    prefetch_mean: Optional[torch.Tensor],
) -> None:
    _call_cache_step_kernel_eager(
        CacheStepBuffers(*buffers),
        decay, keys, values, route, query_heads,
        raw_decay=raw_decay, router_logits=router_logits,
        decay_out=decay_out, softmax_mask_out=softmax_mask_out,
        linear_mask_out=linear_mask_out, normalizer=normalizer,
        threshold=threshold, check_capacity=check_capacity, retained_bound=retained_bound,
        snapshot_src=snapshot_src, snapshot_dst=snapshot_dst, release_scan=release_scan,
        wait_for_norm=wait_for_norm, prefetch_mean=prefetch_mean,
    )


@_cache_decode_step.register_fake
def _cache_decode_step_fake(
    buffers, decay, keys, values, route, query_heads,
    raw_decay, router_logits, decay_out, softmax_mask_out, linear_mask_out,
    normalizer, threshold, check_capacity, retained_bound, snapshot_src, snapshot_dst, release_scan, wait_for_norm, prefetch_mean,
):
    return None


def cache_decode_step(
    buffers: CacheStepBuffers,
    decay: Optional[torch.Tensor],
    keys: torch.Tensor,
    values: torch.Tensor,
    route: Optional[torch.Tensor],
    query_heads: int,
    *,
    raw_decay: Optional[torch.Tensor] = None,
    router_logits: Optional[torch.Tensor] = None,
    decay_out: Optional[torch.Tensor] = None,
    softmax_mask_out: Optional[torch.Tensor] = None,
    linear_mask_out: Optional[torch.Tensor] = None,
    normalizer: float = 1.0,
    threshold: float = 0.5,
    check_capacity: bool = False,
    retained_bound: Optional[torch.Tensor] = None,
    snapshot_src: Optional[torch.Tensor] = None,
    snapshot_dst: Optional[torch.Tensor] = None,
    release_scan: bool = False,
    wait_for_norm: bool = False,
    prefetch_mean: Optional[torch.Tensor] = None,
) -> None:
    """Update cache storage from completed inputs or fused raw logits.

    Ordinary updates read ``decay`` and ``route``. Fused updates require those
    inputs to be None and write ``decay_out`` [B,Hstate], ``softmax_mask_out``
    [B,Hkv] and ``linear_mask_out`` [B,1,Hstate,1] from the supplied logits.
    Destinations belong to the caller; only cache buffers and destinations mutate.
    """
    if not torch.compiler.is_compiling():
        return _call_cache_step_kernel_eager(
            buffers, decay, keys, values, route, query_heads,
            raw_decay=raw_decay, router_logits=router_logits,
            decay_out=decay_out, softmax_mask_out=softmax_mask_out,
            linear_mask_out=linear_mask_out, normalizer=normalizer,
            threshold=threshold, check_capacity=check_capacity, retained_bound=retained_bound,
            snapshot_src=snapshot_src, snapshot_dst=snapshot_dst, release_scan=release_scan,
            wait_for_norm=wait_for_norm, prefetch_mean=prefetch_mean,
        )
    # Flatten only the persistent cache structure at the compiler boundary.
    _cache_decode_step(
        list(buffers), decay, keys, values, route,
        query_heads, raw_decay, router_logits, decay_out,
        softmax_mask_out, linear_mask_out, normalizer, threshold, check_capacity,
        retained_bound, snapshot_src, snapshot_dst, release_scan, wait_for_norm, prefetch_mean,
    )
