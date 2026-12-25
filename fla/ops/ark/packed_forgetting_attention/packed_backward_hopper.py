"""H100 packed attention backward for BF16 inputs and 64- and 128-wide heads."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier, tma
from triton.experimental.gluon.language.nvidia.hopper import warpgroup_mma, warpgroup_mma_wait
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

BLOCK_Q = 128
BLOCK_K = 128
QUERY_PARTS = 7
KEY_PARTS = 32


LOAD: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [8, 1], [1, 0])
ROW: gl.constexpr = gl.SliceLayout(1, LOAD)
COL: gl.constexpr = gl.SliceLayout(0, LOAD)
MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[8, 1], instr_shape=[16, 64, 16])
DQ_MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, 32, 16])
WARP_ROWS: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
BF16_SHARED: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
INPUT_SHARED: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=3)
DQ_SHARED: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2)
MMA_Q32: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[8, 1], instr_shape=[16, 32, 16])
DQ_MMA_Q32: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, 16, 16])
DS_SHARED_Q32: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=16, rank=2)
STATS_SHARED: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

MMA_K64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, 32, 16])


@gluon.jit
def _relative_keys(indices, position, length):
    # Bound absolute positions before subtracting so the mask itself uses i32.
    position = position.to(gl.int64)
    offset = gl.minimum(indices.to(gl.int64), position + length) - position
    return gl.maximum(offset, 0).to(gl.int32)


@gluon.jit
def _first_query(relative, indices, length, begin, BQ: gl.constexpr):
    first = gl.min(gl.where(indices >= 0, relative, length), 0)
    return gl.maximum(first // BQ * BQ, begin)


@gluon.jit
def _load_queries(
    q_desc, do_desc, q_tiles, do_tiles, loaded, consumed, stats,
    KEY_IDX, L, INV_SUM, DELTA, TQ, HQ: gl.constexpr,
    key_strides, max_strides, delta_strides, LOG_CUM, GRAD_LOG, TLOG, decay_strides,
    HAS_DECAY: gl.constexpr, KV_DECAY: gl.constexpr, TAIL_Q: gl.constexpr, BK: gl.constexpr,
    b, hk, hq, position, query_begin, query_end, key_begin, key_end, stops, HAS_STOPS: gl.constexpr,
    BQ: gl.constexpr, FEATURES: gl.constexpr,
):
    kib, kit, kih = key_strides
    lb, lt, lh = max_strides
    db, dt, dh = delta_strides
    lcb, lct, lch = decay_strides
    step = 0
    for start_k in range(key_begin, key_end, BK):
        # The live packed prefix is sorted by source position.
        idx = gl.load(KEY_IDX + b*kib + start_k*kit + hk*kih)
        first = gl.maximum(_relative_keys(idx, position, TQ) // BQ * BQ, query_begin)
        stop = query_end if not HAS_STOPS else gl.minimum(query_end, gl.load(stops + start_k // BK))
        for start_q in range(first, stop, BQ):
            slot = step % 2
            phase = step // 2 & 1
            if step >= 2:
                mbarrier.wait(consumed.index(slot), phase ^ 1)
            barrier = loaded.index(slot)
            mbarrier.expect(barrier, 2 * BQ * FEATURES * 2)
            if TAIL_Q:
                # The batch is a separate descriptor axis so OOB rows
                # zero-fill even at the end of the first batch item.
                coords = [b, start_q, hq * FEATURES]
            else:
                coords = [b*TQ + start_q, hq, 0]
            tma.async_load(q_desc, coords, barrier, q_tiles.index(slot))
            tma.async_load(do_desc, coords, barrier, do_tiles.index(slot))

            row = start_q + gl.arange(0, BQ, layout=WARP_ROWS)
            row_valid = row < TQ if TAIL_Q else gl.full((BQ,), True, gl.int1, WARP_ROWS)
            stats[0].index(slot).store(gl.load(L + b*lb + row*lt + hq*lh, row_valid, -float("inf")))
            stats[1].index(slot).store(gl.load(INV_SUM + (b*TQ + row)*HQ + hq, row_valid, 0.))
            stats[2].index(slot).store(gl.load(DELTA + b*db + row*dt + hq*dh, row_valid, 0.))
            if HAS_DECAY:
                absolute = row + position.to(gl.int64)
                decay_head = hk if KV_DECAY else hq
                values = gl.load(LOG_CUM + b*lcb + absolute*lct + decay_head*lch,
                                 (absolute >= 0) & (absolute < TLOG), 0.)
                stats[3].index(slot).store(values)
                if GRAD_LOG is not None:
                    stats[4].index(slot).store(gl.load(GRAD_LOG + (b*TQ + row)*HQ + hq, row_valid, 0.))
            if FEATURES == 128 and not HAS_DECAY and GRAD_LOG is not None:
                stats[3].index(slot).store(gl.load(GRAD_LOG + (b*TQ + row)*HQ + hq, row_valid, 0.))
            gl.barrier()
            mbarrier.arrive(loaded.index(slot))
            step += 1


@gluon.jit
def _reduce_dq(
    dq_desc, dq_tiles, ready, released, KEY_IDX, TQ, HQ: gl.constexpr, TAIL_Q: gl.constexpr, BK: gl.constexpr,
    key_strides, b, hk, hq, position, query_begin, query_end, key_begin, key_end, stops, HAS_STOPS: gl.constexpr,
    BQ: gl.constexpr,
):
    kib, kit, kih = key_strides
    step = 0
    for start_k in range(key_begin, key_end, BK):
        # The live packed prefix is sorted by source position.
        idx = gl.load(KEY_IDX + b*kib + start_k*kit + hk*kih)
        first = gl.maximum(_relative_keys(idx, position, TQ) // BQ * BQ, query_begin)
        stop = query_end if not HAS_STOPS else gl.minimum(query_end, gl.load(stops + start_k // BK))
        for start_q in range(first, stop, BQ):
            slot = step % 2
            mbarrier.wait(ready.index(slot), step // 2 & 1)
            dq_rows = gl.cdiv(TQ, BQ) * BQ if TAIL_Q else TQ
            tma.async_atomic_add(dq_desc, [(b*HQ + hq)*dq_rows + start_q, 0], dq_tiles.index(slot))
            # Only the older group needs to have finished reading its source.
            if step > 0:
                tma.store_wait(1)
                mbarrier.arrive(released.index(1 - slot))
            step += 1
    tma.store_wait(0, read_only=False)


@gluon.jit
def _compute(
    K, V, KEY_IDX, LOG_CUM, GRAD_LOG, DK, DV, SUM_DP_K,
    TQ, TK, TLOG, scaling, part_stride,
    q_tiles, do_tiles, dq_tiles, loaded, consumed, ready, released, stats,
    b, hk, hq, split, position, n, query_begin, query_end, key_begin, key_end, stops, HAS_STOPS: gl.constexpr,
    HQ: gl.constexpr, G: gl.constexpr, HAS_DECAY: gl.constexpr, KV_DECAY: gl.constexpr, TAIL_Q: gl.constexpr,
    k_strides, v_strides, key_strides, decay_strides, dk_strides, dv_strides, DIRECT: gl.constexpr, BK: gl.constexpr,
    BQ: gl.constexpr, FEATURES: gl.constexpr,
    NEED_Q: gl.constexpr, NEED_K: gl.constexpr, NEED_V: gl.constexpr, NEED_LOG: gl.constexpr,
):
    kb, kt, kh, kd = k_strides
    vb, vt, vh, vd = v_strides
    kib, kit, kih = key_strides
    lcb, lct, lch = decay_strides
    dkt, dkh, dkd = dk_strides
    dvt, dvh, dvd = dv_strides
    if BQ == 32:
        mma: gl.constexpr = MMA_Q32
        dq_mma: gl.constexpr = DQ_MMA_Q32
        ds_shared: gl.constexpr = DS_SHARED_Q32
    else:
        mma: gl.constexpr = MMA_K64 if BK == 64 else MMA
        dq_mma: gl.constexpr = DQ_MMA
        ds_shared: gl.constexpr = BF16_SHARED
    score_queries: gl.constexpr = gl.SliceLayout(0, mma)
    score_keys: gl.constexpr = gl.SliceLayout(1, mma)
    kv_mma: gl.constexpr = gl.NVMMADistributedLayout([3, 0], [8, 1], [16, 64, 16]) if FEATURES == 128 and HAS_DECAY else mma
    mma_left: gl.constexpr = gl.DotOperandLayout(0, kv_mma, 2)
    query_step: gl.constexpr = min(64, BQ)
    rows = gl.arange(0, BK, layout=ROW)
    qrows = gl.arange(0, query_step, layout=ROW)
    cols = gl.arange(0, FEATURES, layout=COL)
    SUM_DP_K += (split // G).to(gl.int64) * part_stride
    scaling = scaling.to(gl.float32)
    step = 0
    for start_k in range(key_begin, key_end, BK):
        if not HAS_STOPS or gl.load(stops + start_k // BK) >= 0:
            key = start_k + rows
            live_key = key < n
            indices = gl.load(KEY_IDX + b*kib + key*kit + hk*kih, live_key, -1)
            relative = _relative_keys(indices, position, TQ)
            key_positions = gl.convert_layout(relative, score_keys)
            valid_keys = gl.convert_layout(indices >= 0, score_keys)
            k = gl.load(K + b*kb + key[:, None]*kt + hk*kh + cols[None, :]*kd, live_key[:, None], 0.)
            v = gl.load(V + b*vb + key[:, None]*vt + hk*vh + cols[None, :]*vd, live_key[:, None], 0.)
            k = gl.allocate_shared_memory(gl.bfloat16, [BK, FEATURES], BF16_SHARED, k)
            v = gl.allocate_shared_memory(gl.bfloat16, [BK, FEATURES], BF16_SHARED, v)
            fence_async_shared()
            dk = gl.full((BK, FEATURES), 0., gl.float32, kv_mma)
            dv = gl.full((BK, FEATURES), 0., gl.float32, kv_mma)
            if HAS_DECAY:
                decay_sum = gl.full((BK,), 0., gl.float32, ROW)
                decay_head = hk if KV_DECAY else hq
                key_decay = gl.load(LOG_CUM + b*lcb + indices*lct + decay_head*lch,
                                    (indices >= 0) & (indices < TLOG), 0.)
                key_decay = gl.convert_layout(key_decay, score_keys)

            first = _first_query(relative, indices, TQ, query_begin, BQ)
            stop = query_end if not HAS_STOPS else gl.minimum(query_end, gl.load(stops + start_k // BK))
            for start_q in range(first, stop, BQ):
                slot = step % 2
                phase = step // 2 & 1
                mbarrier.wait(loaded.index(slot), phase)
                q_tile = q_tiles.index(slot).reshape((BQ, FEATURES))
                do_tile = do_tiles.index(slot).reshape((BQ, FEATURES))
                # Split wider query tiles to limit the live score state.
                for row_base in gl.static_range(0, BQ, query_step):
                    query = start_q + row_base + qrows
                    q = q_tile.slice(row_base, query_step)
                    do = do_tile.slice(row_base, query_step)
                    score_zero = gl.full((BK, query_step), 0., gl.float32, mma)
                    row_max = stats[0].index(slot).slice(row_base, query_step).load(score_queries)
                    inv_sum = stats[1].index(slot).slice(row_base, query_step).load(score_queries)
                    delta = stats[2].index(slot).slice(row_base, query_step).load(score_queries)
                    row_live = row_max > -float("inf")
                    if HAS_DECAY:
                        logits = warpgroup_mma(k, q.permute((1, 0)), score_zero) * scaling
                    else:
                        # Let dP run while the score fragment is normalized.
                        logits = warpgroup_mma(k, q.permute((1, 0)), score_zero, is_async=True)
                        ds = warpgroup_mma(v, do.permute((1, 0)), score_zero, is_async=True)
                        logits, _ = warpgroup_mma_wait(1, deps=(logits, q))
                        logits = logits * scaling
                    score_query = start_q + row_base + gl.arange(0, query_step, layout=score_queries)
                    allowed = (valid_keys[:, None] & (key_positions[:, None] <= score_query[None, :])
                               & row_live[None, :])
                    if HAS_DECAY:
                        q_decay = stats[3].index(slot).slice(row_base, query_step).load(score_queries)
                        logits += q_decay[None, :] - key_decay[:, None]
                    logits = gl.where(allowed, logits, -float("inf"))
                    row_max = gl.where(row_live, row_max, 0.)
                    p = gl.exp2((logits - row_max[None, :]) * 1.4426950216) * inv_sum[None, :]
                    p = gl.where(allowed, gl.where(n == 1, 1., p), 0.)

                    if not HAS_DECAY:
                        ds, _ = warpgroup_mma_wait(0, deps=(ds, do))
                        ds = ds - delta[None, :]
                    if HAS_DECAY:
                        ds = warpgroup_mma(v, do.permute((1, 0)), score_zero, is_async=True)
                    if NEED_V:
                        p_hi = p.to(gl.bfloat16)
                        dv = warpgroup_mma(gl.convert_layout(p_hi, mma_left), do, dv, is_async=True)
                        p_lo = (p - p_hi.to(gl.float32)).to(gl.bfloat16)
                        dv = warpgroup_mma(gl.convert_layout(p_lo, mma_left), do, dv, is_async=True)
                    if HAS_DECAY:
                        ds, _ = warpgroup_mma_wait(2 if NEED_V else 0, deps=(ds, do))
                        ds = ds - delta[None, :]
                    ds = gl.where(n == 1, 0., ds)
                    if GRAD_LOG is not None:
                        if FEATURES == 128 and not HAS_DECAY:
                            dlog = stats[3].index(slot).slice(row_base, query_step).load(score_queries)
                        elif HAS_DECAY:
                            dlog = stats[4].index(slot).slice(row_base, query_step).load(score_queries)
                        else:
                            if TAIL_Q:
                                dlog = gl.load(GRAD_LOG + (b*TQ + query)*HQ + hq, query < TQ, 0.)
                            else:
                                dlog = gl.load(GRAD_LOG + (b*TQ + query)*HQ + hq)
                            dlog = gl.convert_layout(dlog, score_queries)
                        ds += dlog[None, :]
                    # Round before the decay reduction for every gradient mask.
                    dp = gl.inline_asm_elementwise(
                        "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f",
                        args=[p, gl.where(allowed, ds, 0.)], dtype=gl.float32, is_pure=True, pack=1,
                    )
                    if HAS_DECAY and NEED_LOG:
                        decay_sum += gl.convert_layout(gl.sum(dp, 1), ROW)

                    dp_hi = dp.to(gl.bfloat16)
                    if not NEED_Q:
                        if NEED_K:
                            dk = warpgroup_mma(gl.convert_layout(dp_hi, mma_left), q, dk, is_async=True)
                        dv, dk, _, _ = warpgroup_mma_wait(0, deps=(dv, dk, do, q))
                    elif HAS_DECAY and FEATURES != 128:
                        if NEED_K:
                            dk = warpgroup_mma(gl.convert_layout(dp_hi, mma_left), q, dk, is_async=True)
                        dq_zero = gl.full((query_step, FEATURES), 0., gl.float32, dq_mma)
                        dq_left = gl.convert_layout(dp_hi.permute((1, 0)), gl.DotOperandLayout(0, dq_mma, 2))
                        dq = warpgroup_mma(dq_left, k, dq_zero, is_async=True)
                        dv, dk, dq, _, _, _ = warpgroup_mma_wait(0, deps=(dv, dk, dq, do, q, k))
                        dq_rows = dq
                    else:
                        # Stage the score gradient before issuing dK so the warp group
                        # does independent work between the shared store and the fence.
                        dp_shared = gl.allocate_shared_memory(gl.bfloat16, [BK, query_step], ds_shared, dp_hi)
                        if NEED_K:
                            dk = warpgroup_mma(gl.convert_layout(dp_hi, mma_left), q, dk, is_async=True)
                        gl.barrier()
                        fence_async_shared()
                        dq_zero = gl.full((FEATURES, query_step), 0., gl.float32, dq_mma)
                        dq = warpgroup_mma(k.permute((1, 0)), dp_shared, dq_zero, is_async=True)
                        dv, dk, dq, _, _, _, _ = warpgroup_mma_wait(0, deps=(dv, dk, dq, do, q, k, dp_shared))
                        dq_rows = dq.T
                    if NEED_Q:
                        if DIRECT:
                            dq = gl.convert_layout(dq_rows, LOAD) * scaling
                            offset = ((b * TQ + query) * HQ + hq)[:, None] * FEATURES + cols[None, :]
                            gl.store(dq_tiles + offset, dq, query[:, None] < TQ)
                        else:
                            if row_base == 0 and step >= 2:
                                mbarrier.wait(released.index(slot), phase ^ 1)
                            dq_tiles.index(slot).slice(row_base, query_step).store(dq_rows)
                gl.barrier()
                mbarrier.arrive(consumed.index(slot))
                if NEED_Q and not DIRECT:
                    fence_async_shared()
                    mbarrier.arrive(ready.index(slot))
                step += 1

            if HAS_DECAY and NEED_LOG:
                # Inactive spans still write zeros for the FP32 decay merge.
                gl.store(SUM_DP_K + (b*HQ + hq)*TK + key, decay_sum, live_key)
            kv_live = live_key & (first < stop)
            dk_ptr = DK + (b*TK + key[:, None])*dkt + hk*dkh + cols[None, :]*dkd
            dv_ptr = DV + (b*TK + key[:, None])*dvt + hk*dvh + cols[None, :]*dvd
            if NEED_K:
                gl.atomic_add(dk_ptr, gl.convert_layout(dk, LOAD) * scaling, kv_live[:, None], sem="relaxed")
            if NEED_V:
                gl.atomic_add(dv_ptr, gl.convert_layout(dv, LOAD), kv_live[:, None], sem="relaxed")


@gluon.jit(do_not_specialize=["TQ", "TK", "TLOG", "part_stride", "NK"])
def packed_backward(
    INV_SUM, GRAD_LOG, K, V, KEY_IDX, Q_POS_START, LOG_CUM, DK, DV, SUM_DP_K, L, DELTA, N_VALID,
    q_desc, do_desc, dq_desc, TQ, TK, TLOG, scaling, part_stride, STOP, NK,
    k_strides, v_strides, key_strides, position_strides, decay_strides,
    dk_strides, dv_strides, max_strides, delta_strides, valid_strides,
    HQ: gl.constexpr, HK: gl.constexpr, G: gl.constexpr,
    HAS_DECAY: gl.constexpr, KV_DECAY: gl.constexpr, SINGLE_KEY_TILE: gl.constexpr,
    TAIL_Q: gl.constexpr = False,
    DIRECT: gl.constexpr = False,
    BK: gl.constexpr = 128,
    BQ: gl.constexpr = 128,
    FEATURES: gl.constexpr = 64,
    QUERY_SPANS: gl.constexpr = 7,
    KEY_SPANS: gl.constexpr = 32,
    NEED_Q: gl.constexpr = True, NEED_K: gl.constexpr = True,
    NEED_V: gl.constexpr = True, NEED_LOG: gl.constexpr = True,
):
    b = gl.program_id(1) // HK
    hk = gl.program_id(1) % HK
    split = gl.program_id(2)
    hq = hk * G + split % G
    query_span = gl.cdiv(TQ, BQ * QUERY_SPANS) * BQ
    query_begin = split // G * query_span
    query_end = gl.minimum(TQ, query_begin + query_span)
    qpb, qph = position_strides
    nvb, nvh = valid_strides
    position = gl.load(Q_POS_START + b*qpb + hq*qph)
    n = gl.load(N_VALID + b*nvb + hk*nvh)
    key_span = BK if SINGLE_KEY_TILE else gl.cdiv(n, KEY_SPANS * BK) * BK
    key_begin = gl.program_id(0) * key_span
    key_end = gl.minimum(n, key_begin + key_span)
    has_stops: gl.constexpr = STOP is not None
    stops = STOP + ((b * HQ + hq) * QUERY_SPANS + split // G) * NK if has_stops else KEY_IDX
    if has_stops:
        # The prepass already initialized decay partials for inactive tiles.
        active = False
        for start_k in range(key_begin, key_end, BK):
            active |= gl.load(stops + start_k // BK) >= 0
        if not active:
            return

    if DIRECT:
        # Each query split owns these rows even when no key is visible.
        kib, kit, kih = key_strides
        idx = gl.load(KEY_IDX + b*kib + key_begin*kit + hk*kih, n > 0, -1)
        first = gl.maximum(_relative_keys(idx, position, TQ) // BQ * BQ, query_begin)
        stop = gl.minimum(first, query_end) if n > 0 else query_end
        rows = gl.arange(0, BQ, layout=ROW)
        cols = gl.arange(0, FEATURES, layout=COL)
        for start_q in range(query_begin, stop, BQ):
            query = start_q + rows
            offset = ((b * TQ + query) * HQ + hq)[:, None] * FEATURES + cols[None, :]
            gl.store(dq_desc + offset, 0., query[:, None] < stop)
    # Decay merge reads zero partials from inactive spans.
    if not HAS_DECAY:
        if key_begin >= key_end:
            return
        kib, kit, kih = key_strides
        idx = gl.load(KEY_IDX + b*kib + key_begin*kit + hk*kih)
        first = gl.maximum(_relative_keys(idx, position, TQ) // BQ * BQ, query_begin)
        if first >= query_end:
            return

    q_tile_shape: gl.constexpr = (2, 1, BQ, FEATURES) if TAIL_Q else (2, BQ, 1, FEATURES)
    q_tiles = gl.allocate_shared_memory(gl.bfloat16, q_tile_shape, INPUT_SHARED)
    do_tiles = gl.allocate_shared_memory(gl.bfloat16, q_tile_shape, INPUT_SHARED)
    if DIRECT or not NEED_Q:
        dq_tiles = dq_desc
    else:
        dq_tiles = gl.allocate_shared_memory(gl.float32, [2, BQ, FEATURES], DQ_SHARED)
    stats = (gl.allocate_shared_memory(gl.float32, [2, BQ], STATS_SHARED),
             gl.allocate_shared_memory(gl.float32, [2, BQ], STATS_SHARED),
             gl.allocate_shared_memory(gl.float32, [2, BQ], STATS_SHARED))
    if HAS_DECAY:
        stats = (stats[0], stats[1], stats[2], gl.allocate_shared_memory(gl.float32, [2, BQ], STATS_SHARED))
        if GRAD_LOG is not None:
            stats = (stats[0], stats[1], stats[2], stats[3], gl.allocate_shared_memory(gl.float32, [2, BQ], STATS_SHARED))
    if FEATURES == 128 and not HAS_DECAY and GRAD_LOG is not None:
        stats = (stats[0], stats[1], stats[2], gl.allocate_shared_memory(gl.float32, [2, BQ], STATS_SHARED))
    loaded = mbarrier.allocate_mbarrier(batch=2)
    consumed = mbarrier.allocate_mbarrier(batch=2)
    if DIRECT or not NEED_Q:
        ready = loaded
        released = consumed
    else:
        ready = mbarrier.allocate_mbarrier(batch=2)
        released = mbarrier.allocate_mbarrier(batch=2)
    for slot in gl.static_range(2):
        # TMA expectation and the row-statistics producer each arrive once.
        mbarrier.init(loaded.index(slot), count=2)
        mbarrier.init(consumed.index(slot), count=1)
        if NEED_Q and not DIRECT:
            mbarrier.init(ready.index(slot), count=1)
            mbarrier.init(released.index(slot), count=1)
    if DIRECT or not NEED_Q:
        gl.warp_specialize(
            ((_compute, (K, V, KEY_IDX, LOG_CUM, GRAD_LOG, DK, DV, SUM_DP_K,
                         TQ, TK, TLOG, scaling, part_stride, q_tiles, do_tiles, dq_tiles,
                         loaded, consumed, ready, released, stats, b, hk, hq, split,
                         position, n, query_begin, query_end, key_begin, key_end, stops, has_stops,
                         HQ, G, HAS_DECAY, KV_DECAY, TAIL_Q, k_strides, v_strides,
                         key_strides, decay_strides, dk_strides, dv_strides, DIRECT, BK, BQ, FEATURES,
                         NEED_Q, NEED_K, NEED_V, NEED_LOG)),
             (_load_queries, (q_desc, do_desc, q_tiles, do_tiles, loaded, consumed, stats,
                              KEY_IDX, L, INV_SUM, DELTA, TQ, HQ, key_strides, max_strides,
                              delta_strides, LOG_CUM, GRAD_LOG, TLOG, decay_strides,
                              HAS_DECAY, KV_DECAY, TAIL_Q, BK, b, hk, hq, position,
                              query_begin, query_end, key_begin, key_end, stops, has_stops, BQ, FEATURES))),
            worker_num_warps=[1], worker_num_regs=[24],
        )
    else:
        gl.warp_specialize(
            ((_compute, (K, V, KEY_IDX, LOG_CUM, GRAD_LOG, DK, DV, SUM_DP_K,
                         TQ, TK, TLOG, scaling, part_stride, q_tiles, do_tiles, dq_tiles,
                         loaded, consumed, ready, released, stats, b, hk, hq, split,
                         position, n, query_begin, query_end, key_begin, key_end, stops, has_stops,
                         HQ, G, HAS_DECAY, KV_DECAY, TAIL_Q, k_strides, v_strides,
                         key_strides, decay_strides, dk_strides, dv_strides, DIRECT, BK, BQ, FEATURES,
                         NEED_Q, NEED_K, NEED_V, NEED_LOG)),
             (_load_queries, (q_desc, do_desc, q_tiles, do_tiles, loaded, consumed, stats,
                              KEY_IDX, L, INV_SUM, DELTA, TQ, HQ, key_strides, max_strides,
                              delta_strides, LOG_CUM, GRAD_LOG, TLOG, decay_strides,
                              HAS_DECAY, KV_DECAY, TAIL_Q, BK, b, hk, hq, position,
                              query_begin, query_end, key_begin, key_end, stops, has_stops, BQ, FEATURES)),
             (_reduce_dq, (dq_desc, dq_tiles, ready, released, KEY_IDX, TQ, HQ, TAIL_Q, BK,
                           key_strides, b, hk, hq, position, query_begin, query_end, key_begin, key_end, stops, has_stops, BQ))),
            worker_num_warps=[1, 1], worker_num_regs=[24, 24],
        )
    for slot in gl.static_range(2):
        mbarrier.invalidate(loaded.index(slot))
        mbarrier.invalidate(consumed.index(slot))
        if NEED_Q and not DIRECT:
            mbarrier.invalidate(ready.index(slot))
            mbarrier.invalidate(released.index(slot))


def descriptors(q, grad, dq, *, tail_q=False, direct=False, block_q=BLOCK_Q):
    b, t, h, d = q.shape
    shape = (b, t, h * d) if tail_q else (b*t, h, d)
    input_block = [1, block_q, d] if tail_q else [block_q, 1, d]
    return (
        TensorDescriptor.from_tensor(q.view(shape), input_block, INPUT_SHARED),
        TensorDescriptor.from_tensor(grad.view(shape), input_block, INPUT_SHARED),
        dq if direct else TensorDescriptor.from_tensor(dq.view(-1, d), [block_q, d], DQ_SHARED),
    )
