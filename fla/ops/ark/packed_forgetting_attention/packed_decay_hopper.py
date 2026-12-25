"""Packed attention with cumulative log-decay and independent H100 compute warpgroups."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_wait
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from .screening_bounds import FORWARD_SPREAD_FACTOR, MAX_ABS_COMPONENT, MAX_ABS_LOG_SCORE


TILE_LAYOUT: gl.constexpr = gl.NVMMASharedLayout(128, 16, rank=3)


@gluon.jit
def _lane_probability_sum(probabilities):
    rows: gl.constexpr = probabilities.shape[0]
    columns: gl.constexpr = probabilities.shape[1]
    linear: gl.constexpr = gl.to_linear_layout(probabilities.type.layout, [rows, columns])
    groups = gl.reshape(gl.convert_layout(probabilities, linear), [rows, columns // 8, 4, 2])
    # One lane owns a pair of columns out of each group of eight WGMMA columns.
    return gl.sum(gl.sum(groups, 3), 1)


@gluon.jit
def _decayed_probabilities(score, col, end, origin, query_decay, key_decay,
                           maximum, total, scale, decay_scale, tail, TRAIN: gl.constexpr, BASE2: gl.constexpr, UNSCALED: gl.constexpr, LOCAL_SUM: gl.constexpr, PRELOAD_BIAS: gl.constexpr):
    neginf: gl.constexpr = -float("inf")
    # A row-constant shift leaves tile softmax probabilities unchanged.
    # Restore the query decay when storing the absolute row statistics.
    if TRAIN and not BASE2:
        score = score * scale.to(gl.float32) + (query_decay[:, None] - key_decay[None, :])
    elif UNSCALED:
        if not PRELOAD_BIAS:
            score = score + ((origin - key_decay) * decay_scale)[None, :]
    else:
        score = score * scale.to(gl.float32) + ((origin - key_decay) * 1.4426950216)[None, :]
    if tail:
        score = gl.where(col[None, :] < end[:, None], score, neginf)
    local_max = gl.max(score, 1)
    new_max = gl.maximum(maximum, local_max)
    if TRAIN and not BASE2:
        alpha = gl.where(maximum > neginf, gl.exp2((maximum - new_max) * 1.4426950216), 0.)
        beta = gl.where(local_max > neginf, gl.exp2((local_max - new_max) * 1.4426950216), 0.)
        center = gl.where(local_max > neginf, local_max, 0.)
        probs = gl.exp2((score - center[:, None]) * 1.4426950216)
        new_total = total * alpha + gl.sum(probs, 1) * beta
    else:
        beta = gl.full(maximum.shape, 1., gl.float32, maximum.type.layout)
        center = gl.where(new_max > neginf, new_max, 0.)
        if UNSCALED:
            alpha = gl.where(maximum > neginf, gl.exp2((maximum - new_max) * scale), 0.)
            probs = gl.exp2(gl.fma(score, scale, -(center * scale)[:, None]))
        else:
            alpha = gl.where(maximum > neginf, gl.exp2(maximum - new_max), 0.)
            probs = gl.exp2(score - center[:, None])
        if LOCAL_SUM:
            alpha_lanes = gl.convert_layout(alpha, gl.SliceLayout(1, total.type.layout))
            new_total = total * alpha_lanes[:, None] + _lane_probability_sum(probs)
        else:
            new_total = total * alpha + gl.sum(probs, 1)
    return probs, alpha, beta, new_max, new_total


@gluon.jit
def _tail_first_tile(iteration, tiles):
    tail_tiles = gl.minimum(tiles, 2)
    return gl.where(iteration < tail_tiles, tiles - 1 - iteration, iteration - tail_tiles)


@gluon.jit
def _stage_key(KDESC, k, decay_tiles, k_ready, k_free, decay_base, cols, tile, tiles, first_key,
               b, hk, num_valid, origin, decay_scale, BK: gl.constexpr, DIM: gl.constexpr,
               KEY_STRIDE: gl.constexpr, K_STAGES: gl.constexpr, PRODUCER_BIAS: gl.constexpr):
    key_start = first_key + (_tail_first_tile(tile, tiles) if PRODUCER_BIAS else tile) * BK
    slot = tile % K_STAGES
    phase = tile // K_STAGES % 2
    if tile >= K_STAGES:
        mbarrier.wait(k_free.index(slot), phase ^ 1)
    barrier = k_ready.index(slot)
    mbarrier.expect(barrier, BK * DIM * 2)
    tma.async_load(KDESC, [b, key_start, hk * DIM], barrier, k.index(slot))
    positions = key_start + cols
    key_decay = gl.load(decay_base + positions * KEY_STRIDE, positions < num_valid, 0.)
    if PRODUCER_BIAS:
        key_decay = (origin - key_decay) * decay_scale
    decay_tiles.index(slot).store(key_decay)
    mbarrier.arrive(barrier)


@gluon.jit
def _load_tiles(QDESC, KDESC, VDESC, q, k, v, decay_tiles, qbar, k_ready, v_ready, k_free, v_free, v_tail, TK,
                b, begin, hq, hk, tiles, first_key, KEY_DECAY, batch_offset, lh, num_valid,
                DECAY, POS, VALUE, T, TLOG, scale, DS: gl.constexpr, PS: gl.constexpr, KS: gl.constexpr,
                BQ: gl.constexpr, BK: gl.constexpr, DIM: gl.constexpr, HK: gl.constexpr, paired, PRODUCER_BIAS: gl.constexpr,
                K_LEAD: gl.constexpr, K_STAGES: gl.constexpr):
    cols = gl.arange(0, BK, layout=gl.BlockedLayout([1], [32], [1], [0]))
    decay_base = KEY_DECAY + batch_offset * KS[0] + lh * KS[2]
    if PRODUCER_BIAS:
        first_pos = begin.to(gl.int64) + gl.load(POS + b * PS[0] + hq * PS[1]).to(gl.int64)
        origin = gl.load(DECAY + batch_offset * DS[0] + first_pos * DS[1] + lh * DS[2],
                         (begin < T) & (first_pos < TLOG), 0.)
        origin = gl.where(gl.abs(origin) < float("inf"), origin, 0.)
        decay_scale = gl.div_rn(1.4426950216, scale)
    mbarrier.expect(qbar, 2 * BQ * DIM * 2)
    tma.async_load(QDESC, [b, begin, hq * DIM], qbar, q.index(0))
    if paired:
        tma.async_load(QDESC, [b, begin, (hq + 1) * DIM], qbar, q.index(1))
    else:
        tma.async_load(QDESC, [b, begin + BQ, hq * DIM], qbar, q.index(1))
    if K_LEAD:
        if tiles > 0:
            _stage_key(KDESC, k, decay_tiles, k_ready, k_free, decay_base, cols, 0, tiles, first_key,
                       b, hk, num_valid, origin, decay_scale, BK, DIM, KS[1], K_STAGES, PRODUCER_BIAS)
    for tile in range(tiles):
        key_start = first_key + (_tail_first_tile(tile, tiles) if PRODUCER_BIAS else tile) * BK
        slot = tile % 2
        phase = tile // 2 % 2
        if K_LEAD:
            if tile + 1 < tiles:
                _stage_key(KDESC, k, decay_tiles, k_ready, k_free, decay_base, cols, tile + 1, tiles, first_key,
                           b, hk, num_valid, origin, decay_scale, BK, DIM, KS[1], K_STAGES, PRODUCER_BIAS)
        elif PRODUCER_BIAS:
            _stage_key(KDESC, k, decay_tiles, k_ready, k_free, decay_base, cols, tile, tiles, first_key,
                       b, hk, num_valid, origin, decay_scale, BK, DIM, KS[1], K_STAGES, True)
        else:
            _stage_key(KDESC, k, decay_tiles, k_ready, k_free, decay_base, cols, tile, tiles, first_key,
                       b, hk, num_valid, 0., 0., BK, DIM, KS[1], K_STAGES, False)
        if tile >= 2:
            mbarrier.wait(v_free.index(slot), phase ^ 1)
        vb = v_ready.index(slot)
        padded = (num_valid < TK) & (num_valid < key_start + BK)
        vt = v.index(slot)
        if padded and DIM == 128:
            # Only this tile contains physical padding. Mask before it enters shared memory.
            pad_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, 1], [1, 0])
            value_col = gl.arange(0, DIM, layout=gl.SliceLayout(0, pad_layout))
            value_base = VALUE + (batch_offset * TK * HK + hk) * DIM
            value_tile = vt.reshape((BK, DIM))
            key = key_start + gl.arange(0, BK, layout=gl.SliceLayout(1, pad_layout))
            ptr = value_base + key[:, None] * (HK * DIM) + value_col[None, :]
            async_copy.async_load(value_tile, ptr, key[:, None] < num_valid)
            async_copy.commit_group()
            async_copy.wait_group(0)
            fence_async_shared()
            mbarrier.arrive(vb)
        else:
            if padded:
                mbarrier.expect(v_tail, BK * DIM * 2)
                tma.async_load(VDESC, [b, key_start, hk * DIM], v_tail, vt)
            else:
                mbarrier.expect(vb, BK * DIM * 2)
                tma.async_load(VDESC, [b, key_start, hk * DIM], vb, vt)
            if padded:
                # Only the last live tile can contain padding. Both compute groups
                # must see sanitized values before issuing PV, even when P is zero.
                mbarrier.wait(v_tail, 0)
                pad_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, 1], [1, 0])
                key = key_start + gl.arange(0, BK, layout=gl.SliceLayout(1, pad_layout))
                values = vt.reshape((BK, DIM)).load(pad_layout)
                vt.reshape((BK, DIM)).store(gl.where(key[:, None] < num_valid, values, 0.))
                fence_async_shared()
                mbarrier.arrive(vb)


@gluon.jit
def _compute(VALUE, ROW_END, VALID, OUT, OUT_DESC, LOG, ROW_MAX, INV_SUM, MEAN, DECAY, KEY_DECAY, POS, TLOG,
             HL: gl.constexpr, DS: gl.constexpr, KS: gl.constexpr, PS: gl.constexpr,
             T, TK, scale, HQ: gl.constexpr, HK: gl.constexpr, COUNTS: gl.constexpr,
             BQ: gl.constexpr, BK: gl.constexpr, DIM: gl.constexpr, NW: gl.constexpr,
             VB: gl.constexpr, VH: gl.constexpr, OVERLAP: gl.constexpr, HAS_PREFIXES: gl.constexpr, UNSCALED: gl.constexpr,
             q, k, v, decay_tiles, qbar, k_ready, v_ready, k_free, v_free, tiles, first_key,
             b, batch_offset, begin, origin_row, hq, hk, ch, lh, min_visible, max_visible, K_STAGES: gl.constexpr):
    TRAIN: gl.constexpr = ROW_MAX is not None
    BASE2: gl.constexpr = DIM == 128
    LOCAL_SUM: gl.constexpr = (BASE2 and (TRAIN or UNSCALED)) or (DIM == 64 and not TRAIN)
    PRELOAD_BIAS: gl.constexpr = UNSCALED and (not TRAIN or (DIM == 128 and not HAS_PREFIXES))
    decay_scale = gl.div_rn(1.4426950216, scale) if UNSCALED else 0.
    score_layout: gl.constexpr = gl.NVMMADistributedLayout([3, 0], [NW, 1], [16, BK, 16])
    value_layout: gl.constexpr = gl.NVMMADistributedLayout([3, 0], [NW, 1], [16, DIM, 16])
    score_rows: gl.constexpr = gl.SliceLayout(1, score_layout)
    score_cols: gl.constexpr = gl.SliceLayout(0, score_layout)
    value_rows: gl.constexpr = gl.SliceLayout(1, value_layout)
    left: gl.constexpr = gl.DotOperandLayout(0, value_layout, 2)
    load_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [NW, 1], [1, 0])
    load_rows: gl.constexpr = gl.SliceLayout(1, load_layout)
    load_cols: gl.constexpr = gl.SliceLayout(0, load_layout)
    row = begin + gl.arange(0, BQ, layout=score_rows)
    end = gl.load(ROW_END + (batch_offset*T + row)*COUNTS + ch, row < T, 0)
    query_pos = row.to(gl.int64) + gl.load(POS + b * PS[0] + hq * PS[1]).to(gl.int64)
    query_decay = gl.load(DECAY + batch_offset * DS[0] + query_pos * DS[1] + lh * DS[2],
                          (row < T) & (query_pos < TLOG), 0.)
    first_pos = origin_row.to(gl.int64) + gl.load(POS + b * PS[0] + hq * PS[1]).to(gl.int64)
    origin = gl.load(DECAY + batch_offset * DS[0] + first_pos * DS[1] + lh * DS[2],
                     (origin_row < T) & (first_pos < TLOG), 0.)
    origin = gl.where(gl.abs(origin) < float("inf"), origin, 0.)
    if HAS_PREFIXES:
        # Bounds cover both consumers and exclude nonexistent query rows.
        first_masked = (min_visible - first_key) // BK
        max_end = max_visible
    else:
        first_masked = (gl.min(end, 0) - first_key) // BK
        max_end = gl.max(end, 0)
    mbarrier.wait(qbar, 0)
    q_tile = q.reshape((BQ, DIM))
    if DIM == 64 and not TRAIN:
        q_operand = q_tile.load(gl.DotOperandLayout(0, score_layout, 2))
    else:
        q_operand = q_tile
    zero = gl.full((BQ, BK), 0., gl.float32, score_layout)
    value_zero = gl.full((BQ, DIM), 0., gl.float32, value_layout)
    neginf: gl.constexpr = -float("inf")
    maximum = gl.full((BQ,), neginf, gl.float32, score_rows)
    if LOCAL_SUM:
        total = _lane_probability_sum(zero)
    else:
        total = gl.full((BQ,), 0., gl.float32, score_rows)
    acc = value_zero
    cols = gl.arange(0, BK, layout=score_cols)
    if tiles > 0:
        mbarrier.wait(k_ready.index(0), 0)
        if PRELOAD_BIAS:
            d = decay_tiles.index(0).load(score_cols)
            bias = gl.broadcast(d[None, :], zero)[0]
        else:
            bias = zero
        kt = k.index(0).reshape((BK, DIM))
        score = warpgroup_mma(q_operand, kt.permute((1, 0)), bias, precision="tf32x3")
        if not PRELOAD_BIAS:
            d = decay_tiles.index(0).load(score_cols)
        mbarrier.arrive(k_free.index(0))
        first_tile = tiles - 1 if PRELOAD_BIAS else 0
        p_float, alpha, beta, maximum, total = _decayed_probabilities(
            score, first_key + first_tile * BK + cols, end, origin, query_decay, d, maximum, total, scale, decay_scale,
            first_tile >= first_masked, TRAIN, BASE2, UNSCALED, LOCAL_SUM, PRELOAD_BIAS,
        )
        p = gl.convert_layout(p_float.to(gl.bfloat16), left)
        acc = acc * gl.convert_layout(alpha, value_rows)[:, None]
        for tile in range(tiles):
            slot = tile % 2
            next_slot = (tile + 1) % K_STAGES
            vt = v.index(slot).reshape((BK, DIM))
            if tile + 1 < tiles:
                phase = (tile + 1) // K_STAGES % 2
                mbarrier.wait(k_ready.index(next_slot), phase)
                if PRELOAD_BIAS:
                    d = decay_tiles.index(next_slot).load(score_cols)
                    score_init = gl.broadcast(d[None, :], zero)[0]
                else:
                    score_init = zero
                kt = k.index(next_slot).reshape((BK, DIM))
                if OVERLAP:
                    pending_score = warpgroup_mma(q_operand, kt.permute((1, 0)), score_init, precision="tf32x3", is_async=True)
                    mbarrier.wait(v_ready.index(slot), tile // 2 % 2)
                    pending_value = warpgroup_mma(p, vt, value_zero if TRAIN and not BASE2 else acc, precision="tf32x3", is_async=True)
                    score, _, _ = warpgroup_mma_wait(1, deps=(pending_score, q_operand, kt))
                else:
                    mbarrier.wait(v_ready.index(slot), tile // 2 % 2)
                    tile_value = warpgroup_mma(p, vt, value_zero if TRAIN and not BASE2 else acc, precision="tf32x3")
                    score = warpgroup_mma(q_operand, kt.permute((1, 0)), score_init, precision="tf32x3")
                next_key_tile = _tail_first_tile(tile + 1, tiles) if PRELOAD_BIAS else tile + 1
                col = first_key + next_key_tile * BK + cols
                if not PRELOAD_BIAS:
                    d = decay_tiles.index(next_slot).load(score_cols)
                mbarrier.arrive(k_free.index(next_slot))
                p_float, alpha, next_beta, maximum, total = _decayed_probabilities(
                    score, col, end, origin, query_decay, d, maximum, total, scale, decay_scale, next_key_tile >= first_masked, TRAIN, BASE2, UNSCALED, LOCAL_SUM, PRELOAD_BIAS,
                )
                if PRELOAD_BIAS:
                    # Reduce the next tile's rescale flags while the current PV
                    # is outstanding. The result stays live across the drain.
                    needs_rescale = gl.max((alpha != 1.0).to(gl.int32), 0)
                if OVERLAP:
                    if PRELOAD_BIAS:
                        flag_layout: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
                        rescale_flag = gl.full((1,), 0, gl.int32, flag_layout) + needs_rescale
                        tile_value, _, rescale_flag = warpgroup_mma_wait(
                            0, deps=(pending_value, vt, rescale_flag),
                        )
                        needs_rescale = gl.sum(rescale_flag, 0)
                    else:
                        tile_value, _ = warpgroup_mma_wait(0, deps=(pending_value, vt))
                mbarrier.arrive(v_free.index(slot))
                if TRAIN and not BASE2:
                    acc += tile_value * gl.convert_layout(beta, value_rows)[:, None]
                else:
                    acc = tile_value
                p = gl.convert_layout(p_float.to(gl.bfloat16), left)
                beta = next_beta
                if PRELOAD_BIAS:
                    # Each consumer owns a full value tile. Only bypass the
                    # exact FP32 multiplication when every row has alpha == 1.
                    if needs_rescale != 0:
                        acc = acc * gl.convert_layout(alpha, value_rows)[:, None]
                else:
                    acc = acc * gl.convert_layout(alpha, value_rows)[:, None]
            else:
                mbarrier.wait(v_ready.index(slot), tile // 2 % 2)
                tile_value = warpgroup_mma(p, vt, value_zero if TRAIN and not BASE2 else acc, precision="tf32x3")
                if TRAIN and not BASE2:
                    acc += tile_value * gl.convert_layout(beta, value_rows)[:, None]
                else:
                    acc = tile_value
                mbarrier.arrive(v_free.index(slot))

    if LOCAL_SUM:
        total = gl.convert_layout(gl.sum(total, 1), score_rows)
    live = (maximum > neginf) & (total > 0) & (query_decay > neginf)
    inv = gl.div_rn(1.0, gl.maximum(total, 1.e-12))
    invalid_query = (query_decay != query_decay) | (query_decay == float("inf"))
    invalid = (maximum != maximum) | (total != total) | (maximum == float("inf")) | ((end > 0) & invalid_query)
    if TRAIN and BASE2:
        absolute_max = gl.fma(maximum, scale * 0.69314718056 if UNSCALED else 0.69314718056, query_decay - origin)
        invalid |= (end > 0) & ((absolute_max != absolute_max) | (absolute_max == float("inf")))
    if OUT_DESC is not None:
        full_output_tile = begin + BQ <= T
    else:
        full_output_tile: gl.constexpr = False
    if full_output_tile:
        value_cols: gl.constexpr = gl.SliceLayout(0, value_layout)
        out_feature = gl.arange(0, DIM, layout=value_cols)
        normalized = acc * gl.convert_layout(inv, value_rows)[:, None]
        normalized = gl.where(gl.convert_layout(live, value_rows)[:, None], normalized, 0.)
        mma_first_v = gl.load(VALUE + (batch_offset * TK * HK + hk) * DIM + out_feature,
                          max_end > 0, 0.).to(gl.float32)
        normalized = gl.where(gl.convert_layout(end == 1, value_rows)[:, None], mma_first_v[None, :], normalized)
        normalized = gl.where(gl.convert_layout(invalid, value_rows)[:, None], float("nan"), normalized)
        q.reshape((BQ, DIM)).store(normalized.to(gl.bfloat16))
        fence_async_shared()
        tma.async_store(OUT_DESC, [b, begin, hq * DIM], q)
        if TRAIN:
            y = gl.convert_layout(normalized, load_layout)
            feature = gl.arange(0, DIM, layout=load_cols)
            dest_row = begin + gl.arange(0, BQ, layout=load_rows)
            out_row = (batch_offset * T + dest_row) * HQ + hq
            dest = out_row[:, None] * DIM + feature[None, :]
    else:
        y = gl.convert_layout(acc, load_layout) * gl.convert_layout(inv, load_rows)[:, None]
        y = gl.where(gl.convert_layout(live, load_rows)[:, None], y, 0.)
        feature = gl.arange(0, DIM, layout=load_cols)
        first_v = gl.load(VALUE + (batch_offset * TK * HK + hk)*DIM + feature,
                          max_end > 0, 0.).to(gl.float32)
        y = gl.where(gl.convert_layout(end == 1, load_rows)[:, None], first_v[None, :], y)
        y = gl.where(gl.convert_layout(invalid, load_rows)[:, None], float("nan"), y)
        dest_row = begin + gl.arange(0, BQ, layout=load_rows)
        out_row = (batch_offset*T + dest_row)*HQ + hq
        dest = out_row[:, None]*DIM + feature[None, :]
        gl.store(OUT + dest, y, dest_row[:, None] < T)
    stat = (batch_offset*T + row)*HQ + hq
    if TRAIN:
        if BASE2:
            mass = gl.where(live, gl.fma(gl.log2(total), 0.69314718056, absolute_max), neginf)
            gl.store(ROW_MAX + stat, gl.where(live, absolute_max, neginf), row < T)
        else:
            mass = gl.where(live, maximum + gl.log2(total) * 0.69314718056, neginf)
            gl.store(ROW_MAX + stat, gl.where(live, maximum, neginf), row < T)
        gl.store(INV_SUM + stat, gl.where(live, inv, 0.), row < T)
        gl.store(MEAN + dest, y, dest_row[:, None] < T)
    else:
        absolute_max = gl.fma(maximum, scale * 0.69314718056 if UNSCALED else 0.69314718056, query_decay - origin)
        mass = gl.where(live, absolute_max + gl.log2(total) * 0.69314718056, neginf)
    gl.store(LOG + stat, gl.where(invalid, float("nan"), mass), row < T)
    if full_output_tile:
        tma.store_wait(0, read_only=False)


@triton.jit(do_not_specialize=["TQ", "TLOG", "QB", "CB", "PLB"])
def _packed_decay_prefixes(
    Q, ROW_END, QUERY_DECAY, PACKED_LOG, POS, DECAY_BOUNDS, PREFIXES,
    TQ, TLOG, TK, QB, CB, PLB, HQ: tl.constexpr, HK: tl.constexpr, HL: tl.constexpr,
    COUNTS: tl.constexpr, QT: tl.constexpr, QH: tl.constexpr, QD: tl.constexpr,
    CT: tl.constexpr, CH: tl.constexpr, PLT: tl.constexpr, PLH: tl.constexpr,
    PB: tl.constexpr, PH: tl.constexpr, scale, BQ: tl.constexpr, BLOCK_K: tl.constexpr, SHARE: tl.constexpr, DIM: tl.constexpr,
):
    block = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    head = bh * (2 if SHARE else 1)
    b, hq = head // HQ, head % HQ
    kh = hq // (HQ // HK)
    lh = kh if HL == HK else hq
    ch = kh if COUNTS == HK else hq
    rows = block.to(tl.int64) * BQ + tl.arange(0, BQ)
    row_end = tl.load(ROW_END + (b * TQ + rows) * COUNTS + ch, rows < TQ, 0)
    scaling_f32 = scale.to(tl.float32)
    first_key = 0
    min_end = tl.min(tl.where(rows < TQ, row_end, TK), 0)
    bounds_ptr = DECAY_BOUNDS + 2 * (b * HL + lh)
    bound = tl.load(bounds_ptr)
    margin = tl.load(bounds_ptr + 1)
    if (min_end > BLOCK_K) & (bound < float("inf")):
        kb = PACKED_LOG + b.to(tl.int64) * PLB + lh * PLH
        anchor_decay = tl.load(kb + (min_end - 1) * PLT)
        first_decay = tl.load(kb + (BLOCK_K - 1) * PLT)
        if first_decay - anchor_decay > margin:
            features = tl.arange(0, DIM)
            q_block = tl.load(Q + b * QB + hq * QH + rows[:, None] * QT + features[None, :] * QD,
                              (rows < TQ)[:, None], 0.)
            qabs = tl.abs(q_block.to(tl.float32))
            if SHARE:
                next_head = tl.load(Q + b * QB + (hq + 1) * QH + rows[:, None] * QT + features[None, :] * QD,
                                    (rows < TQ)[:, None], 0.)
                next_abs = tl.abs(next_head.to(tl.float32))
                qabs = tl.where(
                    (qabs <= MAX_ABS_COMPONENT) & (next_abs <= MAX_ABS_COMPONENT),
                    tl.maximum(qabs, next_abs), float("inf"),
                )
            qnorm = tl.sqrt(tl.max(tl.sum(tl.where(qabs <= MAX_ABS_COMPONENT, qabs * qabs, float("inf")), 1), 0))
            spread = FORWARD_SPREAD_FACTOR * tl.abs(scaling_f32) * qnorm * bound
            offset = tl.load(POS + b * PB + hq * PH).to(tl.int64)
            query_pos = rows.to(tl.int64) + offset
            log_cum_t = tl.load(QUERY_DECAY + b * CB + query_pos * CT + lh * CH,
                                (rows < TQ) & (query_pos < TLOG), 0.)
            safe_q = tl.min((tl.abs(log_cum_t) < MAX_ABS_LOG_SCORE).to(tl.int32), 0) != 0
            # This anchor is visible to every row in the query tile.
            required = margin + spread
            if safe_q & (first_decay - anchor_decay > required):
                lower = 1
                upper = tl.cdiv(min_end, BLOCK_K)
                while lower + 1 < upper:
                    stride = tl.cdiv(upper - lower, 16)
                    middle = lower + stride * (1 + tl.arange(0, 16))
                    boundary = tl.load(kb + (middle * BLOCK_K - 1) * PLT,
                                       middle < upper, anchor_decay)
                    certified = (middle < upper) & (boundary - anchor_decay > required)
                    lower = tl.max(tl.where(certified, middle, lower), 0)
                    upper = tl.minimum(upper, lower + stride)
                first_key = lower * BLOCK_K
    metadata = PREFIXES + 3 * (bh * tl.num_programs(0) + block)
    tl.store(metadata, first_key)
    tl.store(metadata + 1, min_end)
    tl.store(metadata + 2, tl.max(row_end, 0))



@gluon.jit(do_not_specialize=["T"])
def packed_decay_forward(QDESC, KDESC, VDESC, QUERY, BOUNDS, PREFIXES, VALUE, ROW_END, VALID, OUT, OUT_DESC, LOG, ROW_MAX, INV_SUM, MEAN, DECAY, KEY_DECAY, POS,
                         TLOG, HL: gl.constexpr, DS: gl.constexpr, KS: gl.constexpr, PS: gl.constexpr,
                        T, TK, scale, HQ: gl.constexpr, HK: gl.constexpr, COUNTS: gl.constexpr,
                        BQ: gl.constexpr, BK: gl.constexpr, DIM: gl.constexpr, NW: gl.constexpr,
                        VB: gl.constexpr, VH: gl.constexpr, OVERLAP: gl.constexpr, SHARE_KV: gl.constexpr, REVERSE_INTERLEAVED: gl.constexpr, UNSCALED: gl.constexpr, GROUP_KV: gl.constexpr, SKIP_COMPACT_LIVE: gl.constexpr, MIN_LIVE_KEYS: gl.constexpr):
    TILE_Q: gl.constexpr = BQ // 2 if SHARE_KV else BQ
    if REVERSE_INTERLEAVED:
        query_blocks = gl.num_programs(1)
        query_block = query_blocks - 1 - gl.program_id(1)
        head_block = gl.program_id(0)
    else:
        query_blocks = gl.num_programs(0)
        query_block = gl.program_id(0)
        head_block = gl.program_id(1)
    if GROUP_KV:
        GROUP: gl.constexpr = HQ // HK
        pair_query_blocks = gl.cdiv(T, BQ // 2)
        pair_programs = (GROUP // 2) * pair_query_blocks
        paired = query_block < pair_programs
        if paired:
            panel = 2 * (query_block % (GROUP // 2))
            begin = (query_block // (GROUP // 2)) * (BQ // 2)
        else:
            panel = GROUP - 1
            begin = (query_block - pair_programs) * BQ
        tile_rows = gl.where(paired, BQ // 2, BQ)
        b = head_block // HK
        hk = head_block % HK
        hq = hk * GROUP + panel
    else:
        h = head_block * (2 if SHARE_KV else 1)
        begin = query_block * TILE_Q
        paired = SHARE_KV
        b = h // HQ
        hq = h % HQ
        hk = hq // (HQ // HK)
    if SKIP_COMPACT_LIVE or MIN_LIVE_KEYS > 0:
        valid_count = gl.load(VALID + b.to(gl.int64) * VB + hk * VH)
        if valid_count < (256 if SKIP_COMPACT_LIVE else MIN_LIVE_KEYS):
            return
    batch_offset = b.to(gl.int64)
    ch = hk if COUNTS == HK else hq
    lh = hk if HL == HK else hq

    row_layout: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    rows = begin + gl.arange(0, TILE_Q, layout=row_layout)
    first_key = 0
    if GROUP_KV:
        # Shared positions and counts make visibility monotonic for both heads.
        row_end = ROW_END + (batch_offset * T) * COUNTS + ch
        least_visible = gl.load(row_end + begin * COUNTS)
        last_row = gl.minimum(begin + tile_rows - 1, T - 1)
        max_visible = gl.load(row_end + last_row * COUNTS)
    elif PREFIXES is not None:
        metadata = PREFIXES + 3 * (head_block * query_blocks + query_block)
        first_key = gl.load(metadata)
        least_visible = gl.load(metadata + 1)
        max_visible = gl.load(metadata + 2)
    elif DIM == 128 and ROW_MAX is not None and BOUNDS is None:
        # Causal counts are monotone for a fixed head and query offset.
        row_end = ROW_END + (batch_offset * T) * COUNTS + ch
        least_visible = gl.load(row_end + begin * COUNTS)
        last_row = gl.minimum(begin + TILE_Q - 1, T - 1)
        max_visible = gl.load(row_end + last_row * COUNTS)
    else:
        visible = gl.load(ROW_END + (batch_offset * T + rows) * COUNTS + ch, rows < T, 0)
        least_visible = gl.min(gl.where(rows < T, visible, TK), 0)
        max_visible = gl.max(visible, 0)
    if PREFIXES is None and BOUNDS is not None:
        if least_visible > BK:
            bounds_ptr = BOUNDS + 2 * (b * HL + lh)
            bound = gl.load(bounds_ptr)
            margin = gl.load(bounds_ptr + 1)
            packed_decay = KEY_DECAY + batch_offset * KS[0] + lh * KS[2]
            first_boundary = gl.load(packed_decay + (BK - 1) * KS[1])
            anchor = gl.load(packed_decay + (least_visible - 1) * KS[1])
            if (bound < float("inf")) & (first_boundary - anchor > margin):
                q_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [NW, 1], [1, 0])
                qr = begin + gl.arange(0, TILE_Q, layout=gl.SliceLayout(1, q_layout))
                qc = gl.arange(0, DIM, layout=gl.SliceLayout(0, q_layout))
                row_ptr = ((batch_offset * T + qr) * HQ + hq) * DIM
                qabs = gl.abs(gl.load(QUERY + row_ptr[:, None] + qc[None, :],
                                     qr[:, None] < T, 0.).to(gl.float32))
                if SHARE_KV:
                    next_q = gl.abs(gl.load(QUERY + (row_ptr[:, None] + DIM) + qc[None, :],
                                           qr[:, None] < T, 0.).to(gl.float32))
                    qabs = gl.where(
                        (qabs <= MAX_ABS_COMPONENT) & (next_q <= MAX_ABS_COMPONENT),
                        gl.maximum(qabs, next_q), float("inf"),
                    )
                qnorm = gl.sqrt(gl.max(gl.sum(gl.where(qabs <= MAX_ABS_COMPONENT, qabs * qabs, float("inf")), 1), 0))
                offset = gl.load(POS + b * PS[0] + hq * PS[1]).to(gl.int64)
                q_pos = rows + offset
                q_decay = gl.load(DECAY + batch_offset * DS[0] + q_pos * DS[1] + lh * DS[2],
                                  (rows < T) & (q_pos < TLOG), 0.)
                safe_q = gl.min((gl.abs(q_decay) < MAX_ABS_LOG_SCORE).to(gl.int32), 0) != 0
                spread = (FORWARD_SPREAD_FACTOR * 0.69314718056) * gl.abs(scale) * qnorm * bound
                required = margin + spread
                if safe_q & (first_boundary - anchor > required):
                    lower = 1
                    upper = gl.cdiv(least_visible, BK)
                    lane = 1 + gl.arange(0, 16, layout=row_layout)
                    while lower + 1 < upper:
                        stride = gl.cdiv(upper - lower, 16)
                        middle = lower + stride * lane
                        boundary = gl.load(packed_decay + (middle * BK - 1) * KS[1],
                                           middle < upper, anchor)
                        valid_boundary = (middle < upper) & (boundary - anchor > required)
                        lower = gl.max(gl.where(valid_boundary, middle, lower), 0)
                        upper = gl.minimum(upper, lower + stride)
                    first_key = lower * BK
    tiles = gl.cdiv(max_visible - first_key, BK)
    q = gl.allocate_shared_memory(gl.bfloat16, [2, 1, BQ // 2, DIM], TILE_LAYOUT)
    K_LEAD: gl.constexpr = DIM == 128 and ROW_MAX is None and UNSCALED and PREFIXES is None and OVERLAP
    K_STAGES: gl.constexpr = 2
    k = gl.allocate_shared_memory(gl.bfloat16, [K_STAGES, 1, BK, DIM], TILE_LAYOUT)
    v = gl.allocate_shared_memory(gl.bfloat16, [2, 1, BK, DIM], TILE_LAYOUT)
    decay_tiles = gl.allocate_shared_memory(gl.float32, [K_STAGES, BK], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    num_valid = gl.load(VALID + b * VB + hk * VH)
    qbar = mbarrier.allocate_mbarrier()
    PRODUCER_BIAS: gl.constexpr = UNSCALED and (ROW_MAX is None or (DIM == 128 and PREFIXES is None))
    k_ready = mbarrier.allocate_mbarrier(batch=K_STAGES)
    v_ready = mbarrier.allocate_mbarrier(batch=2)
    k_free = mbarrier.allocate_mbarrier(batch=K_STAGES)
    v_free = mbarrier.allocate_mbarrier(batch=2)
    v_tail = mbarrier.allocate_mbarrier()
    mbarrier.init(qbar, count=1)
    mbarrier.init(v_tail, count=1)
    # Each slot is reusable after both compute warpgroups have released it.
    for slot in gl.static_range(K_STAGES):
        mbarrier.init(k_ready.index(slot), count=2)
        mbarrier.init(k_free.index(slot), count=2)
    for slot in gl.static_range(2):
        mbarrier.init(v_ready.index(slot), count=1)
        mbarrier.init(v_free.index(slot), count=2)
    if GROUP_KV:
        next_begin = gl.where(paired, begin, begin + BQ // 2)
        next_head = hq + paired.to(hq.dtype)
    else:
        next_begin = begin if SHARE_KV else begin + BQ // 2
        next_head = hq + 1 if SHARE_KV else hq
    gl.warp_specialize(
        ((_compute, (VALUE, ROW_END, VALID, OUT, OUT_DESC, LOG, ROW_MAX, INV_SUM, MEAN, DECAY, KEY_DECAY, POS, TLOG,
                     HL, DS, KS, PS, T, TK, scale, HQ, HK, COUNTS, BQ // 2, BK, DIM, NW, VB, VH, OVERLAP, PREFIXES is not None, UNSCALED,
                     q.index(0), k, v, decay_tiles, qbar, k_ready, v_ready, k_free, v_free, tiles, first_key,
                     b, batch_offset, begin, begin, hq, hk, ch, lh, least_visible, max_visible, K_STAGES)),
         (_compute, (VALUE, ROW_END, VALID, OUT, OUT_DESC, LOG, ROW_MAX, INV_SUM, MEAN, DECAY, KEY_DECAY, POS, TLOG,
                     HL, DS, KS, PS, T, TK, scale, HQ, HK, COUNTS, BQ // 2, BK, DIM, NW, VB, VH, OVERLAP, PREFIXES is not None, UNSCALED,
                     q.index(1), k, v, decay_tiles, qbar, k_ready, v_ready, k_free, v_free, tiles, first_key,
                     b, batch_offset, next_begin, begin,
                     next_head, hk, ch, lh, least_visible, max_visible, K_STAGES)),
         (_load_tiles, (QDESC, KDESC, VDESC, q, k, v, decay_tiles, qbar, k_ready, v_ready, k_free, v_free,
                        v_tail, TK, b, begin, hq, hk, tiles, first_key, KEY_DECAY, batch_offset, lh, num_valid,
                        DECAY, POS, VALUE, T, TLOG, scale, DS, PS, KS, BQ // 2, BK, DIM, HK, paired, PRODUCER_BIAS, K_LEAD, K_STAGES))),
        worker_num_warps=[NW, 1], worker_num_regs=[224, 32],
    )
    mbarrier.invalidate(v_tail)
    mbarrier.invalidate(qbar)
    for slot in gl.static_range(K_STAGES):
        mbarrier.invalidate(k_ready.index(slot))
        mbarrier.invalidate(k_free.index(slot))
    for slot in gl.static_range(2):
        mbarrier.invalidate(v_ready.index(slot))
        mbarrier.invalidate(v_free.index(slot))


def launch(q, k, v, counts, valid, out, log, decay, key_decay, pos, scale, bq, bk, warps, overlap=True, decay_bounds=None, row_max=None, inv_sum=None, mean=None, skip_compact_live=False, min_live_keys=0):
    b, t, h, d = q.shape
    cap, hk = k.shape[1:3]
    q_desc = TensorDescriptor.from_tensor(q.view(b, t, h*d), [1, bq // 2, d], TILE_LAYOUT)
    k_desc = TensorDescriptor.from_tensor(k.view(b, cap, hk*d), [1, bk, d], TILE_LAYOUT)
    v_desc = TensorDescriptor.from_tensor(v.view(b, cap, hk*d), [1, bk, d], TILE_LAYOUT)
    position_stride = pos.stride(1) if pos.ndim == 2 and pos.shape[1] != 1 else 0
    share_kv = d == 64 and (h // hk) % 2 == 0 and counts.shape[-1] == hk and decay.shape[2] == hk and position_stride == 0
    grid = (triton.cdiv(t, bq // 2 if share_kv else bq), b * h // (2 if share_kv else 1))
    compute_warps = warps // 2
    prefixes = None
    if (d == 64 or row_max is not None) and decay_bounds is not None:
        prefixes = torch.empty((grid[1], grid[0], 3), device=q.device, dtype=torch.int32)
        qs, ds, ks = q.stride(), decay.stride(), key_decay.stride()
        _packed_decay_prefixes[grid](
            q, counts, decay, key_decay, pos, decay_bounds, prefixes,
            t, decay.shape[1], cap, qs[0], ds[0], ks[0],
            h, hk, decay.shape[-1], counts.shape[-1], *qs[1:],
            ds[1], ds[2], ks[1], ks[2], pos.stride(0), position_stride,
            scale, bq // 2 if share_kv else bq, bk, share_kv, d, num_warps=4,
        )
        decay_bounds = None
    reverse_interleaved = d == 64
    # Fused scaling pays off on runs with enough wide key tiles to amortize the setup.
    min_bias_tiles = 4 if row_max is None and decay_bounds is None and prefixes is None else 24
    compact_key_tile = d == 128 and bk == 64 and cap < 512 and row_max is None
    unscaled = (
        (d == 128 or (d == 64 and row_max is None and decay_bounds is None and prefixes is None))
        and (bk == 128 or compact_key_tile) and cap >= min_bias_tiles * bk and 0.03125 <= scale <= 1.0
    )
    group = h // hk
    group_kv = (
        d == 128 and group >= 2 and row_max is None and decay_bounds is None and prefixes is None
        and counts.shape[-1] == hk and decay.shape[2] == hk and position_stride == 0
    )
    if group_kv:
        query_blocks = (group // 2) * triton.cdiv(t, bq // 2) + (group % 2) * triton.cdiv(t, bq)
        attention_grid = (query_blocks, b * hk)
    else:
        attention_grid = grid[::-1] if reverse_interleaved else grid
    out_desc = None
    inference_tma = row_max is None and (unscaled or d == 64)
    training_tma = row_max is not None and mean is not None and d == 128
    if (inference_tma or training_tma) and out.dtype == torch.bfloat16 and out.is_contiguous():
        out_desc = TensorDescriptor.from_tensor(out.view(b, t, h*d), [1, bq // 2, d], TILE_LAYOUT)
    packed_decay_forward[attention_grid](
        q_desc, k_desc, v_desc, q, decay_bounds, prefixes, v, counts, valid, out, out_desc, log, row_max, inv_sum, mean, decay, key_decay, pos,
        decay.shape[1], decay.shape[2], decay.stride(), key_decay.stride(), (pos.stride(0), position_stride),
        t, cap, scale if row_max is not None and d == 64 else scale * 1.4426950216, h, hk, counts.shape[-1], bq, bk, d, compute_warps, *valid.stride(), overlap, share_kv, reverse_interleaved, unscaled, group_kv, skip_compact_live, min_live_keys, num_warps=compute_warps,
    )
