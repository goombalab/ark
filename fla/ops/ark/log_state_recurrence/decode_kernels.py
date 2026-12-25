"""Shared grouped decode contractions, tiled over query groups and values.

BF16/FP16 QK uses native tensor cores. BF16 probability/value products use an
exact three-term BF16 split of the FP32 probability on tensor cores with FP32
accumulation. The split preserves FP32 probabilities; reductions still round.
FP16/FP32 values use IEEE FP32 multiplication.
Fused recurrent update/readout uses IEEE products with FP32 accumulation and reuses
each updated state tile for its entire query group. No batch-selected algorithm.
"""
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .decode_coefficients import recurrent_decode_coefficients
from .retained_bounds import MAX_LOG_DECAY, MAX_QUERY_NORM, NORM_FLOOR


# Only apply small subtraction residuals as corrections to the log decay.
_MAX_DECAY_CORRECTION = tl.constexpr(2.0 ** -12)

# Below this probability, scale up by one FP32 significand width to keep
# low BF16 components from flushing to zero in the tensor-core product.
_SMALL_PROBABILITY_THRESHOLD = tl.constexpr(2.0 ** -100)
_SMALL_PROBABILITY_SCALE = tl.constexpr(2.0 ** 24)
_SMALL_PROBABILITY_INV_SCALE = tl.constexpr(2.0 ** -24)


@triton.jit
def _safe_mean_interpolation(dominant, other, probability):
    # Same-sign subtraction cannot overflow. Opposite signs use bounded
    # weighted terms; mask operands before evaluating either expression.
    same_sign = (dominant >= 0.) == (other >= 0.)
    difference = tl.where(same_sign, other, 0.) - tl.where(same_sign, dominant, 0.)
    interpolated = dominant + probability * difference
    weighted = tl.where(same_sign, 0., dominant) * (1. - probability) + tl.where(same_sign, 0., other) * probability
    return tl.where(same_sign, interpolated, weighted)


@triton.jit
def _bf16_truncate(x):
    # Keep the top eight significand bits exactly (no rounding), so the
    # three-term split below represents an FP32 value without residual.
    return (x.to(tl.int32, bitcast=True) & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _three_term_product(probability, value, TRANSPOSE: tl.constexpr):
    # Exact split: 8 + 8 + 8 significand bits cover the FP32 probability, and
    # individual normal-range BF16 products fit FP32; accumulation still rounds.
    # The caller scales exponent bands to avoid subnormal split components.
    hi = _bf16_truncate(probability)
    rem = probability - hi
    mid = _bf16_truncate(rem)
    lo = rem - mid
    if TRANSPOSE:
        return (tl.dot(value.T, hi.to(tl.bfloat16).T)
                + tl.dot(value.T, mid.to(tl.bfloat16).T)
                + tl.dot(value.T, lo.to(tl.bfloat16).T)).T
    return (tl.dot(hi.to(tl.bfloat16), value)
            + tl.dot(mid.to(tl.bfloat16), value)
            + tl.dot(lo.to(tl.bfloat16), value))


@triton.jit
def _grouped_retained_scan_key_tile(
    k_cache, b, hk, tt, dd, valid, s_k_cache_b, s_k_cache_t, s_k_cache_h, s_k_cache_d,
    K: tl.constexpr,
):
    return tl.load(
        k_cache + b*s_k_cache_b + tt[None, :]*s_k_cache_t + hk*s_k_cache_h + dd[:, None]*s_k_cache_d,
        valid[None, :] & (dd[:, None] < K), 0,
    )


@triton.jit
def _grouped_retained_scan_load_tile(
    v_cache, key_idx, logk_cache, gg, vv, tt, pos, max_pos, b, hk, end,
    s_v_cache_b, s_v_cache_t, s_v_cache_h, s_v_cache_d,
    s_key_idx_b, s_key_idx_t, s_key_idx_h, s_logk_cache_b, s_logk_cache_t, s_logk_cache_h,
    V: tl.constexpr, G_KV: tl.constexpr, CAUSAL_PREFIX: tl.constexpr = False,
):
    valid = tt < end
    if not CAUSAL_PREFIX:
        kp = tl.load(key_idx + b*s_key_idx_b + tt*s_key_idx_t + hk*s_key_idx_h, valid, -1).to(tl.int64)
        valid &= (kp >= 0) & (kp <= max_pos)
    vb = tl.load(
        v_cache + b*s_v_cache_b + tt[:, None]*s_v_cache_t + hk*s_v_cache_h + vv[None, :]*s_v_cache_d,
        valid[:, None] & (vv[None, :] < V), 0,
    ).to(tl.float32)
    lk = tl.load(logk_cache + b*s_logk_cache_b + tt*s_logk_cache_t + hk*s_logk_cache_h, valid, 0.).to(tl.float32)
    vm = (gg[:, None] < G_KV) & valid[None, :]
    if not CAUSAL_PREFIX:
        vm &= kp[None, :] <= pos[:, None]
    return vb, lk, vm, valid


@triton.jit
def _grouped_retained_scan_tile(
    logits, vb, lk, vm, lq, maxima, masses, acc, scale, VALUE_BF16: tl.constexpr, TRANSPOSE_PV: tl.constexpr = False,
    ORDER_DECAY_TERMS: tl.constexpr = False,
    INITIALIZE_SCAN_TILE: tl.constexpr = False,
    first_tile=False,
):
    logits = logits * scale
    if VALUE_BF16:
        decay = lq[:,None]-lk[None,:]
        # Recover the low bits lost when subtracting cumulative logs.
        # Each instruction rounds explicitly; reassociation would erase
        # the error-free subtraction residual.
        if ORDER_DECAY_TERMS:
            # FastTwoSum with the larger-magnitude signed operand first.
            query_first = tl.abs(lq[:, None]) >= tl.abs(lk[None, :])
            large_term = tl.where(query_first, lq[:, None], -lk[None, :])
            small_term = tl.where(query_first, -lk[None, :], lq[:, None])
            recovered = tl.inline_asm_elementwise(
                "sub.rn.f32 $0, $1, $2;", "=f,f,f", [decay, large_term],
                dtype=tl.float32, is_pure=True, pack=1,
            )
            decay_error = tl.inline_asm_elementwise(
                "sub.rn.f32 $0, $1, $2;", "=f,f,f", [small_term, recovered],
                dtype=tl.float32, is_pure=True, pack=1,
            )
        else:
            virtual_b = tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;", "=f,f,f", [lq[:,None], decay], dtype=tl.float32, is_pure=True, pack=1)
            reconstructed = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [decay, virtual_b], dtype=tl.float32, is_pure=True, pack=1)
            error_a = tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;", "=f,f,f", [lq[:,None], reconstructed], dtype=tl.float32, is_pure=True, pack=1)
            error_b = tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;", "=f,f,f", [virtual_b, lk[None,:]], dtype=tl.float32, is_pure=True, pack=1)
            decay_error = error_a + error_b
        decay_error = tl.where(vm & (tl.abs(decay_error) <= _MAX_DECAY_CORRECTION), decay_error, 0.)
        logits = tl.where(vm,logits+decay,-float('inf'))
    else:
        logits = tl.where(vm,logits+(lq[:,None]-lk[None,:]),-float("inf"))
    mc = tl.max(logits,1)
    mn = tl.maximum(maxima,mc)
    if INITIALIZE_SCAN_TILE and first_tile:
        # The first tile sees no prior mass. The new tile's rescaling is
        # exp(0) for finite maxima, and follows the generic path's neutral
        # and invalid behavior for empty and positive-infinite maxima.
        alpha = tl.full(mc.shape, 0., tl.float32)
        beta = tl.where(mc == float('inf'), float('nan'), (mc > -float('inf')).to(tl.float32))
    else:
        safe = tl.where(mn>-float('inf'),mn,0.)
        alpha = tl.where(maxima>-float('inf'),libdevice.exp(maxima-safe),0.)
        beta = tl.where(mc>-float('inf'),libdevice.exp(mc-safe),0.)
    p = tl.where(vm,libdevice.exp(logits-tl.where(mc>-float('inf'),mc,0.)[:,None]),0.)
    if VALUE_BF16:
        p = p * libdevice.exp(decay_error)
        # Tensor-core contraction with an exact three-term split of
        # the FP32 probability. Split the exponent range so tensor
        # cores never flush a component of a small probability that
        # multiplies a large finite V. Contract both bands on every tile.
        large = p >= _SMALL_PROBABILITY_THRESHOLD
        p_large = tl.where(large, p, 0.)
        p_small = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f",
            args=[tl.where(large, 0., p), _SMALL_PROBABILITY_SCALE],
            dtype=tl.float32, is_pure=True, pack=1)
        vb16 = vb.to(tl.bfloat16)
        product = _three_term_product(p_large, vb16, TRANSPOSE_PV)
        product = product + _three_term_product(p_small, vb16, TRANSPOSE_PV) * _SMALL_PROBABILITY_INV_SCALE
    else:
        product = tl.dot(p, vb, input_precision="ieee")
    acc = acc*alpha[:,None] + product*beta[:,None]
    masses = masses*alpha+tl.sum(p,1)*beta
    maxima = mn
    return maxima, masses, acc


@triton.jit(do_not_specialize=[
    "B", "T_LOGF", "T_K", "s_k_cache_b", "s_v_cache_b", "s_key_idx_b", "s_log_cum_b",
    "s_logk_cache_b", "s_key_idx_h", "s_log_cum_h", "s_logk_cache_h",
])
def _grouped_retained_scan(
    q_attn,     # [B, HQ, K]
    k_cache,    # [B, T_K, HK, K]
    v_cache,    # [B, T_K, HK, V]
    key_idx,    # [B, T_K, HK]
    q_pos_start,# [B, HQ]
    log_cum,    # [B, T_LOGF, HK]
    logk_cache, # [B, T_K, HK] fp32
    split_counts,
    n_valid,    # [B, HK] or None
    m_part,     # [SPLITS, B*HQ, NV] fp32
    l_part,     # [SPLITS, B*HQ, NV] fp32
    acc_part,   # [SPLITS, B*HQ, NV, BV] fp32
    s_q_attn_b, s_q_attn_h, s_q_attn_d,
    s_k_cache_b, s_k_cache_t, s_k_cache_h, s_k_cache_d,
    s_v_cache_b, s_v_cache_t, s_v_cache_h, s_v_cache_d,
    s_key_idx_b, s_key_idx_t, s_key_idx_h,
    s_q_pos_start_b, s_q_pos_start_h: tl.constexpr,
    s_log_cum_b, s_log_cum_t, s_log_cum_h,
    s_logk_cache_b, s_logk_cache_t, s_logk_cache_h,
    s_n_valid_b, s_n_valid_h,
    s_m_part_s, s_m_part_bhq, s_m_part_nv,
    s_l_part_s, s_l_part_bhq, s_l_part_nv,
    s_acc_part_s, s_acc_part_bhq, s_acc_part_nv, s_acc_part_v,
    scale,
    B,
    T_LOGF,
    H: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    H_META: tl.constexpr,
    H_POS: tl.constexpr,
    G_KV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BLOCK_TK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLITS: tl.constexpr,
    T_K,
    USE_N_VALID: tl.constexpr,
    PIPELINE_STAGES: tl.constexpr = None,
    ADAPTIVE: tl.constexpr = True,
    CAP_PARTITIONS: tl.constexpr = False,
    LOG_STATE=None, LOG_SNAPSHOT=None, SNAPSHOT_LOG: tl.constexpr = False,
    KV_BATCH_SCALE: tl.constexpr = 1,
    K_DESC=None, V_DESC=None, NORM_BOUND=None, RECENT_TILES: tl.constexpr = 0,
    CAUSAL_PREFIX: tl.constexpr = False,
    SHARED_QUERY_DECAY: tl.constexpr = False,
    WHOLE_PARTITIONS: tl.constexpr = False, RELEASE_READOUT: tl.constexpr = False,
    WAIT_FOR_APPEND: tl.constexpr = False,
    RELEASE_AFTER_SETUP: tl.constexpr = False,
    # The certificate stores twice the maximum key norm, which already
    # covers both endpoints of a score difference. Leave rounding headroom.
    SCORE_SPAN_FACTOR: tl.constexpr = 1.25,
    RECENT_UNDERFLOW_MARGIN: tl.constexpr = 128.,
    TRANSPOSE_PV: tl.constexpr = False,
    ELIDE_NEUTRAL_PAYLOAD: tl.constexpr = False,
    ORDER_DECAY_TERMS: tl.constexpr = False,
    INITIALIZE_TMA_TAIL: tl.constexpr = False,
    OMIT_NEUTRAL_COMPACT_PARTITIONS: tl.constexpr = False,
    INDEX32: tl.constexpr = False,
    SCAN_WIDTH: tl.constexpr = 128,
    MERGE_TILE: tl.constexpr = 8,
):
    Index: tl.constexpr = tl.int32 if INDEX32 else tl.int64
    if RELEASE_READOUT and not WAIT_FOR_APPEND:
        tl.extra.cuda.gdc_wait()
        if not RELEASE_AFTER_SETUP:
            tl.extra.cuda.gdc_launch_dependents()
    s_k_cache_b = s_k_cache_b.to(Index) * KV_BATCH_SCALE
    s_v_cache_b = s_v_cache_b.to(Index) * KV_BATCH_SCALE
    scale = scale.to(tl.float32)
    if SNAPSHOT_LOG:
        # Snapshot shared log-mass input before the following recurrent launch.
        # Every scan CTA owns disjoint flattened entries; no extra launch and
        # no dependence on retained-history length or adaptive job assignment.
        pid = tl.program_id(0).to(Index) + tl.num_programs(0) * (
            tl.program_id(1).to(Index) + tl.num_programs(1) * tl.program_id(2).to(Index))
        grid = tl.num_programs(0) * tl.num_programs(1) * tl.num_programs(2)
        for start in range(pid * 128, B * H * K, grid * 128):
            i = start + tl.arange(0, 128)
            tl.store(LOG_SNAPSHOT + i, tl.load(LOG_STATE + i, i < B * H * K, 0.), i < B * H * K)
    DOT_PRECISION: tl.constexpr = "ieee" if q_attn.dtype.element_ty == tl.float32 else "tf32x3"
    Q: tl.constexpr = min(16, triton.next_power_of_2(G_KV))
    VV: tl.constexpr = min(SCAN_WIDTH, triton.next_power_of_2(max(16,V)))
    jobs: tl.constexpr = SPLITS
    b = tl.program_id(1).to(Index) // jobs
    job = tl.program_id(1).to(Index) % jobs
    if ADAPTIVE:
        if WAIT_FOR_APPEND:
            # Partition assignment itself reads the just-published counts.
            tl.extra.cuda.gdc_wait()
            if RELEASE_READOUT and not RELEASE_AFTER_SETUP:
                tl.extra.cuda.gdc_launch_dependents()
        hs = tl.arange(0, triton.next_power_of_2(HK))
        lengths = tl.full((triton.next_power_of_2(HK),), T_K, Index)
        if USE_N_VALID:
            lengths = tl.load(n_valid+b*s_n_valid_b+hs*s_n_valid_h, hs<HK, 0).to(Index)
        lengths = tl.where(hs<HK,tl.minimum(lengths,T_K),0)
        total = tl.maximum(tl.sum(lengths,0),1)
        counts = tl.where(hs<HK,1+(lengths*(SPLITS-HK))//total,0)
        remainder = SPLITS-tl.sum(counts,0)
        counts = counts+((hs<remainder)&(hs<HK)).to(Index)
        counts = tl.where(tl.sum(lengths,0)==0,tl.where(hs<HK,SPLITS//HK,0),counts)
        active_jobs = SPLITS
        if CAP_PARTITIONS:
            # One neutral partial still represents an empty head. Avoid more
            # partitions than useful token tiles; merge reads only these counts.
            counts = tl.minimum(counts, tl.maximum(1, tl.cdiv(lengths, BLOCK_TK)))
            active_jobs = tl.sum(counts,0)
        ends = tl.cumsum(counts,0)
        hk = tl.sum((ends<=job).to(tl.int32),0).to(Index)
        begin = tl.sum(tl.where(hs<hk,counts,0),0)
        sp = job-begin
        count = tl.sum(tl.where(hs==hk,counts,0),0)
    else:
        active_jobs = SPLITS
        count = SPLITS//HK
        hk = job//count
        sp = job%count
    query_tile = tl.program_id(2).to(Index)
    if ADAPTIVE and job < active_jobs and sp == 0 and query_tile == 0 and tl.program_id(0) == 0:
        tl.store(split_counts+b*HK+hk,count)
    if job < active_jobs:
        gg = query_tile * Q + tl.arange(0,Q)
        hh = hk*G_KV+gg
        dd = tl.arange(0,BLOCK_D).to(Index)
        vv = tl.program_id(0).to(Index) * VV + tl.arange(0,VV).to(Index)
        DK: tl.constexpr = min(16, BLOCK_D) if q_attn.dtype.element_ty == tl.float32 and BLOCK_D > 32 else BLOCK_D
        if DK == BLOCK_D:
            q = tl.load(q_attn+b*s_q_attn_b+hh[:,None]*s_q_attn_h+dd[None,:]*s_q_attn_d,(gg[:,None]<G_KV)&(dd[None,:]<K),0)
        if WAIT_FOR_APPEND and not ADAPTIVE:
            # Query projection precedes both launches. Cache metadata and
            # retained KV become visible only after the append completes.
            tl.extra.cuda.gdc_wait()
            if RELEASE_READOUT and not RELEASE_AFTER_SETUP:
                tl.extra.cuda.gdc_launch_dependents()
        n = T_K
        if USE_N_VALID:
            n = tl.load(n_valid+b*s_n_valid_b+hk*s_n_valid_h).to(Index)
        n = tl.minimum(n,T_K)
        if SHARED_QUERY_DECAY:
            position = tl.load(q_pos_start + b * s_q_pos_start_b).to(Index)
            decay = tl.load(
                log_cum + b * s_log_cum_b + position * s_log_cum_t + hk * s_log_cum_h,
                (position >= 0) & (position < T_LOGF), 0.,
            ).to(tl.float32)
            pos = tl.broadcast_to(position, (Q,))
            max_pos = position
            lq = tl.broadcast_to(decay, (Q,))
        else:
            # Vector addressing avoids spills in the deeper pipelined scan
            # and also supports position and decay metadata per query head.
            mh = hh // (HQ // H_META)
            ph = hh // (HQ // H_POS)
            pos = tl.load(q_pos_start+b*s_q_pos_start_b+ph*s_q_pos_start_h,gg<G_KV,-1).to(Index)
            max_pos = tl.max(pos,0)
            lq = tl.load(log_cum+b*s_log_cum_b+pos*s_log_cum_t+mh*s_log_cum_h,(gg<G_KV)&(pos>=0)&(pos<T_LOGF),0).to(tl.float32)
        first = tl.full((), 0, Index)
        if NORM_BOUND is not None and not WHOLE_PARTITIONS:
            # The owned cache certifies that earlier log decays are no
            # smaller and records an upper bound for every live key norm.
            bound = tl.load(NORM_BOUND + b * HK + hk)
            newest = tl.load(logk_cache + b*s_logk_cache_b + (n-1)*s_logk_cache_t + hk*s_logk_cache_h,
                             n > 0, 0.)
            query_norms = tl.sqrt(tl.sum(q.to(tl.float32) * q.to(tl.float32), 1))
            query_norm = tl.maximum(NORM_FLOOR, tl.max(query_norms, 0))
            score_span = SCORE_SPAN_FACTOR * tl.abs(scale) * query_norm * bound
            # Leave one FP32 exponential underflow gap per merge group,
            # plus the rescaling into a group's maximum.
            margin = RECENT_UNDERFLOW_MARGIN * (1 + tl.cdiv(count, MERGE_TILE))
            if RECENT_TILES:
                # Look at complete tile boundaries nearest the newest key.
                # The certificate still has to prove every omitted slot.
                tiles = tl.arange(0, RECENT_TILES).to(Index)
                boundary = ((n - 1) // BLOCK_TK - tiles) * BLOCK_TK
                slots = boundary - 1
                valid_sample = boundary > 0
            else:
                samples = tl.arange(0, 64).to(Index)
                slots = tl.minimum(samples * tl.cdiv(n, 64), tl.maximum(n - 1, 0))
                valid_sample = n > 0
            earlier = tl.load(logk_cache + b*s_logk_cache_b + slots*s_logk_cache_t + hk*s_logk_cache_h,
                              valid_sample, 0.)
            safe = (tl.max(tl.abs(lq), 0) < MAX_LOG_DECAY) & (tl.abs(newest) < MAX_LOG_DECAY)
            safe &= tl.min((query_norms < MAX_QUERY_NORM).to(tl.int32), 0) != 0
            dead = valid_sample & safe & ((earlier - newest) > margin + score_span)
            # Align down to keep complete tiles inside the live interval.
            first = tl.max(tl.where(dead, slots + 1, 0), 0) // BLOCK_TK * BLOCK_TK
        if BLOCK_TK >= 128:
            # Partition whole wide tiles: token-level cuts duplicate masked
            # tail contractions in every split. Narrow tiles retain finer
            # balancing, where this extra indexing did not repay its cost.
            token_tiles = tl.cdiv(n - first, BLOCK_TK)
            tiles_per_split = token_tiles // count
            extra = token_tiles - tiles_per_split * count
            start_tile = sp * tiles_per_split + tl.minimum(sp, extra)
            owned_tiles = tiles_per_split + (sp < extra).to(Index)
            start = first + start_tile * BLOCK_TK
            chunk = owned_tiles * BLOCK_TK
            end = tl.minimum(start + chunk, n)
        else:
            chunk = tl.cdiv(n,count)
            start = sp*chunk
            end = tl.minimum(start+chunk,n)
        if OMIT_NEUTRAL_COMPACT_PARTITIONS and NORM_BOUND is not None and not WHOLE_PARTITIONS:
            tl.static_assert(not ADAPTIVE and SPLITS // HK <= 8 and RECENT_TILES > 0)
            # These splits share one merge maximum, including the latest key.
            # Leave the compact window and all partition boundaries unchanged.
            last_in_split = tl.load(
                logk_cache + b*s_logk_cache_b + (end - 1)*s_logk_cache_t + hk*s_logk_cache_h,
                end > start, 0.,
            )
            omit = (end > start) & (end < n) & safe & (last_in_split - newest > 128. + score_span)
            end = tl.where(omit, start, end)
            chunk = tl.where(omit, 0, chunk)
        if NORM_BOUND is not None and WHOLE_PARTITIONS:
            # Keep the surviving partitions' tile boundaries and merge order.
            # An omitted partition writes the neutral max, mass and accumulator.
            bound = tl.load(NORM_BOUND + b * HK + hk)
            head_decay = logk_cache + b * s_logk_cache_b + hk * s_logk_cache_h
            newest = tl.load(head_decay + (n - 1) * s_logk_cache_t, n > 0, 0.)
            last_in_split = tl.load(head_decay + (end - 1) * s_logk_cache_t, end > start, 0.)
            query_norms = tl.sqrt(tl.sum(q.to(tl.float32) * q.to(tl.float32), 1))
            span = SCORE_SPAN_FACTOR * tl.abs(scale) * tl.maximum(NORM_FLOOR, tl.max(query_norms, 0)) * bound
            margin = 128. * (1 + tl.cdiv(count, MERGE_TILE))
            safe = (tl.max(tl.abs(lq), 0) < MAX_LOG_DECAY) & (tl.abs(newest) < MAX_LOG_DECAY)
            safe &= tl.min((query_norms < MAX_QUERY_NORM).to(tl.int32), 0) != 0
            omit = (end > start) & (end < n) & safe & (last_in_split - newest > margin + span)
            end = tl.where(omit, start, end)
            chunk = tl.where(omit, 0, chunk)
        maxima = tl.full((Q,),-float('inf'),tl.float32)
        masses = tl.zeros((Q,),tl.float32)
        acc = tl.zeros((Q,VV),tl.float32)
        if K_DESC is not None:
            # Every live slot in Ark's own packed cache is causal for the
            # current shared query position. Pipeline the complete tiles and
            # keep the masked tail outside the descriptor load loop.
            full_tiles = tl.maximum(end - start, 0) // BLOCK_TK
            if RELEASE_AFTER_SETUP:
                # Let the scan settle its cutoff and splits before sharing SMs with readout.
                tl.extra.cuda.gdc_launch_dependents()
            for tile in tl.range(full_tiles, num_stages=PIPELINE_STAGES):
                tile_start = start + tile * BLOCK_TK
                tt = tile_start + tl.arange(0, BLOCK_TK).to(Index)
                kb = K_DESC.load(
                    [b.to(tl.int32), tile_start.to(tl.int32), hk.to(tl.int32) * K],
                ).reshape(BLOCK_TK, K).T
                vb = V_DESC.load(
                    [b.to(tl.int32), tile_start.to(tl.int32), hk.to(tl.int32) * V + tl.program_id(0) * VV],
                ).reshape(BLOCK_TK, VV).to(tl.float32)
                lk = tl.load(logk_cache + b*s_logk_cache_b + tt*s_logk_cache_t + hk*s_logk_cache_h)
                vm = tl.broadcast_to(gg[:, None] < G_KV, (Q, BLOCK_TK))
                maxima, masses, acc = _grouped_retained_scan_tile(
                    tl.dot(q, kb), vb, lk, vm, lq, maxima, masses, acc, scale, True, TRANSPOSE_PV, ORDER_DECAY_TERMS,
                )

            tail_start = start + full_tiles * BLOCK_TK
            if tail_start < end:
                tt = tail_start + tl.arange(0, BLOCK_TK).to(Index)
                vb, lk, vm, valid = _grouped_retained_scan_load_tile(
                    v_cache, key_idx, logk_cache, gg, vv, tt, pos, max_pos, b, hk, end,
                    s_v_cache_b, s_v_cache_t, s_v_cache_h, s_v_cache_d,
                    s_key_idx_b, s_key_idx_t, s_key_idx_h, s_logk_cache_b, s_logk_cache_t, s_logk_cache_h,
                    V, G_KV, CAUSAL_PREFIX,
                )
                kb = _grouped_retained_scan_key_tile(
                    k_cache, b, hk, tt, dd, valid, s_k_cache_b, s_k_cache_t, s_k_cache_h, s_k_cache_d, K,
                )
                maxima, masses, acc = _grouped_retained_scan_tile(
                    tl.dot(q, kb), vb, lk, vm, lq, maxima, masses, acc, scale, True, TRANSPOSE_PV, ORDER_DECAY_TERMS, INITIALIZE_TMA_TAIL, full_tiles == 0,
                )
        elif PIPELINE_STAGES is None or start < end:
            if RELEASE_AFTER_SETUP:
                tl.extra.cuda.gdc_launch_dependents()
            for off in tl.range(tl.cdiv(chunk,BLOCK_TK), num_stages=PIPELINE_STAGES):
                tt = start+off*BLOCK_TK+tl.arange(0,BLOCK_TK).to(Index)
                valid = tt < end
                if not CAUSAL_PREFIX:
                    kp = tl.load(key_idx+b*s_key_idx_b+tt*s_key_idx_t+hk*s_key_idx_h,valid,-1).to(Index)
                    valid &= (kp >= 0) & (kp <= max_pos)
                if DK == BLOCK_D:
                    kb = _grouped_retained_scan_key_tile(
                        k_cache, b, hk, tt, dd, valid, s_k_cache_b, s_k_cache_t, s_k_cache_h, s_k_cache_d, K,
                    )
                vb = tl.load(v_cache+b*s_v_cache_b+tt[:,None]*s_v_cache_t+hk*s_v_cache_h+vv[None,:]*s_v_cache_d,valid[:,None]&(vv[None,:]<V),0).to(tl.float32)
                lk = tl.load(logk_cache+b*s_logk_cache_b+tt*s_logk_cache_t+hk*s_logk_cache_h,valid,0).to(tl.float32)
                vm = (gg[:, None] < G_KV) & valid[None, :]
                if not CAUSAL_PREFIX:
                    vm &= kp[None, :] <= pos[:, None]
                # Short FP32 K contractions bound reduction error. Preserve the
                # partial-sum rounding: dot-add folding recreates the long chain.
                logits = tl.zeros((Q, BLOCK_TK), tl.float32)
                for dk in tl.static_range(triton.cdiv(K, DK)):
                    di = dk * DK + tl.arange(0, DK)
                    if DK == BLOCK_D:
                        qp, kp_dot = q, kb
                    else:
                        qp = tl.load(q_attn+b*s_q_attn_b+hh[:,None]*s_q_attn_h+di[None,:]*s_q_attn_d, (gg[:,None]<G_KV)&(di[None,:]<K), 0)
                        kp_dot = _grouped_retained_scan_key_tile(
                            k_cache, b, hk, tt, di, valid, s_k_cache_b, s_k_cache_t, s_k_cache_h, s_k_cache_d, K,
                        )
                    if qp.dtype != kp_dot.dtype:
                        partial_logits = tl.dot(qp.to(tl.float32), kp_dot.to(tl.float32), input_precision=DOT_PRECISION)
                    else:
                        partial_logits = tl.dot(qp, kp_dot, input_precision=DOT_PRECISION)
                    if BLOCK_D == DK:
                        logits = partial_logits
                    else:
                        logits = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[logits,partial_logits], dtype=tl.float32, is_pure=True, pack=1)
                maxima, masses, acc = _grouped_retained_scan_tile(
                    logits, vb, lk, vm, lq, maxima, masses, acc, scale, v_cache.dtype.element_ty == tl.bfloat16, TRANSPOSE_PV, ORDER_DECAY_TERMS,
                )
        bhq = b*HQ+hh
        vi = vv//BV
        vo = vv%BV
        tl.store(m_part+sp*s_m_part_s+bhq[:,None]*s_m_part_bhq+vi[None,:]*s_m_part_nv,maxima[:,None],(gg[:,None]<G_KV)&(vv[None,:]<V)&(vo[None,:]==0))
        tl.store(l_part+sp*s_l_part_s+bhq[:,None]*s_l_part_bhq+vi[None,:]*s_l_part_nv,masses[:,None],(gg[:,None]<G_KV)&(vv[None,:]<V)&(vo[None,:]==0))
        value_mask = (gg[:, None] < G_KV) & (vv[None, :] < V)
        if ELIDE_NEUTRAL_PAYLOAD:
            value_mask &= end > start
        tl.store(acc_part+sp*s_acc_part_s+bhq[:,None]*s_acc_part_bhq+vi[None,:]*s_acc_part_nv+vo[None,:]*s_acc_part_v,acc,value_mask)



@triton.jit(do_not_specialize=["SPLITS"])
def _grouped_recurrent_update_readout(
    q_log,                 # [B,HQ,K]
    k_log,                 # [B,H,K]
    v_new,                 # [B,H,V]
    linear_route,          # [B,H]
    gate,                  # [B,H]
    state_mean,            # [B,H,K,V] BF16 or FP32 state
    state_log,             # [B,H,K] BF16 or FP32 log mass
    m_part,                # [SPLITS,B*HQ,NV] fp32
    l_part,                # [SPLITS,B*HQ,NV] fp32
    acc_part,              # [SPLITS,B*HQ,NV,BV] fp32
    output,                # [B,HQ,V]
    final_mean,            # [B,H,K,V] BF16 or FP32 state
    final_log,             # [B,H,K] BF16 or FP32 log mass
    s_q_log_b, s_q_log_h, s_q_log_k,
    s_k_log_b, s_k_log_h, s_k_log_k,
    s_v_b, s_v_h, s_v_v,
    s_route_b, s_route_h,
    s_gate_b, s_gate_h,
    s_state_mean_b, s_state_mean_h, s_state_mean_k, s_state_mean_v,
    s_state_log_b, s_state_log_h, s_state_log_k,
    s_m_part_s, s_m_part_bhq, s_m_part_nv,
    s_l_part_s, s_l_part_bhq, s_l_part_nv,
    s_acc_part_s, s_acc_part_bhq, s_acc_part_nv, s_acc_part_v,
    s_output_b, s_output_h, s_output_v,
    s_final_mean_b, s_final_mean_h, s_final_mean_k, s_final_mean_v,
    s_final_log_b, s_final_log_h, s_final_log_k,
    log_linear_scale,
    H: tl.constexpr,
    HQ: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    G: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPLITS,
    split_counts, HK: tl.constexpr, ADAPTIVE: tl.constexpr, MERGE_TILE: tl.constexpr,
    INPLACE: tl.constexpr = False, WAIT_FOR_SCAN: tl.constexpr = False,
    ELIDE_NEUTRAL_PAYLOAD: tl.constexpr = False,
    RELEASE_PROJECTION: tl.constexpr = False,
    INITIALIZE_FROM_FIRST: tl.constexpr = False,
    SHARE_BLEND_STATISTICS: tl.constexpr = False,
    COEFF_PROB=None, COEFF_FLAGS=None,
    SINGLE_MERGE_GROUP: tl.constexpr = False,
):
    if RELEASE_PROJECTION:
        tl.extra.cuda.gdc_launch_dependents()
    pid_v = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    b = bh // H
    h = bh % H
    o_v = pid_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    route = tl.load(
        linear_route + b * s_route_b + h * s_route_h
    ).to(tl.int1)
    gate_value = tl.load(
        gate + b * s_gate_b + h * s_gate_h
    ).to(tl.float32)
    v_value = tl.load(
        v_new + b * s_v_b + h * s_v_h + o_v * s_v_v,
        mask=m_v,
        other=0.0,
    ).to(tl.float32)

    Q: tl.constexpr = triton.next_power_of_2(G)
    oq = tl.arange(0, Q)
    maxes = tl.full((Q,), -float("inf"), tl.float32)
    masses = tl.zeros((Q,), tl.float32)
    accumulators = tl.zeros((Q, BV), tl.float32)
    # Evaluate log coefficients in a one-dimensional layout before broadcasting
    # into the mean/readout tile. This avoids repeating libdevice math in the
    # value lanes. Bound the live coefficient vector independently of K.
    LOG_BLOCK: tl.constexpr = min(128, triton.next_power_of_2(K))
    for log_block in range(tl.cdiv(K, LOG_BLOCK)):
        all_k = log_block * LOG_BLOCK + tl.arange(0, LOG_BLOCK)
        valid_k = all_k < K
        if COEFF_PROB is not None:
            coeff_offset = (b * H + h) * K + all_k
            probability_all = tl.load(COEFF_PROB + coeff_offset, valid_k, 0.)
            flags = tl.load(COEFF_FLAGS + coeff_offset, valid_k, 0)
            both_all = (flags & 1) != 0
            dominant_all = (flags & 2) != 0
            updated_log_all = tl.load(state_log + b*s_state_log_b + h*s_state_log_h + all_k*s_state_log_k,
                                      valid_k, other=-float("inf")).to(tl.float32)
        else:
            old_log_all = tl.load(state_log + b*s_state_log_b + h*s_state_log_h + all_k*s_state_log_k,
                                  valid_k, other=-float("inf")).to(tl.float32)
            key_log_all = tl.load(k_log + b*s_k_log_b + h*s_k_log_h + all_k*s_k_log_k,
                                  valid_k, other=-float("inf")).to(tl.float32)
            probability_all, both_all, dominant_all, updated_log_all = recurrent_decode_coefficients(
                old_log_all, key_log_all, gate_value, route, valid_k,
            )
        for block_k in range(tl.cdiv(LOG_BLOCK, BK)):
            o_k = log_block * LOG_BLOCK + block_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_kv = m_k[:,None] & m_v[None,:]
            old_mean = tl.load(
                state_mean
                + b * s_state_mean_b
                + h * s_state_mean_h
                + o_k[:, None] * s_state_mean_k
                + o_v[None, :] * s_state_mean_v,
                mask=m_kv,
                other=0.0,
            ).to(tl.float32)
            gather_k = tl.minimum(block_k * BK + tl.arange(0, BK), LOG_BLOCK-1)
            small_probability = tl.gather(probability_all, gather_k, 0)
            both_present = tl.gather(both_all, gather_k, 0) & m_k
            old_is_dominant = tl.gather(dominant_all, gather_k, 0)
            updated_log = tl.gather(updated_log_all, gather_k, 0)
            dominant_mean = tl.where(
                old_is_dominant[:, None], old_mean, v_value[None, :]
            )
            other_is_old = old_is_dominant ^ both_present
            other_mean = tl.where(other_is_old[:, None], old_mean, v_value[None, :])
            # Choose the sole present branch before mixing. Neutralize
            # unused operands so absent/retained inputs cannot poison the mean.
            weight = small_probability[:, None]
            updated_mean = dominant_mean * (1.0 - weight) + other_mean * weight
            state_present = (
                (updated_log > -float("inf"))
                & (updated_log < float("inf"))
            )
            updated_mean = tl.where(state_present[:, None], updated_mean, 0.0)

            # Retained-only rows keep their existing mean unless decay makes
            # the state absent (reset/overflow), which must store canonical zero.
            write_mean = m_kv
            if INPLACE:
                # For ordinary nonpositive decay, retained-only means are
                # unchanged (including already-absent canonical zero rows).
                # Below -2**102, adding decay near FP32's limit may overflow
                # log mass; keep those stores to canonicalize newly absent rows.
                write_mean = m_kv & (route | ~(gate_value > -(2. ** 102)) | ~(gate_value <= 0.))
            tl.store(final_mean + b*s_final_mean_b + h*s_final_mean_h
                     + o_k[:,None]*s_final_mean_k + o_v[None,:]*s_final_mean_v,
                     updated_mean, mask=write_mean)
            if pid_v == 0:
                tl.store(final_log + b*s_final_log_b + h*s_final_log_h + o_k*s_final_log_k,
                         updated_log,mask=m_k)
            mean = updated_mean
            ql = tl.load(q_log + b*s_q_log_b + (h*G+oq[:,None])*s_q_log_h + o_k[None,:]*s_q_log_k,
                         mask=(oq[:,None]<G)&m_k[None,:],other=-float("inf")).to(tl.float32)
            present = (oq[:,None]<G)&m_k[None,:] & (ql>-float("inf")) & (ql<float("inf")) & state_present[None,:]
            leaf = tl.where(present,updated_log[None,:]+ql+tl.full((), log_linear_scale, tl.float32),-float("inf"))
            bm = tl.max(leaf,1)
            any_present = tl.max(present.to(tl.int32),1) != 0
            safe = tl.where(any_present,bm,0.)
            w = tl.where(present,libdevice.exp(leaf-safe[:,None]),0.)
            block_mass = tl.sum(w,1)
            block_acc = tl.dot(w, mean, input_precision="ieee")
            have = masses > 0.
            present = bm > -float("inf")
            nm = tl.maximum(tl.where(have,maxes,-float("inf")),tl.where(present,bm,-float("inf")))
            safe_nm = tl.where(have | present, nm, 0.)
            prev = tl.where(have,libdevice.exp(maxes-safe_nm),0.)
            curr = tl.where(present,libdevice.exp(bm-safe_nm),0.)
            masses = masses*prev + block_mass*curr
            accumulators = accumulators*prev[:,None] + block_acc*curr[:,None]
            maxes = nm
    if WAIT_FOR_SCAN:
        tl.extra.cuda.gdc_wait()
    # Merge all query rows together instead of extracting and reducing each row.
    hq = h * G + oq
    valid_query = oq < G
    pid_bhq = b * HQ + hq
    attention_max = tl.full((Q,), -float("inf"), tl.float32)
    attention_mass = tl.zeros((Q,), tl.float32)
    attention_acc = tl.zeros((Q, BV), tl.float32)
    attention_valid = tl.full((Q,), True, tl.int1)
    if ADAPTIVE:
        qcounts = tl.load(split_counts+b*HK+hq//(HQ//HK),valid_query,0)
        split_end = tl.max(qcounts,0)
    else:
        qcounts = tl.full((Q,),SPLITS,tl.int32)
        split_end = SPLITS
    # Small adaptive budgets usually give each head one partial. An eight-way
    # merge raises register pressure throughout this fused kernel even when its
    # extra lanes are masked. Stream these small budgets one partial at a time;
    # keep wider reductions for larger budgets and imbalanced long histories.
    if SINGLE_MERGE_GROUP:
        tl.static_assert(not ADAPTIVE)
    merge_end = MERGE_TILE if SINGLE_MERGE_GROUP else split_end
    for base in range(0, merge_end, MERGE_TILE):
        ss = base+tl.arange(0,MERGE_TILE)
        active = valid_query[None,:] & (ss[:,None]<qcounts[None,:])
        sm = tl.load(m_part+ss[:,None]*s_m_part_s+pid_bhq[None,:]*s_m_part_bhq+pid_v*s_m_part_nv,active,-float('inf'))
        sl = tl.load(l_part+ss[:,None]*s_l_part_s+pid_bhq[None,:]*s_l_part_bhq+pid_v*s_l_part_nv,active,0.)
        empty = (sm == -float('inf')) & (sl == 0.)
        present = (sm > -float('inf')) & (sm < float('inf')) & (sl > 0.) & (sl < float('inf'))
        load_value = active & present if ELIDE_NEUTRAL_PAYLOAD else active
        sa = tl.load(acc_part+ss[:,None,None]*s_acc_part_s+pid_bhq[None,:,None]*s_acc_part_bhq+pid_v*s_acc_part_nv+tl.arange(0,BV)[None,None,:]*s_acc_part_v,
                     load_value[:,:,None]&m_v[None,None,:],0.)
        attention_valid &= tl.min((empty|present).to(tl.int32),0)!=0
        group_max = tl.max(tl.where(present,sm,-float('inf')),0)
        if SHARE_BLEND_STATISTICS:
            group_present = group_max > -float('inf')
        else:
            group_present = tl.max(present.to(tl.int32),0)!=0
        group_safe = tl.where(group_present,group_max,0.)
        weights = tl.where(present,libdevice.exp(sm-group_safe[None,:]),0.)
        # Keep product rounding before the reduction. Contracting these into
        # lane-dependent FMAs can give replicated masses different low bits;
        # the subsequent shared-memory layout conversion then has conflicting
        # writers (reproduced by compute-sanitizer on the old implementation).
        mass_terms = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[sl, weights],
            dtype=tl.float32, is_pure=True, pack=1)
        group_mass = tl.sum(mass_terms,0)
        group_acc = tl.sum(sa*weights[:,:,None],0)
        if INITIALIZE_FROM_FIRST and base == 0:
            attention_mass = group_mass + 0.
            attention_acc = group_acc + 0.
            attention_max = group_max
        else:
            have = attention_mass > 0.
            nm = tl.maximum(tl.where(have,attention_max,-float('inf')),group_max)
            safe = tl.where(have|group_present,nm,0.)
            alpha = tl.where(have,libdevice.exp(attention_max-safe),0.)
            beta = tl.where(group_present,libdevice.exp(group_max-safe),0.)
            attention_mass = attention_mass*alpha+group_mass*beta
            attention_acc = attention_acc*alpha[:,None]+group_acc*beta[:,None]
            attention_max = nm
    has_attention = (attention_max > -float("inf")) & (attention_max < float("inf")) & (attention_mass > 0.) & (attention_mass < float("inf"))
    attention_valid &= has_attention | ((attention_max == -float("inf")) & (attention_mass == 0.))
    safe_attention = tl.where(has_attention,attention_mass,1.)
    attention_mean = tl.where(has_attention[:,None],attention_acc/safe_attention[:,None],0.)
    has_linear = (maxes > -float("inf")) & (maxes < float("inf")) & (masses > 0.) & (masses < float("inf"))
    safe_linear = tl.where(has_linear,masses,1.)
    linear_mean = tl.where(has_linear[:,None],accumulators/safe_linear[:,None],0.)
    both = has_attention & has_linear
    mx = tl.where(both,tl.maximum(maxes,attention_max),0.)
    if SHARE_BLEND_STATISTICS:
        # One branch already has the shared maximum, so its exp is exactly one.
        lower = tl.where(both, tl.minimum(maxes, attention_max), 0.)
        correction = libdevice.exp((lower - mx) * 0.5)
        linear_has_max = maxes >= attention_max
        linear_exp = tl.where(linear_has_max, 1., correction)
        retained_exp = tl.where(linear_has_max, correction, 1.)
    else:
        linear_exp = libdevice.exp((tl.where(both,maxes,0.)-mx)*0.5)
        retained_exp = libdevice.exp((tl.where(both,attention_max,0.)-mx)*0.5)
    linear_mass = (tl.where(both,masses,0.)*linear_exp)*linear_exp
    retained_mass = (tl.where(both,attention_mass,0.)*retained_exp)*retained_exp
    denominator = tl.where(both,linear_mass+retained_mass,1.)
    probability = tl.minimum(linear_mass,retained_mass)/denominator
    linear_dominant = linear_mass >= retained_mass
    dominant = tl.where(linear_dominant[:,None],linear_mean,attention_mean)
    other = tl.where(linear_dominant[:,None],attention_mean,linear_mean)
    result = _safe_mean_interpolation(dominant, other, probability[:,None])
    result = tl.where((has_linear & ~has_attention)[:,None],linear_mean,result)
    result = tl.where((has_attention & ~has_linear)[:,None],attention_mean,result)
    result = tl.where((has_attention | has_linear)[:,None],result,0.)
    result = tl.where(attention_valid[:,None],result,float("nan"))
    tl.store(output+b*s_output_b+hq[:,None]*s_output_h+o_v[None,:]*s_output_v,
             result.to(output.dtype.element_ty),mask=valid_query[:,None] & m_v[None,:])
