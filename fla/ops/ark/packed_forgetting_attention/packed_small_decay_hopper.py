"""Single KV tile with cumulative log decay and Hopper TMA loads."""
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier, tma, warpgroup_mma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


SHARED_TILE: gl.constexpr = gl.NVMMASharedLayout(128, 16, rank=3)


@gluon.jit(do_not_specialize=["TQ", "TK", "TLOG"])
def packed_small_decay_forward(
    QDESC, KDESC, VDESC, VALUE, OUT, LOG, ROW_MAX, INV_SUM, ROW_END, VALID, QPOS, QDECAY, KDECAY,
    TQ, TK, TLOG, SCALE,
    HQ: gl.constexpr, HK: gl.constexpr, HCOUNT: gl.constexpr, HDECAY: gl.constexpr,
    PS, QS, KS, VS, BQ: gl.constexpr, BK: gl.constexpr, D: gl.constexpr,
):
    bh = gl.program_id(0)
    start = gl.program_id(1) * BQ
    batch = bh // HQ
    qb = batch.to(gl.int64)
    hq = bh % HQ
    hk = hq // (HQ // HK)
    ch = hq if HCOUNT == HQ else hk
    dh = hq if HDECAY == HQ else hk

    qs = gl.allocate_shared_memory(gl.bfloat16, (1, BQ, D), SHARED_TILE)
    ks = gl.allocate_shared_memory(gl.bfloat16, (1, BK, D), SHARED_TILE)
    vs = gl.allocate_shared_memory(gl.bfloat16, (1, BK, D), SHARED_TILE)
    ready = mbarrier.allocate_mbarrier()
    mbarrier.init(ready, count=1)
    mbarrier.expect(ready, (BQ + 2 * BK) * D * 2)
    tma.async_load(QDESC, [batch, start, hq * D], ready, qs)
    tma.async_load(KDESC, [batch, 0, hk * D], ready, ks)
    tma.async_load(VDESC, [batch, 0, hk * D], ready, vs)

    score_layout: gl.constexpr = gl.NVMMADistributedLayout([3, 0], [4, 1], [16, BK, 16])
    out_layout: gl.constexpr = gl.NVMMADistributedLayout([3, 0], [4, 1], [16, D, 16])
    score_rows: gl.constexpr = gl.SliceLayout(1, score_layout)
    score_cols: gl.constexpr = gl.SliceLayout(0, score_layout)
    io_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    io_rows: gl.constexpr = gl.SliceLayout(1, io_layout)
    io_cols: gl.constexpr = gl.SliceLayout(0, io_layout)

    row = start + gl.arange(0, BQ, layout=score_rows)
    key = gl.arange(0, BK, layout=score_cols)
    end = gl.load(ROW_END + (qb * TQ + row) * HCOUNT + ch, row < TQ, 0)
    count = gl.load(VALID + qb * VS[0] + hk * VS[1])
    pos = row.to(gl.int64) + gl.load(QPOS + qb * PS[0] + hq * PS[1])
    q_decay = gl.load(QDECAY + qb * QS[0] + pos * QS[1] + dh * QS[2],
                      (row < TQ) & (pos < TLOG), 0.0)
    k_decay = gl.load(KDECAY + qb * KS[0] + key * KS[1] + dh * KS[2], key < count, 0.0)

    mbarrier.wait(ready, 0)
    mbarrier.invalidate(ready)
    qt, kt, vt = qs.reshape((BQ, D)), ks.reshape((BK, D)), vs.reshape((BK, D))
    if count < TK:
        valid_key = gl.arange(0, BK, layout=io_rows) < count
        # Zero invalid V lanes before PV since BF16 zero times NaN is NaN.
        # The score mask overwrites the score of every invalid K lane.
        vt.store(gl.where(valid_key[:, None], vt.load(io_layout), 0.0))
        fence_async_shared()

    score = warpgroup_mma(qt, kt.permute((1, 0)), gl.full((BQ, BK), 0., gl.float32, score_layout))
    logits = score * SCALE.to(gl.float32) + (q_decay[:, None] - k_decay[None, :])
    neg_inf: gl.constexpr = -float("inf")
    logits = gl.where((row[:, None] < TQ) & (key[None, :] < end[:, None]), logits, neg_inf)
    maximum = gl.max(logits, 1)
    safe_max = gl.where(maximum > neg_inf, maximum, 0.)
    probability = gl.exp2((logits - safe_max[:, None]) * 1.4426950216)
    operand = gl.convert_layout(probability.to(gl.bfloat16), gl.DotOperandLayout(0, out_layout, 2))
    accum = warpgroup_mma(operand, vt, gl.full((BQ, D), 0., gl.float32, out_layout))

    total = gl.sum(probability, 1)
    has_mass = (maximum > neg_inf) & (total > 0)
    inverse = gl.div_rn(1., gl.maximum(total, 1.e-12))
    feature = gl.arange(0, D, layout=io_cols)
    first = gl.load(VALUE + ((qb * TK * HK) + hk) * D + feature, count > 0, 0).to(gl.float32)
    out = gl.convert_layout(accum, io_layout) * gl.convert_layout(inverse, io_rows)[:, None]
    out = gl.where(gl.convert_layout(has_mass, io_rows)[:, None], out, 0.)
    out = gl.where(gl.convert_layout(end == 1, io_rows)[:, None], first[None, :], out)
    invalid = (maximum != maximum) | (total != total) | (maximum == float("inf"))
    out = gl.where(gl.convert_layout(invalid, io_rows)[:, None], float("nan"), out)
    output_rows = start + gl.arange(0, BQ, layout=io_rows)
    output_offset = ((qb * TQ + output_rows) * HQ + hq)[:, None] * D + feature[None, :]
    gl.store(OUT + output_offset, out, output_rows[:, None] < TQ)
    mass = gl.where(has_mass, maximum + gl.log2(total) * 0.69314718056, neg_inf)
    stats = (qb * TQ + row) * HQ + hq
    gl.store(LOG + stats, gl.where(invalid, float("nan"), mass), row < TQ)
    if ROW_MAX is not None:
        gl.store(ROW_MAX + stats, gl.where(has_mass, maximum, neg_inf), row < TQ)
        gl.store(INV_SUM + stats, gl.where(has_mass, inverse, 0.), row < TQ)


def launch(q, k, v, counts, valid, out, log, decay, key_decay, pos, scale, bq, bk, *, row_max=None, inv_sum=None):
    b, t, h, d = q.shape
    cap, hk = k.shape[1:3]
    q_desc = TensorDescriptor.from_tensor(q.view(b, t, h*d), [1, bq, d], SHARED_TILE)
    k_desc = TensorDescriptor.from_tensor(k.view(b, cap, hk*d), [1, bk, d], SHARED_TILE)
    v_desc = TensorDescriptor.from_tensor(v.view(b, cap, hk*d), [1, bk, d], SHARED_TILE)
    position_stride = pos.stride(1) if pos.ndim == 2 and pos.shape[1] != 1 else 0
    packed_small_decay_forward[(b * h, triton.cdiv(t, bq))](
        q_desc, k_desc, v_desc, v, out, log, row_max, inv_sum, counts, valid, pos, decay, key_decay,
        t, cap, decay.shape[1], scale, h, hk, counts.shape[-1], decay.shape[-1],
        (pos.stride(0), position_stride), decay.stride(), key_decay.stride(), valid.stride(),
        bq, bk, d, num_warps=4,
    )
