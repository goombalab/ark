"""FP32 VJP for the original, frozen 64-token matrix prefill.

All derivative-only statistics are reconstructed here, never in forward.
Tensor-core contractions preserve FP32 operands with TF32x3 or BF16-component
products and FP32 accumulation. Forward states are never changed.

Readout reconstruction shares chunk factors only when finite operand, exponent,
epoch and prefix-residual guards allow a common scale. Otherwise the same
normalization is reconstructed with per-pair scales and compensated diagonal
reductions, preserving resets and disjoint extrema. The shared factors occupy
the first 64 rows of the existing 160-row pair-factor workspaces; fallback
consumers use the ten 16-row pair tiles. These buffers exist only in backward.
"""

import math
from typing import NamedTuple
import torch
import triton
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor
from triton.experimental import gluon as g
from triton.experimental.gluon import language as l
from triton.experimental.gluon.language import (
    BlockedLayout,
    SliceLayout,
)
from fla.ops.utils.dot import dot_fp32_fp32, dot_with_precision
from fla.ops.utils.op import compensated_add
from fla.utils import host_cdiv, host_next_power_of_2
from fla.ops.ark.packed_forgetting_attention.packed_causal import (
    PackedBackwardPreparation, _prepare_backward_rows_tile,
)


_PRECISE_PAIR_FEED = (True, 4, 1)
_EXCEPTION_SCALE_ROWS = 64
_SCALE_COTANGENT_IN_CONTRACTION = True
_REUSE_ROW_FACTORS = True
_STATE_SCAN_WARPS = (2, 2)
_ROW_GRAD_WARPS = 4
_DEN_GRAD_WARPS = 8


class MatrixBlendVJP(NamedTuple):
    attention_log: torch.Tensor
    grad_output: torch.Tensor
    linear_grad: torch.Tensor | None
    attention_grad: torch.Tensor | None
    log_grad: torch.Tensor | None
    log_scale: float
    value_exponent: torch.Tensor | None
    packed_rows: PackedBackwardPreparation | None = None
    linear_weight: torch.Tensor | None = None


def prepare_matrix_blend_vjp(attention_log, grad, scale, need_linear=True, need_attention=True, need_log=True, value_exponent=None, packed_rows=None):
    dtype = torch.float32 if value_exponent is not None else grad.dtype
    defer = _SCALE_COTANGENT_IN_CONTRACTION and need_linear and grad.dtype == torch.bfloat16
    return MatrixBlendVJP(
        attention_log, grad,
        torch.empty_like(grad, dtype=dtype) if need_linear and not defer else None,
        torch.empty_like(grad, dtype=dtype) if need_attention and packed_rows is None else None,
        torch.empty(attention_log.shape, device=grad.device, dtype=torch.float32) if need_log else None,
        math.log(scale), value_exponent, packed_rows,
        torch.empty_like(attention_log,dtype=torch.float32) if defer else None,
    )


@triton.jit
def _readout_arena_views(Work,b,T,HQ:tl.constexpr,HS:tl.constexpr,D:tl.constexpr):
    # Each batch owns disjoint regions, with 256-byte batch alignment.
    T = tl.cast(T, tl.int64)
    N=T//64
    NB=T*HQ*D
    NP=N*HQ*160*D
    NF=N*HQ*160
    NK=T*HS*D
    NM=N*HS*D
    STRIDE=tl.cdiv(NB+2*NP+NF+NK+NM+NK,64)*64
    batch=b.to(tl.int64)
    base=Work+batch*STRIDE
    return (base-batch*NB,base+NB-batch*NP,base+NB+NP-batch*NP,
            base+NB+2*NP-batch*NF,base+NB+2*NP+NF-batch*NK,
            base+NB+2*NP+NF+NK-batch*NM,
            base+NB+2*NP+NF+NK+NM-batch*NK)


@triton.jit
def _exp_terms(a, b, c, d, e, f, MASS_SHIFT: tl.constexpr = 0):
    high = a
    low = tl.full(a.shape, 0.0, tl.float32)
    for term in tl.static_range(5):
        value = (b, c, d, e, f)[term]
        total = high + value
        recovered = total - high
        error = (high - (total - recovered)) + (value - recovered)
        low += tl.where(tl.abs(total) != float("inf"), error, 0.0)
        high = total
    # Halving keeps exp2 away from its subnormal flush range. Explicit RN
    # products preserve representable subnormals when reconstructing exp(high).
    half = tl.exp(high * 0.5) * (2.0 ** (MASS_SHIFT / 2))
    whole = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $1;",
        constraints="=f,f",
        args=[half],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    if MASS_SHIFT:
        # Use the full-accuracy exponential in its normal range. Squaring the
        # half exponential is needed only to avoid underflow of tiny masses.
        whole = tl.where(high > -80.0, libdevice.exp(high) * (2.0 ** MASS_SHIFT), whole)
        correction = libdevice.exp(low)
    else:
        correction = tl.exp(low)
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[whole, correction],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _mul_rn(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f",
        args=[a, b], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _load_cotangent_scale(Exp, group):
    if Exp is not None:
        exponent=tl.load(Exp+group)
        return ((127-exponent)<<23).to(tl.float32,bitcast=True)
    return tl.full((),1.0,tl.float32)


@triton.jit
def _scale_loaded_value(value, exponent, group):
    value = value.to(tl.float32)
    if exponent is not None:
        bits = (127 + tl.load(exponent + group)) << 23
        value = _mul_rn(value,bits.to(tl.float32,bitcast=True))
    return value


@triton.jit
def _blend_weights(attention_log_mass, shift, den, LS: tl.constexpr):
    has_l, has_t = den > 0.0, attention_log_mass != -float("inf")
    shift = tl.where(has_l, shift, -float("inf"))
    pivot = tl.maximum(shift, attention_log_mass)
    pivot = tl.where(has_l | has_t, pivot, 0.0)
    # Cancel large common log offsets before incorporating the scale.
    adjust: tl.constexpr = max(LS, 0.0)
    # Scale both masses equally so representable tiny probabilities do not
    # disappear as subnormal inputs to the normalization instructions.
    wl = _mul_rn(_exp_terms(shift, -pivot, LS, -adjust, 0.0, 0.0, MASS_SHIFT=32), den)
    wt = _exp_terms(attention_log_mass, -pivot, -adjust, 0.0, 0.0, 0.0, MASS_SHIFT=32)
    mass = wl + wt
    small = tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", constraints="=f,f,f",
        args=[tl.minimum(wl, wt), tl.where(mass > 0.0, mass, 1.0)],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    pl = tl.where(wl >= wt, 1.0 - small, small)
    pt = tl.where(wl >= wt, small, 1.0 - small)
    return tl.where(has_l, pl, 0.0), tl.where(has_t, pt, 0.0)


@triton.jit
def _blend_weights_backward(attention_log_mass, shift, den, LS: tl.constexpr, EMPTY_SHORTCUT: tl.constexpr):
    if EMPTY_SHORTCUT:
        if tl.sum((attention_log_mass != -float("inf")).to(tl.int32), 0) == 0:
            return (den > 0).to(tl.float32), tl.full(den.shape, 0.0, tl.float32)
    return _blend_weights(attention_log_mass, shift, den, LS)


@g.jit
def _gl_exp_terms(a, b, c, d, e, f):
    high = a
    low = l.full(a.shape, 0.0, l.float32, a.type.layout)
    for term in l.static_range(5):
        value = (b, c, d, e, f)[term]
        total = high + value
        recovered = total - high
        error = (high - (total - recovered)) + (value - recovered)
        low += l.where(l.abs(total) != float("inf"), error, 0.0)
        high = total
    half = l.exp(high * 0.5)
    whole = l.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $1;",
        constraints="=f,f",
        args=[half],
        dtype=l.float32,
        is_pure=True,
        pack=1,
    )
    return l.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[whole, l.exp(low)],
        dtype=l.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=["T", "NP"])
def _value_exponents(
    V,
    TM,
    TL,
    Parts,
    T,
    HS: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    NP,
    BLOCK: tl.constexpr,
):
    bh = tl.program_id(1)
    batch, head = bh // HS, bh % HS
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token, dim = i // D, i % D
    v = tl.load(V + ((batch * T + token) * HS + head) * D + dim, token < T, 0.0).to(
        tl.float32
    )
    bits = v.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    for qh in tl.static_range(HQ // HS):
        row = (batch * T + token) * HQ + head * (HQ // HS) + qh
        log = tl.load(TL + row, token < T, -float("inf"))
        tm = tl.load(TM + row * D + dim, (token < T) & (log != -float("inf")), 0.0).to(tl.float32)
        tb = tl.where(
            log != -float("inf"), tm.to(tl.int32, bitcast=True) & 0x7FFFFFFF, 0
        )
        bits = tl.maximum(bits, tb)
    tl.store(Parts + bh * NP + tl.program_id(0), tl.max(bits, 0))


@triton.jit(do_not_specialize=["N"])
def _value_scale(Parts, Exponent, N, BLOCK: tl.constexpr):
    bh = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    maxima = tl.full((BLOCK,), 0, tl.int32)
    base = Parts + bh.to(tl.int64) * N
    for start in range(0, N, BLOCK):
        offsets = start + i
        maxima = tl.maximum(maxima, tl.load(base + offsets, offsets < N, 0))
    bits = tl.max(maxima, 0)
    biased = (bits >> 23) & 255
    exponent = tl.minimum(tl.maximum(127 - biased, -120), 120)
    exponent = tl.where((bits != 0) & ((biased < 67) | (biased > 187)), exponent, 0)
    tl.store(Exponent + bh, exponent)


@triton.jit(do_not_specialize=["T"])
def _scale_value_for_backward(
    Value, Out, Exponent, T,
    HS: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
):
    # Address each batch independently so the head lookup uses fixed divisors.
    batch = tl.program_id(1).to(tl.int64)
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    count = tl.cast(T, tl.int64) * (HS * D)
    exponent = tl.load(Exponent + batch * HS + (i // D) % HS, i < count, 0)
    factor = ((127 + exponent) << 23).to(tl.float32, bitcast=True)
    value = tl.load(Value + batch * count + i, i < count, 0.0).to(tl.float32)
    tl.store(Out + batch * count + i, _mul_rn(value, factor), i < count)


def prepare_matrix_value_scale(value, attention_mean, attention_log, *, direct_bf16_value_load=False):
    """Balance values by an exact power of two; consumers scale other operands."""
    B,T,HS,D=value.shape
    HQ=attention_mean.shape[2]
    count=host_cdiv(T*D,1024)
    parts=torch.empty((B*HS,count),dtype=torch.int32,device=value.device)
    exponent=torch.empty(B*HS,dtype=torch.int32,device=value.device)
    _value_exponents[(count,B*HS)](value,attention_mean,attention_log,parts,T,HS,HQ,D,count,1024)
    _value_scale[(B*HS,)](parts,exponent,count,32 if count <= 32 else 256 if count <= 256 else 1024)
    if direct_bf16_value_load:
        return value, exponent
    vo = torch.empty_like(value, dtype=torch.float32)
    _scale_value_for_backward[(host_cdiv(T * HS * D, 256), B)](
        value, vo, exponent, T, HS, D, 256,
    )
    return vo, exponent


@triton.jit
def _sum_products(a, b, axis: tl.constexpr):
    return tl.sum(a * b, axis)


@triton.jit
def _direct_diagonal_weights(Q,K,R,P,PL,E,A,Shift,T,HQ:tl.constexpr,HS:tl.constexpr,D:tl.constexpr,BD:tl.constexpr,tile,chunk,bh):
    b,h=bh//HQ,bh%HQ
    sh=h//(HQ//HS)
    frame = b.to(tl.int64) * (T >> 6) + chunk
    token_base = frame * 64
    for block in range(5):
        pairs=block*32+tl.arange(0,32)
        # Correct the inverse triangular index in integers before memory access.
        ti = ((tl.sqrt((8 * pairs + 1).to(tl.float32)) - 1) * 0.5).to(tl.int32)
        ti = tl.where((ti + 1) * (ti + 2) // 2 <= pairs, ti + 1, ti)
        ti = tl.where(ti * (ti + 1) // 2 > pairs, ti - 1, ti)
        ji = pairs - ti * (ti + 1) // 2
        valid = pairs < 136
        t, j = tile * 16 + ti, tile * 16 + ji
        d = tl.arange(0, BD)
        qr = (token_base + t) * HQ + h
        kr = (token_base + j) * HS + sh
        q = tl.load(
            Q + qr[:, None] * D + d[None, :],
            valid[:, None] & (d[None, :] < D),
            -float("inf"),
        )
        k = tl.load(
            K + kr[:, None] * D + d[None, :],
            valid[:, None] & (d[None, :] < D),
            -float("inf"),
        )
        m = tl.max(q + k, 1)
        safe = tl.where(m == -float("inf"), 0.0, m)
        weights = _exp_terms(q, k, -safe[:, None], 0.0, 0.0, 0.0)
        sums = tl.sum(weights, 1)
        qt = (token_base + t) * HS + sh
        kt = (token_base + j) * HS + sh
        pt, et = tl.load(P + qt, valid, 0.0).to(tl.float32), tl.load(E + qt, valid, 0)
        pj, ej = tl.load(P + kt, valid, 0.0).to(tl.float32), tl.load(E + kt, valid, 0)
        r = tl.load(R + kt, valid, False)
        shift = tl.load(Shift + (token_base + t) * HQ + h, valid, 0.0)
        present = valid & (et == ej) & r & (sums > 0)
        w = (
            _exp_terms(
                tl.where(present, m, -float("inf")),
                -shift,
                pt,
                -pj,
                tl.load(PL + qt, valid, 0.0) - tl.load(PL + kt, valid, 0.0),
                0.0,
            )
            * sums
        )
        ai = (frame * HQ + h) * 4096 + t * 64 + j
        tl.store(A + ai, tl.where(present, w, 0.0), valid)


@triton.jit
def _pack_pair_exceptions(FLAGS, IDS, COUNTS, TOTAL, BLOCK:tl.constexpr):
    block = tl.program_id(0)
    i = block * BLOCK + tl.arange(0,BLOCK)
    flags = tl.load(FLAGS+i[:,None]*4+tl.arange(0,4)[None,:],i[:,None]<TOTAL,2)
    exceptional = (i<TOTAL) & (tl.min(flags,1) != 2)
    offset = tl.cumsum(exceptional.to(tl.int32),0)-1
    tl.store(IDS+block*BLOCK+offset,i,exceptional)
    tl.store(COUNTS+block,tl.sum(exceptional.to(tl.int32),0))

@triton.jit(do_not_specialize=["T"])
def _backward_pair_logs_inter_tile(
    Q,
    K,
    R,
    P,
    PL,
    E,
    A,
    Shift,
    T,
    HQ: tl.constexpr,
    HS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    WORK=None,
    FLAGS=None,
    SCORE_PRECISION:tl.constexpr="nine", Den=None, BoundaryMass=None, QV=None, KV=None,
    tile=0, chunk=0, bh=0, SCHEDULE:tl.constexpr=0,
):
    qi=tl.where(tile<1,0,tl.where(tile<3,1,tl.where(tile<6,2,3)))
    kj=tile-qi*(qi+1)//2
    b = bh // HQ
    h = bh % HQ
    sh = h // (HQ // HS)
    frame = b.to(tl.int64) * (T >> 6) + chunk
    token_base = frame * 64
    _,QSAVE,KSAVE,FSAVE,_,_,KCOMMON=_readout_arena_views(WORK,b,T,HQ,HS,D)
    t = qi * 16 + tl.arange(0, 16)
    j = kj * 16 + tl.arange(0, 16)
    d = tl.arange(0, BD)
    ai = frame * HQ + h
    ki = frame * HS + sh
    if SCHEDULE != 2 and FLAGS is not None:
        if tl.min(tl.load(FLAGS+ai*4+tl.arange(0,4)),0)==2:
            if tile==0:
                _chunk_pair_dot_core(QSAVE, KCOMMON, A, ai, ki,
                                     64, D, BD, SCORE_PRECISION,
                                     Den, (token_base * HQ + h), HQ, BoundaryMass, QV, KV, b, chunk, h, sh)
            return
    if SCHEDULE == 1:
        return
    kt = (token_base + j) * HS + sh
    qt = (token_base + t) * HS + sh
    pj = tl.load(P + kt).to(tl.float32)
    ej = tl.load(E + kt)
    r = tl.load(R + kt)
    pt = tl.load(P + qt).to(tl.float32)
    et = tl.load(E + qt)
    ref = tl.load(P + (token_base + qi * 16) * HS + sh).to(tl.float32)
    epoch = tl.load(E + (token_base + qi * 16) * HS + sh)
    k = tl.load(K + kt[None, :] * D + d[:, None], d[:, None] < D, -float("inf")).to(
        tl.float32
    )
    k_original = k
    pj_low, pt_low = tl.load(PL + kt), tl.load(PL + qt)
    ref_low = tl.load(PL + (token_base + qi * 16) * HS + sh)
    k = tl.where(
        (ej[None, :] == epoch) & r[None, :], k + (ref - pj[None, :]), -float("inf")
    )
    # Per-feature scaling protects disjoint feature extrema. All exponent
    # arguments are nonpositive, including structurally absent features.
    km = tl.max(k, 1)
    ks = tl.where(km == -float("inf"), 0.0, km)
    kp = tl.where(
        (ej[None, :] == epoch) & r[None, :],
        _exp_terms(
            tl.where(
                (ej[None, :] == epoch) & r[None, :], k_original, -float("inf")
            ),
            ref,
            -pj[None, :],
            -ks[:, None],
            ref_low - pj_low[None, :],
            0.0,
        ),
        0.0,
    )
    q = tl.load(
        Q + ((token_base + t[:, None]) * HQ + h) * D + d[None, :],
        d[None, :] < D,
        -float("inf"),
    ).to(tl.float32)
    q_original = q
    q = tl.where(
        (et[:, None] == epoch) & (d[None, :] < D),
        q + (pt[:, None] - ref) + km[None, :],
        -float("inf"),
    )
    qm = tl.max(q, 1)
    qs = tl.where(qm == -float("inf"), 0.0, qm)
    qp = tl.where(
        et[:, None] == epoch,
        _exp_terms(
            tl.where(et[:, None] == epoch, q_original, -float("inf")),
            pt[:, None],
            -ref,
            km[None, :],
            -qs[:, None],
            pt_low[:, None] - ref_low,
        ),
        0.0,
    )
    row_shift=tl.load(Shift+((token_base+t)*HQ+h))
    if qi==kj:
        safe_diag=(tl.max(tl.max(tl.abs(q_original),0),0)<=8.) & (tl.max(tl.max(tl.abs(k_original),0),0)<=8.) & (tl.max(tl.abs(pt-ref),0)<=4.) & (tl.max(tl.abs(pj-ref),0)<=4.) & (tl.max(tl.abs(qs-row_shift),0)<=8.) & (tl.min(et,0)==epoch) & (tl.max(et,0)==epoch) & (tl.max(tl.abs(pt_low),0)<0.001) & (tl.max(tl.abs(pj_low),0)<0.001)
        tl.store(FLAGS+ai*4+qi,safe_diag)
        if not safe_diag:
            tl.store(A+ai*4096+t[:,None]*64+j[None,:],0.,t[:,None]<j[None,:])
            _direct_diagonal_weights(Q,K,R,P,PL,E,A,Shift,T,HQ,HS,D,BD,qi,chunk,bh)
            return
    w = dot_fp32_fp32(qp,kp)
    factor = libdevice.exp(
        tl.where(qm != -float("inf"), qs - row_shift, -float("inf"))
    )
    result = w * factor[:, None]
    pair = qi * (qi + 1) // 2 + kj
    base = (ai * 10 + pair) * 16 * D
    tl.store(QSAVE + base + tl.arange(0,16)[:,None] * D + d[None,:], qp, d[None,:] < D)
    tl.store(KSAVE + base + tl.arange(0,16)[None,:] * D + d[:,None], kp, d[:,None] < D)
    tl.store(FSAVE + (ai * 10 + pair) * 16 + tl.arange(0,16), factor)
    tl.store(A + ai * 4096 + t[:, None] * 64 + j[None, :], result)


@triton.jit(do_not_specialize=["T"])
def _backward_pair_logs_inter(
    Q,
    K,
    R,
    P,
    PL,
    E,
    A,
    Shift,
    T,
    HQ: tl.constexpr,
    HS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    WORK=None,
    FLAGS=None,
    SCORE_PRECISION:tl.constexpr="nine", Den=None, BoundaryMass=None, QV=None, KV=None,
    SCHEDULE:tl.constexpr=0, IDS=None, COUNTS=None, PACK:tl.constexpr=64,
):
    tile=tl.program_id(0)
    if SCHEDULE == 2:
        block=tl.program_id(1)
        for slot in tl.range(0,tl.load(COUNTS+block),loop_unroll_factor=1):
            ai=tl.load(IDS+block*PACK+slot)
            b=ai//((T//64)*HQ)
            chunk=(ai//HQ)%(T//64)
            bh=b*HQ+ai%HQ
            _backward_pair_logs_inter_tile(Q,K,R,P,PL,E,A,Shift,T,HQ,HS,D,BD,WORK,FLAGS,SCORE_PRECISION,Den,BoundaryMass,QV,KV,tile,chunk,bh,SCHEDULE)
    else:
        chunk=tl.program_id(1)
        bh=tl.program_id(2)
        _backward_pair_logs_inter_tile(Q,K,R,P,PL,E,A,Shift,T,HQ,HS,D,BD,WORK,FLAGS,SCORE_PRECISION,Den,BoundaryMass,QV,KV,tile,chunk,bh,SCHEDULE)





@triton.jit
def _blend_gradient_rows(TL,GO,LU,TU,TR,Exponent,row,den,shift,V:tl.constexpr,BV:tl.constexpr,LS:tl.constexpr,N,T,HQ:tl.constexpr,HS:tl.constexpr, PO=None, PM=None, PG=None, PD=None, PQ=None, PT=0, QD:tl.constexpr=1, EMPTY_SHORTCUT:tl.constexpr=False, LW=None):
    d=tl.arange(0,BV)
    attention_log_mass = tl.load(TL + row, row < N, -float("inf"))
    pl, pt = _blend_weights_backward(attention_log_mass, shift, den, LS, EMPTY_SHORTCUT)
    if LW is not None:
        tl.store(LW+row,pl,row<N)
    if TR is not None:
        tl.store(TR + row, 0.0, row < N)
    grad = tl.load(
        GO + row[:, None] * V + d[None, :], (row[:, None] < N) & (d[None, :] < V), 0.0
    ).to(tl.float32)
    if Exponent is not None:
        head=(row//(T*HQ))*HS+(row%HQ)//(HQ//HS)
        ex=tl.load(Exponent+head,row<N,0)
        inv=((127-ex)<<23).to(tl.float32,bitcast=True)
        grad=_mul_rn(grad,inv[:,None])
    lu, tu = _mul_rn(pl[:, None], grad), _mul_rn(pt[:, None], grad)
    if Exponent is not None:
        factor=((127+ex)<<23).to(tl.float32,bitcast=True)
        tu=_mul_rn(tu,factor[:,None])
    if LU is not None:
        tl.store(
            LU + row[:, None] * V + d[None, :], lu, (row[:, None] < N) & (d[None, :] < V)
        )
    if TU is not None:
        tl.store(
            TU + row[:, None] * V + d[None, :], tu, (row[:, None] < N) & (d[None, :] < V)
        )
    if PO is not None:
        # Matrix padding has a different batch stride from original sparse rows.
        within = row % (T * HQ)
        packed_row = (row // (T * HQ)) * PT * HQ + within
        valid = (row < N) & (within < PT * HQ)
        offset = packed_row[:, None] * V + d[None, :]
        mask = valid[:, None] & (d[None, :] < V)
        out = tl.load(PO + offset, mask, 0.).to(tl.float32)
        _prepare_backward_rows_tile(PM, PG, PD, out, tu, packed_row, valid, offset, mask)
        dq_d = tl.arange(0, triton.next_power_of_2(QD))
        tl.store(PQ + packed_row[:, None] * QD + dq_d[None, :], 0.,
                 valid[:, None] & (dq_d[None, :] < QD))


@triton.jit(do_not_specialize=["N", "T", "PT"])
def _backward_denominator(
    A,
    Shift,
    Den,
    T,
    HQ: tl.constexpr,
    HS: tl.constexpr,
    BQ: tl.constexpr,
    BoundaryMass,
    TL=None,GO=None,LU=None,TU=None,TR=None,Exponent=None,V:tl.constexpr=1,BV:tl.constexpr=1,LS:tl.constexpr=0.,N=1,
    PO=None, PM=None, PG=None, PD=None, PQ=None, PT=0, QD:tl.constexpr=1,
    CHUNK_FLAGS=None, LW=None):
    qi, chunk, bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = bh // HQ, bh % HQ
    t, j = qi * BQ + tl.arange(0, BQ), tl.arange(0, 64)
    qr = (b.to(tl.int64) * T + chunk * 64 + t) * HQ + h
    ai = (b.to(tl.int64) * (T // 64) + chunk) * HQ + h
    if tl.load(CHUNK_FLAGS+ai*4)==2:
        den = tl.load(Den+qr)
    else:
        pair = tl.load(
            A + ai * 4096 + t[:, None] * 64 + j[None, :], j[None, :] <= t[:, None], 0.0
        )
        boundary_mass = tl.load(BoundaryMass + qr)
        den = tl.sum(pair, 1) + boundary_mass
        tl.store(Den + qr, den)
    if GO is not None:
        _blend_gradient_rows(TL,GO,LU,TU,TR,Exponent,qr,den,tl.load(Shift+qr),V,BV,LS,N,T,HQ,HS,PO,PM,PG,PD,PQ,PT,QD,EMPTY_SHORTCUT=True,LW=LW)


@triton.jit(do_not_specialize=["T"])
def _summary_probability(
    K,
    R,
    P,
    PL,
    E,
    Output,
    Log,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    f = tl.program_id(0) * BD + tl.arange(0, BD)
    c = tl.program_id(1)
    bh = tl.program_id(2)
    b, h = (bh // H).to(tl.int64), bh % H
    t = tl.arange(0, 64)
    row = (b.to(tl.int64) * T + c * 64 + t) * H + h
    key = tl.load(K + row[None, :] * D + f[:, None], f[:, None] < D, -float("inf"))
    prefix = tl.load(P + row).to(tl.float32)
    epoch = tl.load(E + row)
    end = (b.to(tl.int64) * T + c * 64 + 63) * H + h
    pe, ee = tl.load(P + end).to(tl.float32), tl.load(E + end)
    route = tl.load(R + row)
    leaf = tl.where(
        route[None, :] & (epoch[None, :] == ee),
        key + (pe - prefix[None, :]),
        -float("inf"),
    )
    maximum = tl.max(leaf, 1)
    safe = tl.where(maximum == -float("inf"), 0.0, maximum)
    prefix_low = tl.full((1, 64), 0.0, tl.float32)
    if PL is not None:
        prefix_low = tl.load(PL + end) - tl.load(PL + row)[None, :]
    w = tl.where(
        route[None, :] & (epoch[None, :] == ee),
        _exp_terms(
            tl.where(route[None, :] & (epoch[None, :] == ee), key, -float("inf")),
            pe,
            -prefix[None, :],
            -safe[:, None],
            prefix_low,
            0.0,
        ),
        0.0,
    )
    den = tl.sum(w, 1)
    prob = w / tl.where(den > 0.0, den, 1.0)[:, None]
    ix = (((b * (T // 64) + c) * H + h) * 64 + t[None, :]) * D + f[:, None]
    tl.store(Output + ix, prob, f[:, None] < D)
    if Log is not None:
        tl.store(
            Log + ((b * (T // 64) + c) * H + h) * D + f,
            tl.where(
                den > 0, maximum + libdevice.log(tl.where(den > 0, den, 1.0)), -float("inf")
            ),
            f < D,
        )


def chunk_log_state_bwd_summary_probability(
    k, route, prefix, epoch, prefix_low
):
    B, T, H, D = k.shape
    out = torch.empty((B, T // 64, H, 64, D), device=k.device, dtype=torch.float32)
    log = torch.empty((B, T // 64, H, D), device=k.device, dtype=torch.float32)
    _summary_probability[(host_cdiv(D, 16), T // 64, B * H)](
        k, route, prefix, prefix_low, epoch, out, log, T, H, D, 16, num_warps=4
    )
    return out, log


@tr.jit
def _epoch_max(a, ae, b, be):
    return tl.where(ae == be, tl.maximum(a, b), b), be


@tr.jit(do_not_specialize=["T"])
def _backward_row_scale_tile(
    Q,
    K,
    R,
    P,
    PL,
    E,
    L,
    Shift,
    T,
    HQ: tl.constexpr,
    HS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    WORK=None, CHUNK_FLAGS=None, KEY_SAFE=None, RQ:tl.constexpr=64,
    BoundaryMass=None, ForwardMass=None, LS:tl.constexpr=0.0, ReuseFactors:tl.constexpr=False, c=0,bh=0,tile=0,EXCEPTION:tl.constexpr=False,
):
    b, h = bh // HQ, bh % HQ
    sh = h // (HQ // HS)
    BW_CACHE,QP_CACHE,_,_,KP_CACHE,KM_CACHE,_=_readout_arena_views(WORK,b,T,HQ,HS,D)
    t, d = tile*RQ+tl.arange(0, RQ), tl.arange(0, BD)
    kr = (b.to(tl.int64) * T + c * 64 + t) * HS + sh
    qr = (b.to(tl.int64) * T + c * 64 + t) * HQ + h
    p, pl, e = tl.load(P + kr).to(tl.float32), tl.load(PL + kr), tl.load(E + kr)
    q = tl.load(Q + qr[:, None] * D + d[None, :], d[None, :] < D, -float("inf"))
    ell = tl.load(L + ((b * (T // 64) + c) * HS + sh) * D + d, d < D, -float("inf"))
    if ForwardMass is not None and not EXCEPTION:
        m = tl.load(ForwardMass + qr).to(tl.float32) - LS
    else:
        if EXCEPTION:
            key_rows=tl.arange(0,64)
            key_index=(b.to(tl.int64)*T+c*64+key_rows)*HS+sh
            key=tl.load(K+key_index[:,None]*D+d[None,:],d[None,:]<D,-float("inf")).to(tl.float32)
            key_p=tl.load(P+key_index).to(tl.float32)
            key_pl=tl.load(PL+key_index)
            key_e=tl.load(E+key_index)
            key_route=tl.load(R+key_index)
            adjusted=tl.where(key_route[:,None],(key-key_p[:,None])-key_pl[:,None],-float("inf"))
            high,_=tl.associative_scan((adjusted,tl.broadcast_to(key_e[:,None],(64,BD))),0,_epoch_max)
            km=high if RQ==64 else tl.gather(high,tl.broadcast_to(t[:,None],(RQ,BD)),axis=0)
        else:
            ki=(b.to(tl.int64)*(T//64)+c)*HS+sh
            km=tl.load(KP_CACHE+ki*64*D+t[:,None]*D+d[None,:],d[None,:]<D,-float("inf"))
        boundary = tl.where(e[:, None] == 0, ell[None, :], -float("inf"))
        m = tl.max(q + tl.maximum(km, boundary) + p[:, None] + pl[:, None], 1)
    tl.store(Shift + qr, tl.where(m == -float("inf"), 0.0, m))
    shift=tl.where(m==-float("inf"),0.,m)
    use_ratio=False
    if KM_CACHE is not None and not EXCEPTION:
        ref=tl.load(P+(b.to(tl.int64)*T+c*64)*HS+sh).to(tl.float32)
        reflo=tl.load(PL+(b.to(tl.int64)*T+c*64)*HS+sh)
        ki=(b.to(tl.int64)*(T//64)+c)*HS+sh
        maximum=tl.load(KM_CACHE+ki*D+d,d<D,0.)
        shift=tl.where(m==-float("inf"),0.,m)
        qe=(q+maximum[None,:])+(p-ref-shift)[:,None]
        valid=d[None,:]<D
        safe=(tl.load(KEY_SAFE+ki)!=0)&(tl.max(tl.max(tl.where(valid,tl.abs(qe),0.),0),0)<60.)
        ai=(b.to(tl.int64)*(T//64)+c)*HQ+h
        tl.store(CHUNK_FLAGS+ai*4+tile,tl.where(safe,2,0))
        if ReuseFactors:
            gap=(ell-maximum)+ref
            moderate=tl.max(tl.where((d<D)&(ell!=-float("inf")),tl.abs(gap),0.),0)<=24.
            use_ratio=safe&moderate
        if safe and QP_CACHE is not None:
            delta,dl=_two_sum(p,-ref)
            delta,de=_two_sum(delta,-shift)
            dl=(dl+de)+(pl-reflo)
            qp=_chunk_scaled_exp(q,maximum[None,:],delta[:,None],dl[:,None])
            tl.store(QP_CACHE+ai*160*D+t[:,None]*D+d[None,:],qp,d[None,:]<D)
            if ReuseFactors and use_ratio and BW_CACHE is not None:
                scale=_exp_terms(ell,-maximum,ref,reflo,0.,0.)
                bw=tl.where(e[:,None]==0,qp*scale[None,:],0.)
                tl.store(BW_CACHE+qr[:,None]*D+d[None,:],bw,d[None,:]<D)
                if BoundaryMass is not None:
                    tl.store(BoundaryMass+qr,tl.sum(bw, 1))
    if BW_CACHE is not None and not use_ratio:
        bw=_exp_terms(tl.where(e[:,None]==0,q,-float("inf")),ell[None,:],p[:,None],-shift[:,None],pl[:,None],0.)
        tl.store(BW_CACHE+qr[:,None]*D+d[None,:],bw,d[None,:]<D)
        if BoundaryMass is not None:
            tl.store(BoundaryMass+qr,tl.sum(bw, 1))




@tr.jit(do_not_specialize=["T"])
def _backward_row_scale(
    Q,K,R,P,PL,E,L,Shift,T,
    HQ:tl.constexpr,HS:tl.constexpr,D:tl.constexpr,BD:tl.constexpr,
    WORK=None,CHUNK_FLAGS=None,KEY_SAFE=None,RQ:tl.constexpr=64,
    BoundaryMass=None,ForwardMass=None,LS:tl.constexpr=0.0,ReuseFactors:tl.constexpr=False,
    IDS=None,COUNTS=None,PACK:tl.constexpr=64,
):
    if IDS is None:
        _backward_row_scale_tile(
            Q,K,R,P,PL,E,L,Shift,T,HQ,HS,D,BD,WORK,CHUNK_FLAGS,KEY_SAFE,RQ,
            BoundaryMass,ForwardMass,LS,ReuseFactors,tl.program_id(0),tl.program_id(1),tl.program_id(2),False,
        )
    else:
        block=tl.program_id(1)
        rows=tl.program_id(0)
        chunks=T//64
        for slot in tl.range(0,tl.load(COUNTS+block),loop_unroll_factor=1):
            head_chunk=tl.load(IDS+block*PACK+slot)
            batch=head_chunk//(chunks*HQ)
            chunk=(head_chunk//HQ)%chunks
            bh=batch*HQ+head_chunk%HQ
            _backward_row_scale_tile(
                Q,K,R,P,PL,E,L,Shift,T,HQ,HS,D,BD,WORK,None,None,RQ,
                BoundaryMass,None,0.0,False,chunk,bh,rows,True,
            )


def _supports_tma(tensor: torch.Tensor) -> bool:
    strides = tensor.stride()
    if strides[-1] != 1 or any(size <= 0 for size in tensor.shape):
        return False
    element_size = tensor.element_size()
    if any(stride * element_size % 16 != 0 for stride in strides[:-1]):
        return False
    return torch.compiler.is_compiling() or type(tensor).__name__ in ("FakeTensor", "FunctionalTensor") or tensor.data_ptr() % 16 == 0


def _common_score_descriptors(arena, q, k, bd):
    B,T,HQ,D=q.shape
    HS=k.shape[2]
    N=T//64
    nb=T*HQ*D
    np=N*HQ*160*D
    nf=N*HQ*160
    nk=T*HS*D
    nm=N*HS*D
    stride=arena.stride(0)
    qv=arena.as_strided((B,N,HQ,64,D),(stride,HQ*160*D,160*D,D,1),nb)
    kv=arena.as_strided((B,N,HS,64,D),(stride,HS*64*D,64*D,D,1),nb+2*np+nf+nk+nm)
    if not (_supports_tma(qv) and _supports_tma(kv)):
        return None, None
    return TensorDescriptor.from_tensor(qv,[1,1,1,64,bd]),TensorDescriptor.from_tensor(kv,[1,1,1,64,bd])


def _recompute_readout_statistics(
    q, k, route, prefix, epoch, ell, prefix_low, key_statistics, blend=None,
    forward_mass=None, log_scale=0.0, *, pair_precision='nine', pack_pairs=True,
):
    B, T, HQ, D = q.shape
    HS = k.shape[2]
    n = T // 64
    la = torch.empty((B, n, HQ, 64, 64), device=q.device, dtype=torch.float32)
    arena, key_safe = key_statistics
    inter_flags = torch.empty((B,n,HQ,4),device=q.device,dtype=torch.int32)
    shift = torch.empty((B, T, HQ), device=q.device, dtype=torch.float32)
    den = torch.empty_like(shift)
    boundary_mass=torch.empty_like(shift)
    bd = max(16, tr.next_power_of_2(D))
    _backward_row_scale[(n, B * HQ, 4)](
        q,
        k,
        route,
        prefix,
        prefix_low,
        epoch,
        ell,
        shift,
        T,
        HQ,
        HS,
        D,
        bd,
        num_warps=_ROW_GRAD_WARPS, WORK=arena, CHUNK_FLAGS=inter_flags, KEY_SAFE=key_safe, RQ=16, BoundaryMass=boundary_mass, ForwardMass=forward_mass, LS=log_scale, ReuseFactors=_REUSE_ROW_FACTORS, IDS=None, COUNTS=None, PACK=64,
    )
    packed_pairs = None
    if pack_pairs:
        pack = 64
        blocks = host_cdiv(n * B * HQ,pack)
        ids = torch.empty((blocks,pack),device=q.device,dtype=torch.int32)
        counts = torch.empty((blocks,),device=q.device,dtype=torch.int32)
        _pack_pair_exceptions[(blocks,)](inter_flags,ids,counts,n*B*HQ,pack,num_warps=4)
        if forward_mass is not None:
            _backward_row_scale[(64//_EXCEPTION_SCALE_ROWS,blocks)](
                q,k,route,prefix,prefix_low,epoch,ell,shift,T,HQ,HS,D,bd,
                WORK=arena,RQ=_EXCEPTION_SCALE_ROWS,BoundaryMass=boundary_mass,
                IDS=ids,COUNTS=counts,PACK=pack,num_warps=8,
            )
        use_tma, pair_warps, pair_stages = _PRECISE_PAIR_FEED
        sq=sk=None
        if use_tma:
            sq,sk=_common_score_descriptors(arena,q,k,bd)
        _backward_pair_logs_inter[(1,n,B*HQ)](
            q,k,route,prefix,prefix_low,epoch,la,shift,T,HQ,HS,D,bd,
            WORK=arena,FLAGS=inter_flags,
            SCORE_PRECISION=pair_precision,Den=den, BoundaryMass=boundary_mass,
            SCHEDULE=1,QV=sq,KV=sk,num_warps=pair_warps,num_stages=pair_stages,
        )
        _backward_pair_logs_inter[(10,blocks)](
            q,k,route,prefix,prefix_low,epoch,la,shift,T,HQ,HS,D,bd,
            WORK=arena,FLAGS=inter_flags,
            SCHEDULE=2,IDS=ids,COUNTS=counts,PACK=pack,num_warps=4,num_stages=3,
        )
        packed_pairs = (ids,counts)
    else:
        _backward_pair_logs_inter[(10, n, B * HQ)](
            q,
            k,
            route,
            prefix,
            prefix_low,
            epoch,
            la,
            shift,
            T,
            HQ,
            HS,
            D,
            bd,
            num_warps=4 if D >= 64 else 2,
            num_stages=3,
            WORK=arena, FLAGS=inter_flags, SCORE_PRECISION=pair_precision,
            Den=den, BoundaryMass=boundary_mass,
            QV=None, KV=None, SCHEDULE=0, IDS=None, COUNTS=None, PACK=64,
        )
    packed = blend.packed_rows if blend else None
    _backward_denominator[(4, T // 64, B * HQ)](
        la,
        shift,
        den,
        T,
        HQ,
        HS,
        16,
        num_warps=_DEN_GRAD_WARPS,
        CHUNK_FLAGS=inter_flags, BoundaryMass=boundary_mass,
        TL=blend.attention_log if blend else None, GO=blend.grad_output if blend else None,
        LU=blend.linear_grad if blend else None, TU=blend.attention_grad if blend else None,
        TR=blend.log_grad if blend else None, Exponent=blend.value_exponent if blend else None,
        V=blend.grad_output.shape[-1] if blend else 1,
        BV=tr.next_power_of_2(blend.grad_output.shape[-1]) if blend else 1,
        LS=blend.log_scale if blend else 0., N=blend.attention_log.numel() if blend else 1,
        PO=packed.output if packed else None, PM=packed.row_max if packed else None,
        PG=packed.masked if packed else None, PD=packed.delta if packed else None,
        PQ=packed.dq if packed else None,
        PT=packed.output.shape[1] if packed else 0, QD=packed.dq.shape[-1] if packed else 1,
        LW=blend.linear_weight if blend else None,
    )
    return la, shift, den, arena, inter_flags, packed_pairs


@triton.jit(do_not_specialize=["C"])
def chunk_log_state_bwd_kernel_boundary(
    boundary_mean,
    boundary_log_mass,
    local_mean,
    local_log_mass,
    chunk_last_gate,
    direct_u,
    direct_r,
    local_u,
    local_c,
    transition_old_r,
    C,
    HS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    R_GROUPS: tl.constexpr = 0,
    R_PARTS: tl.constexpr = 0,
    R_GROUP_BLOCK: tl.constexpr = 1,
    R_PART_BLOCK: tl.constexpr = 1,
):
    """Reverse-scan normalized chunk-boundary cotangents in FP32."""

    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BV)
    lane_present = lane < V
    rows_per_batch = HS * K
    batch = row // rows_per_batch
    head_feature = row % rows_per_batch
    head = head_feature // K

    # The fused prefill has no differentiable final state, so its terminal
    # boundary cotangent is identically zero.
    u = tl.zeros((BV,), dtype=tl.float32)
    r = 0.0

    for chunk in range(C - 1, -1, -1):
        state_row = ((batch * C + chunk) * rows_per_batch + head_feature).to(tl.int64)
        state_offset = state_row * V + lane

        boundary_log = tl.load(boundary_log_mass + state_row).to(tl.float32)
        gate = tl.load(chunk_last_gate + (batch * C + chunk) * HS + head).to(tl.float32)
        local_log = tl.load(local_log_mass + state_row).to(tl.float32)

        boundary_present = (boundary_log != -float("inf")) & (gate != -float("inf"))
        local_present = local_log != -float("inf")
        both_present = boundary_present & local_present
        gap = (boundary_log - local_log) + gate
        boundary_is_maximum = gap >= 0.0
        safe_smaller_delta = tl.where(both_present, -tl.abs(gap), 0.0)
        smaller_mass = libdevice.exp(safe_smaller_delta)
        small_probability = smaller_mass / (1.0 + smaller_mass)
        large_probability = 1.0 - small_probability
        boundary_weight = tl.where(
            both_present,
            tl.where(
                boundary_is_maximum,
                large_probability,
                small_probability,
            ),
            0.0,
        )
        local_weight = tl.where(
            both_present,
            tl.where(
                boundary_is_maximum,
                small_probability,
                large_probability,
            ),
            0.0,
        )
        boundary_weight = tl.where(
            boundary_present & ~local_present,
            1.0,
            boundary_weight,
        ).to(tl.float32)
        local_weight = tl.where(
            local_present & ~boundary_present,
            1.0,
            local_weight,
        ).to(tl.float32)

        tl.store(
            local_u + state_offset,
            local_weight * u,
            mask=lane_present,
        )
        boundary_value = tl.load(
            boundary_mean + state_offset,
            mask=lane_present,
            other=0.0,
        ).to(tl.float32)
        local_value = tl.load(
            local_mean + state_offset,
            mask=lane_present,
            other=0.0,
        ).to(tl.float32)
        dot_delta = _sum_products(u, boundary_value - local_value, 0)

        child_c = local_weight * (r - boundary_weight * dot_delta)
        old_r = boundary_weight * (r + local_weight * dot_delta)

        old_r = tl.where(boundary_present & ~local_present, r, old_r)
        old_r = tl.where(boundary_present, old_r, 0.0)

        tl.store(local_c + state_row, child_c)
        tl.store(transition_old_r + state_row, old_r)

        direct_u_value = tl.load(
            direct_u + state_offset,
            mask=lane_present,
            other=0.0,
        ).to(tl.float32)
        if R_GROUPS:
            q_group = tl.arange(0, R_GROUP_BLOCK)
            part = tl.arange(0, R_PART_BLOCK)
            q_head = head * R_GROUPS + q_group
            offset = ((((batch * C + chunk) * HS * R_GROUPS + q_head[:, None]) * R_PARTS
                       + part[None, :]) * K + head_feature % K)
            partial = tl.load(direct_r + offset,
                              (q_group[:, None] < R_GROUPS) & (part[None, :] < R_PARTS), 0.0)
            direct_r_value = tl.sum(tl.sum(partial, 1), 0)
        else:
            direct_r_value = tl.load(direct_r + state_row).to(tl.float32)
        u = boundary_weight * u + direct_u_value
        r = old_r + direct_r_value


@torch.no_grad()
def chunk_log_state_bwd_boundary(
    boundary_mean: torch.Tensor,
    boundary_log_mass: torch.Tensor,
    local_mean: torch.Tensor,
    local_log_mass: torch.Tensor,
    chunk_last_gate: torch.Tensor,
    direct_u: torch.Tensor,
    direct_r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the local mean/center and transition-gate cotangents."""

    B, C, HS, K, V = boundary_mean.shape
    BV = host_next_power_of_2(V)
    if BV > 128:
        raise ValueError("boundary VJP scan supports at most 128 value lanes")

    (
        boundary_mean,
        boundary_log_mass,
        local_mean,
        local_log_mass,
        chunk_last_gate,
        direct_u,
        direct_r,
    ) = (
        value.contiguous()
        for value in (
            boundary_mean,
            boundary_log_mass,
            local_mean,
            local_log_mass,
            chunk_last_gate,
            direct_u,
            direct_r,
        )
    )
    local_u = torch.empty_like(boundary_mean)
    local_c = torch.empty_like(boundary_log_mass)
    transition_old_r = torch.empty_like(boundary_log_mass)
    groups = direct_r.shape[2] // HS if direct_r.ndim == 5 else 0
    parts = direct_r.shape[3] if groups else 0
    chunk_log_state_bwd_kernel_boundary[(B * HS * K,)](
        boundary_mean,
        boundary_log_mass,
        local_mean,
        local_log_mass,
        chunk_last_gate,
        direct_u,
        direct_r,
        local_u,
        local_c,
        transition_old_r,
        C,
        HS=HS,
        K=K,
        V=V,
        BV=BV,
        R_GROUPS=groups,
        R_PARTS=parts,
        R_GROUP_BLOCK=host_next_power_of_2(max(1, groups)),
        R_PART_BLOCK=host_next_power_of_2(max(1, parts)),
        num_warps=_STATE_SCAN_WARPS[0],
    )
    transition_gate = torch.sum(
        transition_old_r,
        dim=-1,
        dtype=torch.float32,
    )
    return local_u, local_c, transition_gate


@triton.jit(do_not_specialize=["T"])
def chunk_log_state_bwd_kernel_dA_boundary(
    V,
    S,
    E,
    DQ,
    DR,
    LA,
    G,
    DG,
    SHIFT,
    DEN,
    RR,
    TM,
    TL,
    TR,
    LS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    T,
    HQ: tl.constexpr,
    HS: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
    BQ: tl.constexpr,
    WORK=None,
    Exponent=None,
    OutputGrad=None,
    ValueScale=None):
    chunk, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // HQ, bh % HQ
    sh = h // (HQ // HS)
    BW,_,_,_,_,_,_=_readout_arena_views(WORK,b,T,HQ,HS,D)
    split = tl.program_id(2)
    t, j, v, d = (
        split * BQ + tl.arange(0, BQ),
        tl.arange(0, 64),
        tl.arange(0, BV),
        tl.arange(0, BD),
    )
    qr = (b.to(tl.int64) * T + chunk * 64 + t) * HQ + h
    kr = (b.to(tl.int64) * T + chunk * 64 + j) * HS + sh
    anchor = tl.load(
        V + ((b.to(tl.int64) * T + chunk * 64) * HS + sh) * DV + v, v < DV, 0.0
    ).to(tl.float32)
    anchor=_scale_loaded_value(anchor,ValueScale,b*HS+sh)
    # Center before contracting; derivative-only, with no changes to forward.
    ix = (
        ((b.to(tl.int64) * (T // 64) + chunk) * HQ + h) * 4096
        + t[:, None] * 64
        + j[None, :]
    )
    shift, den = tl.load(SHIFT + qr), tl.load(DEN + qr)
    inv = tl.where(den > 0.0, libdevice.div_rn(1.0, tl.where(den > 0.0, den, 1.0)), 0.0)
    pw = tl.load(LA + ix, j[None, :] <= t[:, None], 0.0) * inv[:, None]
    out = tl.load(S + ix)
    dot = tl.load(DQ + qr[:,None]*D+d[None,:], d[None,:]<D, 0.0)
    pr = (b.to(tl.int64) * T + chunk * 64 + t) * HS + sh
    epoch = tl.load(E + pr)
    bw = tl.load(BW + qr[:, None] * D + d[None, :], d[None, :] < D, 0.0) * inv[:, None]
    mass = tl.sum(pw, 1) + tl.sum(bw, 1)
    safe_mass = tl.where(mass > 0.0, mass, 1.0)
    weighted_score = (tl.sum(pw*out,1)+tl.sum(bw*dot,1))/safe_mass
    if TM is not None:
        retained_log = tl.load(TL + qr)
        linear, pt = _blend_weights_backward(retained_log, shift, den, LS, EMPTY_SHORTCUT=True)
        target = tl.full((BQ,), 0.0, tl.float32)
        if tl.sum((retained_log != -float("inf")).to(tl.int32), 0) != 0:
            attention_mean = tl.load(TM + qr[:, None] * DV + v[None, :], v[None, :] < DV, 0.0)
            if Exponent is not None:
                ex=tl.load(Exponent+b*HS+sh)
                factor=((127+ex)<<23).to(tl.float32,bitcast=True)
                attention_mean=_mul_rn(attention_mean.to(tl.float32),factor)
            raw_grad = tl.load(OutputGrad + qr[:, None] * DV + v[None, :], v[None, :] < DV, 0.0).to(tl.float32)
            if Exponent is not None:
                inverse = ((127 - ex) << 23).to(tl.float32, bitcast=True)
                raw_grad = _mul_rn(raw_grad, inverse)
            attention_score = _mul_rn(
                linear,
                _sum_products(raw_grad, attention_mean, 1) - _sum_products(raw_grad, anchor[None, :], 1),
            )
            target = _mul_rn(pt, weighted_score - attention_score)
        tl.store(TR + qr, -target)
    else:
        target = tl.load(RR + qr) if RR is not None else tl.full((BQ,), 0.0, tl.float32)
    correction = target / safe_mass - weighted_score
    out += correction[:, None]
    dot += correction[:, None]
    # Compensate the FP32 centering residual before gate accumulation.
    residual = (target-(tl.sum(pw*out,1)+tl.sum(bw*dot,1)))/safe_mass
    out += residual[:, None]
    dot += residual[:, None]
    tl.store(S + ix, out)
    pair, boundary = pw * out, bw * dot
    tl.store(DQ + qr[:, None] * D + d[None, :], boundary, d[None, :] < D)
    tl.store(
        DR
        + (((b.to(tl.int64) * (T // 64) + chunk) * HQ + h) * (64 // BQ) + split) * D
        + d,
        tl.sum(boundary, 0),
        d < D,
    )
    # A gate affects exactly the edges crossing it. Sum those edges directly
    # instead of subtracting large row/column totals and then reverse-scanning.
    prefix = tl.cumsum(pair,1)
    index = tl.broadcast_to(tl.maximum(j - 1, 0)[None, :], (BQ, 64))
    exclusive = tl.where(j[None, :] > 0, tl.gather(prefix, index, 1), 0.0)
    crosses = (t[:, None] >= j[None, :]) & (epoch[:, None] == tl.load(E + kr)[None, :])
    boundary_total = tl.sum(boundary,1)
    dg = tl.sum(tl.where(crosses,exclusive+boundary_total[:,None],0.),0)
    gate = tl.load(G + kr)
    tl.store(
        DG
        + (((b.to(tl.int64) * (T // 64) + chunk) * HQ + h) * (64 // BQ) + split) * 64
        + j,
        tl.where(gate == -float("inf"), 0.0, dg),
    )


@g.jit(do_not_specialize=["T"])
def chunk_log_state_bwd_kernel_dqk_intra_tile(
    Q,
    K,
    P,
    PL,
    E,
    R,
    Z,
    S,
    DQ,
    DK,
    SHIFT,
    DEN,
    T,
    HQ: l.constexpr,
    HS: l.constexpr,
    D: l.constexpr,
    FD: l.constexpr,
    LAYOUT: l.constexpr,
    FLAGS=None, FITER: l.constexpr=2 ,
    c=0,qi=0,head_base=0,
):
    L: l.constexpr = LAYOUT
    # Feature/query/key axes, with feature lanes contiguous for Q/K accesses.
    F: l.constexpr = SliceLayout(1, SliceLayout(2, L))
    QT: l.constexpr = SliceLayout(0, SliceLayout(2, L))
    KT: l.constexpr = SliceLayout(0, SliceLayout(1, L))
    bh = head_base
    if FLAGS is not None:
        if l.load(FLAGS+((bh//HQ*(T//64)+c)*HQ+bh%HQ)*4+qi)!=0:
            return
    for feature_part in tl.range(0, FITER, loop_unroll_factor=1, disable_licm=True):
        d=(l.program_id(0)*FITER+feature_part)*FD+l.arange(0,FD,layout=F)
        b = bh // HQ
        h = bh % HQ
        sh = h // (HQ // HS)
        t = qi * 16 + l.arange(0, 16, layout=QT)
        j = qi * 16 + l.arange(0, 16, layout=KT)
        qr = (b * T + c * 64 + t) * HQ + h
        kr = (b * T + c * 64 + j) * HS + sh
        q = l.load(Q + qr[None, :] * D + d[:, None], d[:, None] < D, -float("inf"))
        kd = l.convert_layout(d, SliceLayout(1, SliceLayout(1, L)))
        k = l.load(K + kr[None, :] * D + kd[:, None], kd[:, None] < D, -float("inf"))
        pq = l.load(P + (b * T + c * 64 + t) * HS + sh).to(l.float32)
        pk = l.load(P + kr).to(l.float32)
        eq = l.load(E + (b * T + c * 64 + t) * HS + sh)
        ek = l.load(E + kr)
        route = l.load(R + kr)
        z = l.load(Z + qr)
        safe = l.load(SHIFT + qr)
        den = l.load(DEN + qr)
        inv = l.where(den > 0, 1.0 / l.where(den > 0, den, 1.0), 0.0)
        # Put token vectors into the query/key slice of the 3D tensor.
        tq = l.convert_layout(t, SliceLayout(1, SliceLayout(0, L)))
        kj = l.convert_layout(j, SliceLayout(0, SliceLayout(0, L)))
        pqr = l.convert_layout(pq, SliceLayout(1, SliceLayout(0, L)))
        pkr = l.convert_layout(pk, SliceLayout(0, SliceLayout(0, L)))
        eqr = l.convert_layout(eq, SliceLayout(1, SliceLayout(0, L)))
        ekr = l.convert_layout(ek, SliceLayout(0, SliceLayout(0, L)))
        rr = l.convert_layout(route, SliceLayout(0, SliceLayout(0, L)))
        zz = l.convert_layout(z, SliceLayout(1, SliceLayout(0, L)))
        present = (
            (tq[:, None] >= kj[None, :])
            & (eqr[:, None] == ekr[None, :])
            & rr[None, :]
            & (zz[:, None] != -float("inf"))
        )
        qlow = l.load(PL + (b * T + c * 64 + t) * HS + sh)
        klow = l.load(PL + kr)
        qlow = l.convert_layout(qlow, SliceLayout(1, SliceLayout(0, L)))
        klow = l.convert_layout(klow, SliceLayout(0, SliceLayout(0, L)))
        w = l.where(
            present[None, :, :],
            _gl_exp_terms(
                l.where(present[None, :, :], q[:, :, None], -float("inf")),
                k[:, None, :],
                pqr[:, None][None, :, :],
                -pkr[None, :][None, :, :],
                -safe[None, :, None],
                (qlow[:, None] - klow[None, :])[None, :, :],
            ),
            0.0,
        )
        w = (w.to(l.float32) * inv[None, :, None]).to(l.float32)
        ai = ((b * (T // 64) + c) * HQ + h) * 4096 + tq[:, None] * 64 + kj[None, :]
        dw = w * l.load(S + ai).to(l.float32)[None, :, :]
        base = (((b * (T // 64) + c) * HQ + h) * 16 + qi * 4 + qi) * 16 * D
        l.store(
            DQ + base + (t - qi * 16)[None, :] * D + d[:, None],
            l.sum(dw, 2),
            d[:, None] < D,
        )
        l.store(
            DK + base + (j - qi * 16)[None, :] * D + kd[:, None],
            l.sum(dw, 1),
            kd[:, None] < D,
        )


@g.jit(do_not_specialize=["T"])
def chunk_log_state_bwd_kernel_dqk_intra(
    Q,
    K,
    P,
    PL,
    E,
    R,
    Z,
    S,
    DQ,
    DK,
    SHIFT,
    DEN,
    T,
    HQ: l.constexpr,
    HS: l.constexpr,
    D: l.constexpr,
    FD: l.constexpr,
    FLAGS=None, FITER: l.constexpr=2 ,
    IDS=None,COUNTS=None,PACK:l.constexpr=64,
):
    LAYOUT: l.constexpr = BlockedLayout([1, 1, 1], [4, 4, 2], [1, 1, 2], [0, 2, 1])
    if IDS is None:
        ci=l.program_id(1)
        chunk_log_state_bwd_kernel_dqk_intra_tile(Q,K,P,PL,E,R,Z,S,DQ,DK,SHIFT,DEN,T,HQ,HS,D,FD,LAYOUT,FLAGS,FITER,ci//4,ci%4,l.program_id(2))
    else:
        block=l.program_id(1)
        for slot in tl.range(0,l.load(COUNTS+block),loop_unroll_factor=1):
            task=l.load(IDS+block*PACK+slot)
            ai=task//4
            b=ai//((T//64)*HQ)
            c=(ai//HQ)%(T//64)
            bh=b*HQ+ai%HQ
            chunk_log_state_bwd_kernel_dqk_intra_tile(Q,K,P,PL,E,R,Z,S,DQ,DK,SHIFT,DEN,T,HQ,HS,D,FD,LAYOUT,None,FITER,c,task%4,bh)

def _export_backward_diagonal(
    q: torch.Tensor, k: torch.Tensor, p: torch.Tensor, prefix_low: torch.Tensor,
    e: torch.Tensor, route: torch.Tensor, z: torch.Tensor, score: torch.Tensor,
    qp: torch.Tensor, kp: torch.Tensor, shift: torch.Tensor, den: torch.Tensor,
    flags: torch.Tensor, ids: torch.Tensor | None, counts: torch.Tensor | None, pack: int,
) -> None:
    batch, length, query_heads, width = q.shape
    grid = (
        (host_cdiv(width, 16), counts.numel())
        if counts is not None else (host_cdiv(width, 16), (length // 64) * 4, batch * query_heads)
    )
    chunk_log_state_bwd_kernel_dqk_intra[grid](
        q, k, p, prefix_low, e, route, z, score, qp, kp, shift, den,
        length, query_heads, k.shape[2], width, 8,
        num_warps=2, maxnreg=None, FLAGS=flags, IDS=ids, COUNTS=counts, PACK=pack, FITER=2,
    )


_export_backward_diagonal_op = torch.library.custom_op(
    "ark::export_backward_diagonal", _export_backward_diagonal, mutates_args={"qp", "kp"},
)


@_export_backward_diagonal_op.register_fake
def _export_backward_diagonal_fake(q, k, p, prefix_low, e, route, z, score, qp, kp,
                                   shift, den, flags, ids, counts, pack):
    return None


@triton.jit
def _pack_diagonal_tasks(Flags,Ids,Counts,Total,Pack:tl.constexpr):
    block=tl.program_id(0)
    tasks=block*Pack+tl.arange(0,Pack)
    active=(tasks<Total)&(tl.load(Flags+tasks,tasks<Total,2)==0)
    dst=tl.cumsum(active.to(tl.int32),0)-1
    tl.store(Ids+block*Pack+dst,tasks,active)
    tl.store(Counts+block,tl.sum(active.to(tl.int32),0))




@tr.jit(do_not_specialize=["T"])
def chunk_log_state_bwd_kernel_summary_dk(
    U,
    R,
    V,
    P,
    Output,
    T,
    HS: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    BF: tl.constexpr,
    VK: tl.constexpr = 16, UV=None, VV=None, PIPE:tl.constexpr=0, PREC:tl.constexpr="tf32x3",ValueScale=None,
):
    x = tl.program_id(0)
    chunks = T // 64
    nf = tl.cdiv(D, BF)
    fi = x % nf
    bhc = x // nf
    ch = bhc % chunks
    bh = bhc // chunks
    b = bh // HS
    h = bh % HS
    f = fi * BF + tl.arange(0, BF)
    t = tl.arange(0, 64)
    st = ((b * chunks + ch) * HS + h) * D + f
    score = tl.full((BF, 64), 0.0, tl.float32)
    for block in tl.range(0,tl.cdiv(DV, VK),num_stages=PIPE):
        lanes = block * VK + tl.arange(0, VK)
        anchor = tl.load(
            V + ((b * T + ch * 64) * HS + h) * DV + lanes, lanes < DV, 0.0
        ).to(tl.float32)
        if UV is not None:
            u = UV.load([b,ch,h,fi*BF,block*VK]).reshape(BF,VK)
            vv = VV.load([b,ch*64,h,block*VK]).reshape(64,VK).T
        else:
            u = tl.load(
                U + st[:, None] * DV + lanes[None, :],
                (f[:, None] < D) & (lanes[None, :] < DV),
                0.0,
            )
            vv = tl.load(
                V + ((b * T + ch * 64 + t[None, :]) * HS + h) * DV + lanes[:, None],
                lanes[:, None] < DV,
                0.0,
            ).to(tl.float32)
        val=_scale_loaded_value(vv,ValueScale,b*HS+h)
        center=_scale_loaded_value(anchor,ValueScale,b*HS+h)
        part=dot_with_precision(u,val-center[:,None],PREC)
        score += part
    ix = (((b * chunks + ch) * HS + h) * 64 + t[None, :]) * D + f[:, None]
    p = tl.load(P + ix, f[:, None] < D, 0.0).to(tl.float32)
    mass = tl.sum(p, 1)
    p = libdevice.div_rn(p, tl.where(mass > 0, mass, 1.0)[:, None])
    mean_score = _sum_products(p, score, 1)
    rr = tl.load(R + st, f < D, 0.0).to(tl.float32)
    centered = score - mean_score[:, None] + rr[:, None]
    mass = tl.sum(p, 1)
    for _ in tl.static_range(2):
        correction = (rr - _sum_products(p, centered, 1)) / tl.where(
            mass > 0, mass, 1.0
        )
        centered += correction[:, None]
    summary_grad = p * centered
    tl.store(Output+ix,summary_grad,f[:,None]<D)


@tr.jit(do_not_specialize=["T"])
def chunk_log_state_bwd_kernel_dv_boundary(
    LA,
    U,
    DKV,
    DU,
    DEN,
    T,
    HQ: tl.constexpr,
    HS: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    FP32_VALUES: tl.constexpr,
    WORK=None,
    DV_PRECISION:tl.constexpr="tf32x3",
    PIPE:tl.constexpr=0, NORMALIZE_U:tl.constexpr=False, LW=None, Exp=None, RAW_U:tl.constexpr=False, STATE_PREC:tl.constexpr='tf32x3', TILE_FIRST:tl.constexpr=False,
):
    if TILE_FIRST:
        tile,c,bh=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    else:
        c,bh,tile=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    G: tl.constexpr = HQ // HS
    b, sh = bh // HS, bh % HS
    first = sh * G
    BW,_,_,_,_,_,_ = _readout_arena_views(WORK,b,T,HQ,HS,D)
    t = tl.arange(0, 64)
    d = tl.arange(0, BD)
    v = tile * BV + tl.arange(0, BV)
    frame = b.to(tl.int64) * (T // 64) + c
    token = b.to(tl.int64) * T + c * 64
    dv_total = tl.full((64, BV), 0.0, tl.float32)
    du_total = tl.full((BD, BV), 0.0, tl.float32)
    out_scale = _load_cotangent_scale(Exp,b*HS+sh) if RAW_U else 1.0
    for group in tl.range(0, G, loop_unroll_factor=1,num_stages=PIPE):
        qh = first + group
        qr = (token + t) * HQ + qh
        u = tl.load(U + qr[:, None] * DV + v[None, :], v[None, :] < DV, 0).to(tl.float32)
        ai = (frame * HQ + qh) * 4096 + t[:, None] * 64 + t[None, :]
        den = tl.load(DEN + qr)
        safe_den = tl.where(den > 0, den, 1.0)
        inv = tl.where(den > 0, tl.div_rn(1.0, safe_den) if FP32_VALUES else 1.0 / safe_den, 0.0)
        if LW is not None:
            if not RAW_U:
                u = _mul_rn(u, _load_cotangent_scale(Exp,b*HS+sh))
            inv = _mul_rn(inv, tl.load(LW+qr))
        if NORMALIZE_U and not FP32_VALUES:
            u = u * inv[:, None]
        if DKV is not None:
            a = tl.load(LA + ai, t[None, :] <= t[:, None], 0.0)
            if FP32_VALUES:
                a = tl.where(den[:, None] > 0, tl.div_rn(a, safe_den[:, None]), 0.0)
                dv_total += dot_with_precision(tl.trans(a), u, "tf32")
            else:
                if not NORMALIZE_U:
                    a = a * inv[:, None]
                dv_total += dot_with_precision(tl.trans(a), u, DV_PRECISION)
        if DU is not None:
            w = tl.load(BW + qr[:, None] * D + d[None, :], d[None, :] < D, 0.0)
            if not NORMALIZE_U or FP32_VALUES:
                w *= inv[:, None]
            du_total += (tl.dot(tl.trans(w), u, input_precision="ieee")
                         if FP32_VALUES else dot_with_precision(tl.trans(w), u, STATE_PREC))
    if RAW_U:
        dv_total = _mul_rn(dv_total,out_scale)
        du_total = _mul_rn(du_total,out_scale)
    if DKV is not None:
        value_row = (token + t) * HS + sh
        tl.store(DKV + value_row[:, None] * DV + v[None, :], dv_total, v[None, :] < DV)
    if DU is not None:
        outst = (frame * HS + sh) * D + d
        tl.store(DU + outst[:, None] * DV + v[None, :], du_total,
                 (d[:, None] < D) & (v[None, :] < DV))


@tr.jit(do_not_specialize=["T"])
def chunk_log_state_bwd_kernel_dqk_inter_tile(
    Q,
    S,
    DQ,
    DK,
    DEN,
    T,
    HQ: tl.constexpr,
    HS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    WORK=None,
    FLAGS=None,
    GRAD_PRECISION:tl.constexpr="tf32",
    QBOUND=None, ROW=None, DQOUT=None, NEG:tl.constexpr=False, BR:tl.constexpr=64 ,
    tile=0, chunk=0, bh=0, SCHEDULE:tl.constexpr=0, REUSE_QPROB:tl.constexpr=False,
):
    # Each block owns one 16x16 pair tile; diagonal blocks have a separate producer.
    pair = tile
    qi = tl.where(pair<1,0,tl.where(pair<3,1,tl.where(pair<6,2,3)))
    kj = pair - qi * (qi + 1) // 2
    b = bh // HQ
    h = bh % HQ
    sh = h // (HQ // HS)
    _,QSAVE,KSAVE,FSAVE,_,KMAX,KCOMMON=_readout_arena_views(WORK,b,T,HQ,HS,D)
    t = qi * 16 + tl.arange(0, 16)
    j = kj * 16 + tl.arange(0, 16)
    d = tl.arange(0, BD)
    ai = (b.to(tl.int64) * (T // 64) + chunk) * HQ + h
    if SCHEDULE != 2 and FLAGS is not None:
        if tl.load(FLAGS+ai*4)==2:
            if pair<2*(64//BR):
                ki=(b.to(tl.int64)*(T//64)+chunk)*HS+sh
                _chunk_pair_grad_core(QSAVE,KCOMMON,S,DEN,FLAGS,DK,T,HQ,D,BD,
                                      GRAD_PRECISION, ki, 64,BR=BR,c=chunk,bh=bh,part=pair,QUERY_ONLY=SCHEDULE==1,
                                      QBOUND=QBOUND,Q=Q,ROW=ROW,DQOUT=DQOUT,NEG=NEG,KEYMAX=KMAX if REUSE_QPROB else None, KINDEX=ki)
            return
    if SCHEDULE == 1:
        return
    if qi==kj:
        if tl.load(FLAGS+ai*4+qi)==0:
            return
    saved_base = (ai * 10 + pair) * 16 * D
    qp = tl.load(QSAVE + saved_base + tl.arange(0,16)[:,None] * D + d[None,:], d[None,:] < D, 0.0)
    kp = tl.load(KSAVE + saved_base + tl.arange(0,16)[None,:] * D + d[:,None], d[:,None] < D, 0.0)
    den = tl.load(DEN + ((b * T + chunk * 64 + t) * HQ + h))
    inv = tl.where(den > 0, 1.0 / tl.where(den > 0, den, 1.0), 0.0)
    factor = tl.load(FSAVE + (ai * 10 + pair) * 16 + tl.arange(0,16)) * inv
    ds = (
        tl.load(S + ai * 4096 + t[:, None] * 64 + j[None, :]).to(tl.float32)
        * factor[:, None]
    ).to(tl.float32)
    if qi == kj:
        ds = tl.where(t[:, None] >= j[None, :], ds, 0.)
    dq = qp * dot_with_precision(ds, tl.trans(kp), "tf32")
    dk = tl.trans(kp) * dot_with_precision(tl.trans(ds), qp, "tf32")
    base = (ai * 16 + qi * 4 + kj) * 16 * D
    if DQ is not None:
        tl.store(DQ + base + tl.arange(0, 16)[:, None] * D + d[None, :], dq, d[None, :] < D)
    if DK is not None:
        tl.store(DK + base + tl.arange(0, 16)[:, None] * D + d[None, :], dk, d[None, :] < D)


@triton.jit(do_not_specialize=["T"])
def chunk_log_state_bwd_kernel_dqk_inter(
    Q,
    S,
    DQ,
    DK,
    DEN,
    T,
    HQ: tl.constexpr,
    HS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    WORK=None,
    FLAGS=None,
    GRAD_PRECISION:tl.constexpr="tf32",
    QBOUND=None, ROW=None, DQOUT=None, NEG:tl.constexpr=False, BR:tl.constexpr=64 ,
    SCHEDULE:tl.constexpr=0, IDS=None, COUNTS=None, PACK:tl.constexpr=64, REUSE_QPROB:tl.constexpr=False,
):
    tile=tl.program_id(0)
    if SCHEDULE == 2:
        block=tl.program_id(1)
        for slot in tl.range(0,tl.load(COUNTS+block),loop_unroll_factor=1):
            ai=tl.load(IDS+block*PACK+slot)
            b=ai//((T//64)*HQ)
            chunk=(ai//HQ)%(T//64)
            bh=b*HQ+ai%HQ
            chunk_log_state_bwd_kernel_dqk_inter_tile(Q,S,DQ,DK,DEN,T,HQ,HS,D,BD,WORK,FLAGS,GRAD_PRECISION,QBOUND,ROW,DQOUT,NEG,BR,tile,chunk,bh,SCHEDULE,REUSE_QPROB)
    else:
        chunk=tl.program_id(1)
        bh=tl.program_id(2)
        chunk_log_state_bwd_kernel_dqk_inter_tile(Q,S,DQ,DK,DEN,T,HQ,HS,D,BD,WORK,FLAGS,GRAD_PRECISION,QBOUND,ROW,DQOUT,NEG,BR,tile,chunk,bh,SCHEDULE,REUSE_QPROB)



@triton.jit(do_not_specialize=["T"])
def _shared_key_adjoint(Score, Query, Scores, Den, Flags, Work, Output, T,
                        HQ:tl.constexpr,HS:tl.constexpr,D:tl.constexpr,
                        BR:tl.constexpr,BD:tl.constexpr,PREC:tl.constexpr,PIPE:tl.constexpr):
    chunk,bh,block=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    batch,sh=bh//HS,bh%HS
    feature_blocks:tl.constexpr=tl.cdiv(D,BD)
    first_token=block//feature_blocks*BR
    first_feature=block%feature_blocks*BD
    token=first_token+tl.arange(0,BR)
    query_token=tl.arange(0,64)
    feature=first_feature+tl.arange(0,BD)
    frame=batch.to(tl.int64)*(T//64)+chunk
    base=(batch.to(tl.int64)*T+chunk*64+query_token)*HQ
    acc=tl.full((BR,BD),0.,tl.float32)
    has_key = tl.full((), False, tl.int1)
    _,query_factors,_,_,_,_,key=_readout_arena_views(Work,batch,T,HQ,HS,D)
    for group in tl.range(0,HQ//HS,loop_unroll_factor=1,num_stages=PIPE):
        h=sh*(HQ//HS)+group
        if tl.load(Flags+(frame*HQ+h)*4)==2:
            has_key = True
            den=tl.load(Den+base+h)
            inv=tl.where(den>0.,1./tl.where(den>0.,den,1.),0.)
            if Score is not None:
                score=Score.load([batch,chunk,h,0,first_token]).reshape(64,BR).T
                query=Query.load([batch,chunk,h,0,first_feature]).reshape(64,BD)
            else:
                frame_head=frame*HQ+h
                offset=frame_head*4096+query_token[None,:]*64+token[:,None]
                score=tl.load(Scores+offset,query_token[None,:]>=token[:,None],0.0)
                qoff=(frame_head*160+query_token[:,None])*D+feature[None,:]
                query=tl.load(query_factors+qoff,feature[None,:]<D,0.0)
            score=tl.where(query_token[None,:]>=token[:,None],score*inv[None,:],0.)
            acc+=dot_with_precision(score,query,PREC)
    ki=(frame*HS+sh)*64*D+token[:,None]*D+feature[None,:]
    value=acc*tl.load(key+ki,(feature[None,:]<D)&has_key,0.)
    out=((batch.to(tl.int64)*T+chunk*64+token[:,None])*HS+sh)*D+feature[None,:]
    tl.store(Output+out,value,feature[None,:]<D)


@tr.jit(do_not_specialize=["T"])
def chunk_log_state_bwd_kernel_reduce_dqk(
    QP,
    Q,
    ROW_GRAD,
    NEGATE_ROW_GRAD: tl.constexpr,
    KP,
    QBOUND,
    SCALAR,
    DQ,
    DK,
    T,
    HQ: tl.constexpr,
    HS: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    X: tl.constexpr,
    FD: tl.constexpr,
    QR: tl.constexpr,
    FLAGS=None, SharedKey=None,
):
    pid = tl.program_id(0)
    qblocks = tl.cdiv(B * T * HQ, QR) if DQ is not None else 0
    if DQ is not None and pid < qblocks:
        row_id = pid.to(tl.int64) * QR + tl.arange(0, QR)
        query_d = tl.arange(0, FD)
        query_h = row_id % HQ
        # The timeline is padded to complete chunks, including at batch boundaries.
        query_time = row_id // HQ
        query_frame = query_time // 64 * HQ + query_h
        query_t = query_time % 64
        query_tile, query_row = query_t // 16, query_t % 16
        query_x = row_id[:, None] * D + query_d[None, :]
        query_valid = (row_id[:, None] < B*T*HQ) & (query_d[None, :] < D)
        if FLAGS is not None:
            handled=tl.load(FLAGS+query_frame*4,row_id<B*T*HQ,2)==2
            if tl.min(handled.to(tl.int32),0)==1:
                return
            query_valid &= ~handled[:,None]
        query_total = tl.load(QBOUND + query_x, query_valid, 0.0).to(tl.float32)
        for keytile in tl.static_range(4):
            query_off = (query_frame * 16 + query_tile * 4 + keytile) * 16 * D + query_row * D
            query_total += tl.load(QP + query_off[:, None] + query_d[None, :], query_valid & (query_tile[:, None] >= keytile), 0.0).to(tl.float32)
        # Apply the log-softmax query Jacobian plus its separate log-mass
        # derivative. q = log_softmax(q) + logsumexp(q) is an identity;
        # differentiating both terms avoids an uncancelled common-mode
        # residual when contractions carry very large cotangents.
        query_q = tl.load(Q + query_x, query_valid, -float("inf")).to(tl.float32)
        query_maximum = tl.max(query_q, 1)
        query_shift = tl.where(query_maximum == -float("inf"), 0.0, query_maximum)
        query_probability = libdevice.exp(query_q - query_shift[:, None])
        query_mass = tl.sum(query_probability, 1)
        query_probability /= tl.where(query_mass > 0, query_mass, 1.0)[:, None]
        query_target = tl.full((QR,), 0.0, tl.float32)
        if ROW_GRAD is not None:
            query_target = tl.load(ROW_GRAD + row_id, row_id < B*T*HQ, 0.0)
            if NEGATE_ROW_GRAD:
                query_target = -query_target
        query_total -= query_probability * (tl.sum(query_total, 1) - query_target)[:, None]
        if DQ is not None:
            tl.store(DQ + query_x, query_total, query_valid)
    elif DK is not None:
        x = (pid - qblocks).to(tl.int64) * X + tl.arange(0, X)
        d = x % D
        sh = x // D % HS
        key_time = x // (D * HS)
        frame, token = key_time // 64, key_time % 64
        keytile, row = token // 16, token % 16
        live = key_time < tl.cast(T, tl.int64) * B
        total = tl.zeros((X,), tl.float32) if SharedKey is None else tl.load(SharedKey+x,live,0.)
        for group in tl.static_range(HQ // HS):
            h = sh * (HQ // HS) + group
            kfast=tl.full((X,),False,tl.int1)
            if FLAGS is not None:
                kfast=tl.load(FLAGS+(frame*HQ+h)*4,live,0)==2
                if SharedKey is None:
                    total+=tl.load(KP+((frame*HQ+h)*256+token)*D+d,live&kfast,0.)
            for qt in tl.static_range(4):
                off = (
                    ((frame * HQ + h) * 16 + qt * 4 + keytile) * 16 * D
                    + row * D
                    + d
                )
                total += tl.load(KP + off, live & ~kfast & (qt >= keytile), 0.0).to(
                    tl.float32
                )
        scalar = tl.full((X,), 0.0, tl.float32)
        if SCALAR is not None:
            scalar = tl.load(
                SCALAR + ((frame * HS + sh) * 64 + token) * D + d,
                live,
                0.0,
            ).to(tl.float32)
        if DK is not None:
            tl.store(DK + x, total + scalar, live)


@triton.jit(do_not_specialize=["T"])
def _backward_summary_mean(
    P,
    V,
    M,
    T,
    HS: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr, ValueScale=None, PREC:tl.constexpr='tf32x3',
):
    tile,ch,bh=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    nv:tl.constexpr=tl.cdiv(DV,BV)
    fi,vi=tile//nv,tile%nv
    b, h = bh // HS, bh % HS
    f = fi * BD + tl.arange(0, BD)
    t, v = tl.arange(0, 64), vi*BV+tl.arange(0, BV)
    state = ((b.to(tl.int64) * (T // 64) + ch) * HS + h) * D + f
    prob = tl.load(
        P
        + (((b.to(tl.int64) * (T // 64) + ch) * HS + h) * 64 + t[None, :]) * D
        + f[:, None],
        f[:, None] < D,
        0.0,
    )
    row = (b.to(tl.int64) * T + ch * 64 + t) * HS + h
    val = tl.load(V + row[:, None] * DV + v[None, :], v[None, :] < DV, 0.0).to(
        tl.float32
    )
    val=_scale_loaded_value(val,ValueScale,b*HS+h)
    # Preserve a constant mean with centering, while letting signed values
    # cancel in the contraction without first subtracting a large anchor.
    lower, upper = tl.min(val, 0), tl.max(val, 0)
    anchor = tl.where(lower > 0.0, lower, tl.where(upper < 0.0, upper, 0.0))
    present = tl.sum(prob, 1) > 0.0
    result = anchor[None, :] + dot_with_precision(prob, val - anchor[None, :], PREC)
    tl.store(
        M + state[:, None] * DV + v[None, :],
        tl.where(present[:, None], result, 0.0),
        (f[:, None] < D) & (v[None, :] < DV),
    )


@triton.jit(do_not_specialize=["T"])
def _dA_contract(U,V,H,S,DQ,T,HQ:tl.constexpr,HS:tl.constexpr,D:tl.constexpr,DV:tl.constexpr,
                 BQ:tl.constexpr,BD:tl.constexpr,BK:tl.constexpr,USE_TMA:tl.constexpr=False,
                 PREC:tl.constexpr="tf32x3",UV=None,VV=None,HV=None,PIPE:tl.constexpr=0,LW=None,Exp=None,RawValue=None,RawAnchor=None,RawGrad=None,RawDepth:tl.constexpr=32,ValueScale=None,DIRECT_ACC:tl.constexpr=False):
    chunk,bh,split=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    b,h=bh//HQ,bh%HQ
    sh=h//(HQ//HS)
    t=split*BQ+tl.arange(0,BQ)
    j=tl.arange(0,64)
    d=tl.arange(0,BD)
    token=b.to(tl.int64)*T+chunk*64
    frame=b.to(tl.int64)*(T//64)+chunk
    qr=(token+t)*HQ+h
    kr=(token+j)*HS+sh
    st=(frame*HS+sh)*D+d
    ix=(frame*HQ+h)*4096+t[:,None]*64+j[None,:]
    out=tl.full((BQ,64),0.,tl.float32)
    dot=tl.full((BQ,BD),0.,tl.float32)
    if RawAnchor is not None:
        for vb in tl.range(0,tl.cdiv(DV,RawDepth),num_stages=PIPE):
            vv=vb*RawDepth+tl.arange(0,RawDepth)
            if RawValue is not None:
                raw=RawGrad.load([b,chunk*64+split*BQ,h,vb*RawDepth]).reshape(BQ,RawDepth)
                val=RawValue.load([b,chunk*64,sh,vb*RawDepth]).reshape(64,RawDepth)
            else:
                raw=tl.load(U+qr[:,None]*DV+vv[None,:],vv[None,:]<DV,0.0)
                val=tl.load(RawAnchor+kr[:,None]*DV+vv[None,:],vv[None,:]<DV,0.0)
            anchor=tl.load(RawAnchor+(token*HS+sh)*DV+vv,vv<DV,0.0).to(tl.float32)
            anchor_score=_sum_products(raw.to(tl.float32),anchor[None,:],1)
            piece=tl.dot(raw,val.T,out_dtype=tl.float32)-anchor_score[:,None]
            equal = tl.sum((val.to(tl.float32) != anchor[None,:]).to(tl.int32), 1) == 0
            piece = tl.where(equal[None,:], 0.0, piece)

            out += piece
    else:
        for vb in tl.range(0,tl.cdiv(DV,BK),num_stages=PIPE):
            vv=vb*BK+tl.arange(0,BK)
            av=tl.load(V+(token*HS+sh)*DV+vv,vv<DV,0.).to(tl.float32)
            if USE_TMA:
                ub=UV.load([b,chunk*64+split*BQ,h,vb*BK]).reshape(BQ,BK)
                v=VV.load([b,chunk*64,sh,vb*BK]).reshape(64,BK).T
            else:
                ub=tl.load(U+qr[:,None]*DV+vv[None,:],vv[None,:]<DV,0.)
                v=tl.load(V+kr[None,:]*DV+vv[:,None],vv[:,None]<DV,0.).to(tl.float32)
            if LW is not None:
                ub = _mul_rn(ub.to(tl.float32), _load_cotangent_scale(Exp,b*HS+sh))
            av=_scale_loaded_value(av,ValueScale,b*HS+sh)
            v=_scale_loaded_value(v,ValueScale,b*HS+sh)
            piece=dot_with_precision(ub,v-av[:,None],PREC)
            out += piece
    if LW is not None:
        out=_mul_rn(out,tl.load(LW+qr)[:,None])
    tl.store(S+ix,out)
    for vb in tl.range(0,tl.cdiv(DV,BK),num_stages=PIPE):
        vv=vb*BK+tl.arange(0,BK)
        av=tl.load(V+(token*HS+sh)*DV+vv,vv<DV,0.).to(tl.float32)
        if USE_TMA:
            ub=UV.load([b,chunk*64+split*BQ,h,vb*BK]).reshape(BQ,BK)
            h_tile=HV.load([b,chunk,sh,0,vb*BK]).reshape(BD,BK).T
        else:
            ub=tl.load(U+qr[:,None]*DV+vv[None,:],vv[None,:]<DV,0.)
            h_tile=tl.load(H+st[None,:]*DV+vv[:,None],(d[None,:]<D)&(vv[:,None]<DV),0.)
        if LW is not None:
            ub = _mul_rn(ub.to(tl.float32), _load_cotangent_scale(Exp,b*HS+sh))
        av=_scale_loaded_value(av,ValueScale,b*HS+sh)
        if DIRECT_ACC:
            dot=tl.dot(ub.to(tl.float32),h_tile-av[:,None],acc=dot,input_precision=PREC)
        else:
            d_piece=dot_with_precision(ub,h_tile-av[:,None],PREC)
            dot += d_piece
    if LW is not None:
        dot=_mul_rn(dot,tl.load(LW+qr)[:,None])
    tl.store(DQ+qr[:,None]*D+d[None,:],dot,d[None,:]<D)


@triton.jit
def _two_sum(a,b):
 h=a+b
 z=h-a
 return h,(a-(h-z))+(b-z)

@triton.jit
def _chunk_scaled_exp(a,b,c,cl):
 h,l=_two_sum(a,b)
 h,e=_two_sum(h,c)
 return libdevice.exp(h)*libdevice.exp((l+e)+cl)


@triton.jit(do_not_specialize=["T"])
def _row_key_statistics(K,R,P,PL,E,Safe,T,HS:tl.constexpr,D:tl.constexpr,BD:tl.constexpr,WORK=None,HQ:tl.constexpr=1,G=None,STORE_PREFIX:tl.constexpr=True):
 c,bh=tl.program_id(0),tl.program_id(1)
 b,h=bh//HS,bh%HS;t=tl.arange(0,64);d=tl.arange(0,BD)
 _,_,KP,_,Prefix,KM,KCOMMON=_readout_arena_views(WORK,b,T,HQ,HS,D)
 row=(b.to(tl.int64)*T+c*64+t)*HS+h
 k=tl.load(K+row[:,None]*D+d[None,:],d[None,:]<D,-float("inf"))
 p=tl.load(P+row).to(tl.float32)
 raw=tl.load(G+row);values=tl.where(raw==-float("inf"),0.,raw)
 high,low=tl.associative_scan((values,tl.full((64,),0.,tl.float32)),0,compensated_add)
 pl=(high-p)+low
 tl.store(PL+row,pl)
 e=tl.load(E+row);r=tl.load(R+row)
 ai=(b.to(tl.int64)*(T//64)+c)*HS+h
 if STORE_PREFIX:
  adj=tl.where(r[:,None],(k-p[:,None])-pl[:,None],-float("inf"))
  prefix,_=tl.associative_scan((adj,tl.broadcast_to(e[:,None],(64,BD))),0,_epoch_max)
  tl.store(Prefix+ai*64*D+t[:,None]*D+d[None,:],prefix,d[None,:]<D)
 ref=tl.load(P+(b.to(tl.int64)*T+c*64)*HS+h).to(tl.float32)
 reflo=tl.sum(tl.where(t==0,pl,0.),0)
 kb=k+(ref-p)[:,None]
 maximum=tl.max(tl.where(r[:,None]&(d[None,:]<D),kb,-float("inf")),0)
 maximum=tl.where(maximum==-float("inf"),0.,maximum)
 ke=kb-maximum[None,:]
 valid=d[None,:]<D
 safe=(tl.max(tl.max(tl.where(valid,tl.abs(k),0.),0),0)<16.)&(tl.min(e,0)==tl.max(e,0))&(tl.max(tl.max(tl.where(valid,tl.abs(ke),0.),0),0)<60.)&(tl.max(tl.abs(pl-reflo),0)<0.001)
 tl.store(KM+ai*D+d,maximum,d<D);tl.store(Safe+ai,safe)

 if safe and KP is not None:
  kd,kdl=_two_sum(ref,-p);kdl+=reflo-pl
  kp=_chunk_scaled_exp(k,-maximum[None,:],kd[:,None],kdl[:,None])
  kp=tl.where(r[:,None]&(d[None,:]<D),kp,0.)

  tl.store(KCOMMON+ai*64*D+t[:,None]*D+d[None,:],kp,d[None,:]<D)



@triton.jit
def _chunk_pair_grad_core(QP,KP,S,DEN,Flag,DK,T,HQ:tl.constexpr,D:tl.constexpr,BD:tl.constexpr,DOT:tl.constexpr, key_index, KK:tl.constexpr, BR:tl.constexpr=64,c=None,bh=None,part=None, QBOUND=None, Q=None, ROW=None, DQOUT=None, NEG:tl.constexpr=False,QUERY_ONLY:tl.constexpr=False, KEYMAX=None,KINDEX=0):
 which=part//(64//BR);part=part%(64//BR)
 b,h=bh//HQ,bh%HQ;ai=(b.to(tl.int64)*(T//64)+c)*HQ+h
 if tl.load(Flag+ai*4)!=2:return
 t=part*BR+tl.arange(0,BR);j=tl.arange(0,64);d=tl.arange(0,BD)
 if which==0 and DQOUT is not None:
  den=tl.load(DEN+(b.to(tl.int64)*T+c*64+t)*HQ+h);inv=tl.where(den>0,1./tl.where(den>0,den,1.),0.)
  ds=tl.load(S+ai*4096+t[:,None]*64+j[None,:])*inv[:,None];ds=tl.where(t[:,None]>=j[None,:],ds,0.)
  kp=tl.load(KP+key_index*KK*D+j[:,None]*D+d[None,:],d[None,:]<D,0.)
  prod=dot_with_precision(ds,kp,DOT)
  qp=tl.load(QP+ai*160*D+t[:,None]*D+d[None,:],d[None,:]<D,0.)
  local=qp*prod
  qr=(b.to(tl.int64)*T+c*64+t)*HQ+h
  ix=qr[:,None]*D+d[None,:]
  total=tl.load(QBOUND+ix,d[None,:]<D,0.)+local
  if KEYMAX is not None:
   maximum=tl.load(KEYMAX+KINDEX*D+d,d<D,0.)
   # The per-row factors cancel in the query softmax. Remove the
   # per-feature key scaling from the query tile already in registers.
   factor=libdevice.exp(-maximum)
   probability=qp*factor[None,:]
  else:
   query=tl.load(Q+ix,d[None,:]<D,-float("inf")).to(tl.float32)
   peak=tl.max(query,1)
   probability=libdevice.exp(query-tl.where(peak==-float("inf"),0.,peak)[:,None])
  mass=tl.sum(probability,1)
  probability/=tl.where(mass>0,mass,1.)[:,None]
  target=tl.zeros((BR,),tl.float32)
  if ROW is not None:
   target=tl.load(ROW+qr)
   if NEG:
    target=-target
  bias=tl.sum(total, 1)-target
  product=_mul_rn(probability,bias[:,None])
  tl.store(DQOUT+ix,total-product,d[None,:]<D)
 elif not QUERY_ONLY and which==1 and DK is not None:
  den=tl.load(DEN+(b.to(tl.int64)*T+c*64+j)*HQ+h);inv=tl.where(den>0,1./tl.where(den>0,den,1.),0.)
  ds=tl.load(S+ai*4096+j[None,:]*64+t[:,None])*inv[None,:];ds=tl.where(j[None,:]>=t[:,None],ds,0.)
  qp=tl.load(QP+ai*160*D+j[:,None]*D+d[None,:],d[None,:]<D,0.)
  prod=dot_with_precision(ds,qp,DOT)
  kp=tl.load(KP+key_index*KK*D+t[:,None]*D+d[None,:],d[None,:]<D,0.)
  tl.store(DK+ai*256*D+t[:,None]*D+d[None,:],kp*prod,d[None,:]<D)


@triton.jit
def _chunk_pair_dot_core(QP, KP, A, ai, key_index, KK:tl.constexpr, D: tl.constexpr, BD: tl.constexpr, PREC:tl.constexpr, Den, start, HQ:tl.constexpr, BoundaryMass,QV=None,KV=None,b=0,c=0,h=0,sh=0):
    t = tl.arange(0, 64)
    d = tl.arange(0, BD)
    qp = QV.load([b,c,h,0,0]).reshape(64,BD) if QV is not None else tl.load(QP + ai * 160 * D + t[:, None] * D + d[None, :], d[None, :] < D, 0.)
    kp = KV.load([b,c,sh,0,0]).reshape(64,BD).T if KV is not None else tl.load(KP + key_index * KK * D + t[None, :] * D + d[:, None], d[:, None] < D, 0.)
    w = dot_with_precision(qp, kp, PREC)
    tl.store(A + ai * 4096 + t[:, None] * 64 + t[None, :], w)
    row = start + t * HQ
    boundary_mass = tl.load(BoundaryMass+row)
    den = tl.sum(tl.where(t[:, None] >= t[None, :], w, 0.0), 1) + boundary_mass
    tl.store(Den + row, den)



@triton.jit(do_not_specialize=["N", "T"])
def _finalize_value_gradient(Parts,Summary,Exponent,Out,N,T,HS:tl.constexpr,V:tl.constexpr,X:tl.constexpr):
 x=tl.program_id(0).to(tl.int64)*X+tl.arange(0,X)
 row=x//V
 value=tl.load(Parts+x,x<N,0.)
 if Summary is not None:
  value+=tl.load(Summary+x,x<N,0.)
 if Exponent is not None:
  head=(row//(T*HS))*HS+row%HS
  exponent=tl.load(Exponent+head,x<N,0)
  factor=((127+exponent)<<23).to(tl.float32,bitcast=True)
  value=_mul_rn(value,factor)
 tl.store(Out+x,value,x<N)


@triton.jit(do_not_specialize=["T"])
def _finalize_gate_gradient(Parts, Scalar, Transition, Decay, Out,
                            T, HS: tl.constexpr, G: tl.constexpr,
                            D: tl.constexpr, BD: tl.constexpr,
                            ST: tl.constexpr, SH: tl.constexpr, PARTS: tl.constexpr = 4):
    chunk, bh = tl.program_id(0), tl.program_id(1)
    batch, head = bh // HS, bh % HS
    t = tl.arange(0, 64)
    row = (batch.to(tl.int64) * (T // 64) + chunk) * HS + head
    value = tl.full((64,), 0., tl.float32)
    # Match the existing four-accumulator grouped-head reduction order.
    for lane in tl.static_range(4):
        group_sum = tl.full((64,), 0., tl.float32)
        for group in tl.static_range(lane, G, 4):
            part_sum = tl.full((64,), 0., tl.float32)
            for part in tl.static_range(PARTS):
                part_sum += tl.load(Parts + ((row * G + group) * PARTS + part) * 64 + t)
            group_sum += part_sum
        value += group_sum
    if Scalar is not None:
        d = tl.arange(0, BD)
        terms = tl.load(Scalar + (row * 64 + t[:, None]) * D + d[None, :], d[None, :] < D, 0.)
        summary = tl.sum(terms, 1)
        # Shift before scanning, avoiding inclusive-minus-self cancellation.
        shifted = tl.gather(summary, tl.maximum(t - 1, 0), 0)
        shifted = tl.where(t == 0, 0., shifted)
        prefix = tl.cumsum(shifted, 0)
        value = value + prefix
        transition = tl.load(Transition + row)
        decay = tl.load(Decay + row)
        value = value + tl.where((decay != float('inf')) & (decay != -float('inf')) & (decay == decay), transition, 0.)
    tl.store(Out + batch.to(tl.int64) * T * HS + (chunk * 64 + t) * ST + head * SH, value)
