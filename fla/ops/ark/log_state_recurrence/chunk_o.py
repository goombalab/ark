"""Chunked training and inference QK construction and normalized output in log space.

Original decay prefixes connect keys to queries. QK uses per-feature key
scaling and per-row query scaling, with causal and reset masks in every tile.
The readout loads log features in their input dtype and uses FP32 accumulation. Output combines value-dtype boundary/AV contractions with
FP32 accumulation, then divides by the jointly scaled denominator. Persistent
states remain canonical (mean, log_mass). No normalized alpha/beta/query or
normalized-coefficient prefix arrays are constructed. The matrix backward
reconstructs its derivative statistics separately.
"""

import math

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from triton.language.extra import libdevice
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout

from fla.utils import host_cdiv


@triton.jit(do_not_specialize=["T"])
def chunk_log_state_fwd_A_kernel_intra_sub_inter(
    Q,
    K,
    R,
    P,
    E,
    A,
    T,
    HQ: tl.constexpr,
    HS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    # Six strictly lower tiles; each also initializes its reflected future tile.
    tile = tl.program_id(0)
    qi = 1 + (tile >= 1).to(tl.int32) + (tile >= 3).to(tl.int32)
    kj = tile - qi * (qi - 1) // 2
    chunk = tl.program_id(1)
    bh = tl.program_id(2)
    b = bh // HQ
    h = bh % HQ
    sh = h // (HQ // HS)
    t = qi * 16 + tl.arange(0, 16)
    j = kj * 16 + tl.arange(0, 16)
    d = tl.arange(0, BD)
    ai = (b.to(tl.int64) * (T // 64) + chunk) * HQ + h
    kt = (b.to(tl.int64) * T + chunk * 64 + j) * HS + sh
    qt = (b.to(tl.int64) * T + chunk * 64 + t) * HS + sh
    pj = tl.load(P + kt)
    ej = tl.load(E + kt)
    r = tl.load(R + kt)
    pt = tl.load(P + qt)
    et = tl.load(E + qt)
    ref = tl.load(P + (b * T + chunk * 64 + qi * 16) * HS + sh)
    epoch = tl.load(E + (b * T + chunk * 64 + qi * 16) * HS + sh)
    k = tl.load(K + kt[None, :] * D + d[:, None], d[:, None] < D, -float("inf")).to(
        tl.float32
    )
    k = tl.where(
        (ej[None, :] == epoch) & r[None, :], k + (ref - pj[None, :]).to(tl.float32), -float("inf")
    )
    # Per-feature scaling protects disjoint feature extrema. All exponent
    # arguments are nonpositive, including structurally absent features.
    km = tl.max(k, 1)
    ks = tl.where(km == -float("inf"), 0.0, km)
    kp = tl.exp(k - ks[:, None])
    q = tl.load(
        Q + ((b * T + chunk * 64 + t[:, None]) * HQ + h) * D + d[None, :],
        d[None, :] < D,
        -float("inf"),
    ).to(tl.float32)
    q = tl.where(
        (et[:, None] == epoch) & (d[None, :] < D),
        q + (pt[:, None] - ref).to(tl.float32) + km[None, :],
        -float("inf"),
    )
    qm = tl.max(q, 1)
    qs = tl.where(qm == -float("inf"), 0.0, qm)
    qp = tl.exp(q - qs[:, None])
    w = tl.dot(qp, kp, input_precision=INPUT_PRECISION)
    result = tl.where(
        w > 0, tl.log(tl.where(w > 0, w, 1.0)) + qm[:, None], -float("inf")
    )
    tl.store(A + ai * 4096 + t[:, None] * 64 + j[None, :], result)
    tl.store(A + ai * 4096 + j[:, None] * 64 + t[None, :], -float("inf"))


@gluon.jit
def chunk_log_state_fwd_A_kernel_intra_sub_intra(
    Q,
    K,
    R,
    P,
    E,
    A,
    T,
    HQ: gl.constexpr,
    HS: gl.constexpr,
    D: gl.constexpr,
    BD: gl.constexpr,
    W: gl.constexpr,
    PAIRS: gl.constexpr,
    HEAD_TILE: gl.constexpr = 1,
):
    # Query heads sharing one KV head reuse K and decay, without extra pairs.
    # Axes are (query head, causal pair, feature); each pair retains the
    # original FP32 feature-reduction layout and its own stability scale.
    L: gl.constexpr = BlockedLayout([1, 1, 4], [1, 2, 16], [W, 1, 1], [2, 1, 0])
    O: gl.constexpr = BlockedLayout([1, 1], [1, 32], [W, 1], [1, 0])
    block = gl.program_id(0)
    sub = block // gl.cdiv(136, PAIRS)
    first = block % gl.cdiv(136, PAIRS) * PAIRS
    c = gl.program_id(1)
    bh = gl.program_id(2)
    groups: gl.constexpr = gl.cdiv(HQ // HS, HEAD_TILE)
    b = bh // (HS * groups)
    sh = bh // groups % HS
    headfirst = (bh % groups) * HEAD_TILE
    lp: gl.constexpr = SliceLayout(0, L)
    pair = first + gl.arange(0, PAIRS, layout=SliceLayout(1, lp))
    row = gl.floor((gl.sqrt((8 * pair + 1).to(gl.float32)) - 1) * 0.5).to(gl.int32)
    col = pair - row * (row + 1) // 2
    d = gl.arange(0, BD, layout=SliceLayout(0, lp))
    gh = gl.arange(0, HEAD_TILE, layout=SliceLayout(1, SliceLayout(2, L)))
    if (HQ // HS) % HEAD_TILE == 0:
        h = (bh % (HS * groups)) * HEAD_TILE + gh
    else:
        h = sh * (HQ // HS) + headfirst + gh
    kt = (b.to(gl.int64) * T + c * 64 + sub * 16 + col) * HS + sh
    k = gl.load(
        K + kt[:, None] * D + d[None, :],
        (pair[:, None] < 136) & (d[None, :] < D),
        -float("inf"),
    ).to(gl.float32)
    q = gl.load(
        Q
        + (
            (b.to(gl.int64) * T + c * 64 + sub * 16 + row[:, None][None, :, :]) * HQ
            + h[:, None, None]
        )
        * D
        + d[None, :][None, :, :],
        (headfirst + gh[:, None, None] < HQ // HS)
        & (pair[:, None][None, :, :] < 136)
        & (d[None, :][None, :, :] < D),
        -float("inf"),
    ).to(gl.float32)
    x = q + k[None, :, :]
    mx = gl.max(x, 2)
    safe = gl.where(mx == -float("inf"), 0.0, mx)
    sums = gl.sum(gl.exp(x - safe[:, :, None]), 2)
    # Give each head/pair a unique owner before evaluating its logarithm.
    mx = gl.convert_layout(mx, O)
    sums = gl.convert_layout(sums, O)
    gh = gl.arange(0, HEAD_TILE, layout=SliceLayout(1, O))
    if (HQ // HS) % HEAD_TILE == 0:
        h = (bh % (HS * groups)) * HEAD_TILE + gh
    else:
        h = sh * (HQ // HS) + headfirst + gh
    pair = first + gl.arange(0, PAIRS, layout=SliceLayout(0, O))
    row = gl.floor((gl.sqrt((8 * pair + 1).to(gl.float32)) - 1) * 0.5).to(gl.int32)
    col = pair - row * (row + 1) // 2
    qt = (b.to(gl.int64) * T + c * 64 + sub * 16 + row) * HS + sh
    kt = (b.to(gl.int64) * T + c * 64 + sub * 16 + col) * HS + sh
    pt = gl.load(P + qt, pair < 136, 0)
    pk = gl.load(P + kt, pair < 136, 0)
    et = gl.load(E + qt, pair < 136, 0)
    ek = gl.load(E + kt, pair < 136, 0)
    r = gl.load(R + kt, pair < 136, 0)
    present = (et[None, :] == ek[None, :]) & r[None, :] & (sums > 0)
    weight = gl.where(
        present,
        mx
        + gl.log(gl.where(sums > 0, sums, 1.0))
        + gl.minimum((pt[None, :] - pk[None, :]).to(gl.float32), 0.0),
        -float("inf"),
    )
    ai = (b.to(gl.int64) * (T // 64) + c) * HQ + h
    t = sub * 16 + row
    j = sub * 16 + col
    valid = (headfirst + gh[:, None] < HQ // HS) & (pair[None, :] < 136)
    gl.store(A + ai[:, None] * 4096 + t[None, :] * 64 + j[None, :], weight, valid)
    gl.store(
        A + ai[:, None] * 4096 + j[None, :] * 64 + t[None, :],
        -float("inf"),
        valid & (j[None, :] < t[None, :]),
    )


@triton.jit
def _combine_key_extrema(max_a, min_a, max_b, min_b):
    return tl.maximum(max_a, max_b), tl.minimum(min_a, min_b)


@triton.jit(do_not_specialize=["T"])
def chunk_log_state_fwd_kernel_o(
    Q,
    P,
    E,
    L,
    LA,
    H,
    V,
    O,
    OL,
    ATTENTION,
    ATTENTION_LOG,
    BLENDED,
    T,
    HQ: tl.constexpr,
    HS: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    BQ: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    LS: tl.constexpr,
    PACKED_SCORES: tl.constexpr = False,
):
    tile = tl.program_id(0)
    chunk = tl.program_id(1)
    bh = tl.program_id(2)
    vi = tile % tl.cdiv(DV, BV)
    qi = tile // tl.cdiv(DV, BV)
    b = bh // HQ
    h = bh % HQ
    sh = h // (HQ // HS)
    ai = (b.to(tl.int64) * (T // 64) + chunk) * HQ + h
    ci = (b.to(tl.int64) * (T // 64) + chunk) * HS + sh
    t = qi * BQ + tl.arange(0, BQ)
    d = tl.arange(0, BD)
    j = tl.arange(0, 64)
    v = vi * BV + tl.arange(0, BV)
    if PACKED_SCORES:
        row_group = t // 16
        row_width = (row_group + 1) * 16
        row_offset = row_group * (row_group + 1) * 128 + (t % 16) * row_width
        pair = tl.load(
            LA + ai * 2560 + row_offset[:, None] + j[None, :],
            j[None, :] < row_width[:, None],
            -float("inf"),
        )
    else:
        pair = tl.load(LA + ai * 4096 + t[:, None] * 64 + j[None, :])
    q = tl.load(
        Q + ((b * T + chunk * 64 + t[:, None]) * HQ + h) * D + d[None, :],
        d[None, :] < D,
        -float("inf"),
    ).to(tl.float32)
    ell = tl.load(L + ci * D + d, d < D, -float("inf"))
    pt = tl.load(P + (b * T + chunk * 64 + t) * HS + sh)
    et = tl.load(E + (b * T + chunk * 64 + t) * HS + sh)
    boundary = tl.where(et[:, None] == 0, q + ell[None, :] + pt.to(tl.float32)[:, None], -float("inf"))
    # Joint row scale for within-chunk tokens and incoming boundary mass.
    # Divide only after the two numerator contractions have been accumulated.
    maximum = tl.maximum(tl.max(pair, 1), tl.max(boundary, 1))
    shift = tl.where(maximum == -float("inf"), 0.0, maximum)
    a = tl.exp(pair - shift[:, None])
    c = tl.exp(boundary - shift[:, None])
    z = tl.sum(a, 1) + tl.sum(c, 1)
    mu = tl.load(
        H + ci * D * DV + d[:, None] * DV + v[None, :],
        (d[:, None] < D) & (v[None, :] < DV),
        0,
    )
    val = tl.load(
        V + ((b * T + chunk * 64 + j[:, None]) * HS + sh) * DV + v[None, :],
        v[None, :] < DV,
        0,
    )
    # Log features are FP32 even for low-precision inputs, so V defines the
    # contraction dtype. Use BF16 for BF16 values and FP32 for FP32 values.
    # TF32x3 avoids silently reducing FP32 operands to ordinary TF32 precision.
    precision: tl.constexpr = "tf32x3" if V.dtype.element_ty == tl.float32 else "tf32"
    result = tl.dot(c.to(val.dtype), mu.to(val.dtype), input_precision=precision)
    result += tl.dot(a.to(val.dtype), val.to(val.dtype), input_precision=precision)
    # Normalize the coefficients actually used in the contractions.
    # Center the accumulated numerator at a value anchor to preserve constant
    # values without changing operand storage precision.
    rounded_mass = tl.sum(a.to(val.dtype).to(tl.float32), 1) + tl.sum(c.to(val.dtype).to(tl.float32), 1)
    anchor = tl.load(V + ((b * T + chunk * 64) * HS + sh) * DV + v, v < DV, 0.0).to(tl.float32)
    centered = result - rounded_mass[:, None] * anchor[None, :]
    # Normalize the rounded coefficients used by the contraction itself.
    # Mixing their numerator with the unrounded mass biases constant values.
    result = tl.where(
        rounded_mass[:, None] > 0,
        anchor[None, :] + centered / tl.where(rounded_mass > 0, rounded_mass, 1.0)[:, None],
        0.0,
    )
    if O is not None:
        tl.store(
            O + ((b * T + chunk * 64 + t[:, None]) * HQ + h) * DV + v[None, :],
            result,
            v[None, :] < DV,
        )
    # Value tiles repeat the denominator calculation but only one owns log mass.
    if vi == 0 or ATTENTION is not None:
        # Retain a representable sub-ULP positive tail in log mass even
        # when FP32 summation rounds the denominator to exactly one.
        tail = tl.sum(tl.where(a < 1.0, a, 0.0), 1) + tl.sum(tl.where(c < 1.0, c, 0.0), 1)
        log_z = tl.where(z == 1.0, libdevice.log1p(tail), tl.log(tl.where(z > 0, z, 1.0)))
        linear_log = tl.where(
            z > 0, shift + log_z + LS, -float("inf")
        )
        if vi == 0 and OL is not None:
            tl.store(OL + (b * T + chunk * 64 + t) * HQ + h, linear_log)
    if ATTENTION is not None:
        attention_log = tl.load(ATTENTION_LOG + (b * T + chunk * 64 + t) * HQ + h)
        has_linear = (linear_log > -float("inf")) & (linear_log < float("inf"))
        has_attention = (attention_log > -float("inf")) & (attention_log < float("inf"))
        both = has_linear & has_attention
        maximum_log = tl.maximum(linear_log, attention_log)
        safe_maximum = tl.where(both, maximum_log, 0.0)
        minimum_log = tl.minimum(linear_log, attention_log)
        delta = tl.where(both, minimum_log - safe_maximum, -float("inf"))
        small_weight = libdevice.exp(delta)
        small_probability = small_weight / (1.0 + small_weight)
        attention = tl.load(
            ATTENTION + ((b * T + chunk * 64 + t[:, None]) * HQ + h) * DV + v[None, :],
            v[None, :] < DV,
            0.0,
        ).to(tl.float32)
        linear_dominant = linear_log >= attention_log
        dominant = tl.where(linear_dominant[:, None], result, attention)
        other = tl.where(linear_dominant[:, None], attention, result)
        blended = dominant + small_probability[:, None] * (other - dominant)
        blended = tl.where((has_linear & ~has_attention)[:, None], result, blended)
        blended = tl.where((has_attention & ~has_linear)[:, None], attention, blended)
        blended = tl.where((has_linear | has_attention)[:, None], blended, 0.0)
        tl.store(
            BLENDED + ((b * T + chunk * 64 + t[:, None]) * HQ + h) * DV + v[None, :],
            blended,
            v[None, :] < DV,
        )


@triton.jit
def add_gate(a,b):
    return a+b


@triton.jit
def adaptive_score_tile(query_weights, key_weights, SCORE_PRECISION: tl.constexpr):
    if SCORE_PRECISION == "tf32":
        key_weights = tl.inline_asm_elementwise(
            "cvt.rn.tf32.f32 $0, $1;", "=f,f", [key_weights],
            dtype=tl.float32, is_pure=True, pack=1,
        )
    if SCORE_PRECISION == "ieee":
        return tl.dot(query_weights, key_weights, input_precision="ieee")
    return tl.dot(query_weights, key_weights, input_precision="tf32")


@triton.jit
def adaptive_common_tile(Route, W, Scale, P, E, L, V, O, OL, AM, AL, Blend,
                                    T, HQ: tl.constexpr, HS: tl.constexpr,
                                    D: tl.constexpr, DV: tl.constexpr, BT: tl.constexpr,
                                    BQ: tl.constexpr, BN: tl.constexpr, BV: tl.constexpr,
                                    LS: tl.constexpr, STAGES: tl.constexpr,
                                    SHIFT_BITS: tl.constexpr,
                                    SCORE_PRECISION: tl.constexpr,
                                    FirstRoute=None,
                                    QueryView=None, StateView=None, KeyView=None, ValueView=None,
                                    KeyLogView=None, KeyDecay=None):
    tile = tl.program_id(0)
    bh, chunk = tl.program_id(1), tl.program_id(2)
    qi, vi = tile // tl.cdiv(DV, BV), tile % tl.cdiv(DV, BV)
    b, h = bh // HQ, bh % HQ
    sh = h // (HQ // HS)
    ci = (b.to(tl.int64) * (T // BT) + chunk) * HS + sh
    t = qi * BQ + tl.arange(0, BQ)
    d = tl.arange(0, D)
    j = tl.arange(0, BN)
    v = vi * BV + tl.arange(0, BV)
    base = b.to(tl.int64) * T + chunk * BT
    tok = (base + t) * HS + sh
    qo = (base + t) * HQ + h
    value_dtype: tl.constexpr = V.dtype.element_ty
    value_precision: tl.constexpr = "ieee" if value_dtype == tl.float32 else "tf32"
    need_log = True
    use_attention = False
    if Blend is not None:
        al = tl.load(AL + qo)
        has_a = (al > -float("inf")) & (al < float("inf"))
        use_attention = tl.max(has_a.to(tl.int32), 0) != 0
    if OL is None:
        need_log = use_attention
    q = QueryView.load([b, chunk * BT + qi * BQ, h, 0]).reshape(BQ, D).to(tl.float32)
    pt = tl.load(P + tok)
    p0 = tl.load(P + (base + BT - 1) * HS + sh)
    e = tl.load(E + tok)
    ell = tl.load(L + ci * D + d)

    local_shift = tl.load(Scale + ci * D + d)
    if FirstRoute is None:
        route_pos = tl.arange(0,BT)
        routed = tl.load(Route + (base+route_pos)*HS+sh)
        first = tl.min(tl.where(routed,route_pos,BT),0)
    else:
        first = tl.load(FirstRoute+ci)
    boundary = tl.where(e[:,None]==0,q+ell[None,:],-float("inf"))
    local_feat = q + (local_shift-p0.to(tl.float32))[None,:]
    local_feat = tl.where((local_shift[None,:]!=-float("inf"))&(t[:,None]>=first),local_feat,-float("inf"))
    peak = tl.max(tl.maximum(boundary, local_feat), 1)
    active = peak != -float("inf")
    safe_peak = tl.where(active,peak,0.)
    unit = 2.0 ** -SHIFT_BITS
    b_w = tl.exp(boundary - safe_peak[:,None]) * unit
    if need_log:
        query_peak = tl.max(local_feat, 1)
    else:
        query_peak = peak
    safe_query_peak = tl.where(query_peak != -float("inf"), query_peak, 0.)
    query_scale = tl.exp(tl.where(query_peak != -float("inf"), safe_query_peak - safe_peak, -float("inf")))
    q_w = tl.exp(local_feat - safe_query_peak[:,None])
    if SCORE_PRECISION == "tf32":
        q_w = q_w.to(tl.bfloat16).to(tl.float32)
    z = tl.full((BQ,), 0., tl.float32)
    if need_log:
        z = tl.sum(b_w,1)
    state = StateView.load([b, chunk, sh, 0, vi * BV]).reshape(D, BV)

    boundary_weights = b_w.to(value_dtype)
    result = tl.dot(boundary_weights, state.to(value_dtype), input_precision=value_precision)
    rounded_mass = tl.sum(boundary_weights.to(tl.float32),1)
    for ki in tl.range(0,tl.cdiv((qi+1)*BQ,BN),num_stages=STAGES):
        col = ki*BN+j
        if KeyDecay is not None:
            key_log = KeyLogView.load([b, chunk * BT + ki * BN, sh, 0]).reshape(BN, D).T.to(tl.float32)
            suffix = tl.load(KeyDecay + (base + col) * HS + sh, col < BT, 0.)
            active_key = tl.load(Route + (base + col) * HS + sh, col < BT, False)
            present = (local_shift != -float("inf"))[:, None] & active_key[None, :]
            safe_shift = tl.where(local_shift != -float("inf"), local_shift, 0.)
            shifted_key = (key_log - safe_shift[:, None]) + suffix[None, :]
            k_w = tl.exp(tl.where(present, tl.minimum(shifted_key, 0.), -float("inf")))
        elif KeyView is not None:
            k_w = KeyView.load([b,chunk,sh,0,ki*BN]).reshape(D,BN)
        else:
            k_w = tl.load(W + ci * BT * D + d[:, None] * BT + col[None, :],
                          col[None, :] < BT, 0.)

        score = adaptive_score_tile(q_w, k_w, SCORE_PRECISION)
        local = tl.where(t[:,None]>=col[None,:],score*query_scale[:,None]*unit,0.)
        value_weights = local.to(value_dtype)
        values = ValueView.load([b,chunk*BT+ki*BN,sh,vi*BV]).reshape(BN,BV)

        result = tl.dot(value_weights, values, result, input_precision=value_precision)
        rounded_mass += tl.sum(value_weights.to(tl.float32),1)
        if need_log:
            z += tl.sum(local,1)
    safe_mass = tl.where(rounded_mass > 0., rounded_mass, 1.)
    result = tl.where(rounded_mass[:, None] > 0.,
                      tl.div_rn(result, safe_mass[:, None]), 0.)
    lm = tl.full((BQ,),-float("inf"),tl.float32)
    if need_log:
        log_z = tl.log(tl.where(z > 0., z, 1.))
        true_peak = peak + pt.to(tl.float32)
        lm = tl.where(z > 0., true_peak + (log_z + 0.6931471805599453 * SHIFT_BITS) + LS, -float("inf"))
    if O is not None:
        tl.store(O + qo[:, None] * DV + v[None, :], result, v[None, :] < DV)
    if OL is not None and vi == 0:
        tl.store(OL + qo, lm)
    if Blend is not None:
        if use_attention:
            has_l = (lm > -float("inf")) & (lm < float("inf"))
            both = has_a & has_l
            hi = tl.maximum(lm, al)
            lo = tl.minimum(lm, al)
            w = libdevice.exp(tl.where(both, lo - tl.where(both, hi, 0.), -float("inf")))
            a = tl.load(AM + qo[:, None] * DV + v[None, :],
                        has_a[:, None] & (v[None, :] < DV), 0.).to(tl.float32)
            dominant = tl.where((lm >= al)[:, None], result, a)
            other = tl.where((lm >= al)[:, None], a, result)
            mix = dominant + (w / (1. + w))[:, None] * (other - dominant)
            result = tl.where(has_l[:, None], mix, a)
        tl.store(Blend + qo[:, None] * DV + v[None, :], result, v[None, :] < DV)

@triton.jit
def adaptive_group_tile(K, Gate, W, P, E, L, V, O, OL, AM, AL, Blend,
                                    Width, Anchor, Rel, T, HQ: tl.constexpr, HS: tl.constexpr,
                                    D: tl.constexpr, DV: tl.constexpr, BT: tl.constexpr,
                                    BQ: tl.constexpr, BN: tl.constexpr, BV: tl.constexpr,
                                    LS: tl.constexpr,
                                    SCORE_PRECISION: tl.constexpr,
                                    QueryView=None, StateView=None):
    tile = tl.program_id(0)
    bh, chunk = tl.program_id(1), tl.program_id(2)
    qi, vi = tile // tl.cdiv(DV, BV), tile % tl.cdiv(DV, BV)
    b, h = bh // HQ, bh % HQ
    sh = h // (HQ // HS)
    ci = (b.to(tl.int64) * (T // BT) + chunk) * HS + sh
    t = qi * BQ + tl.arange(0, BQ)
    d = tl.arange(0, D)
    j = tl.arange(0, BN)
    v = vi * BV + tl.arange(0, BV)
    base = b.to(tl.int64) * T + chunk * BT
    tok = (base + t) * HS + sh
    qo = (base + t) * HQ + h
    value_dtype: tl.constexpr = V.dtype.element_ty
    value_precision: tl.constexpr = "ieee" if value_dtype == tl.float32 else "tf32"
    need_log = True
    use_attention = False
    if Blend is not None:
        al = tl.load(AL + qo)
        has_a = (al > -float("inf")) & (al < float("inf"))
        use_attention = tl.max(has_a.to(tl.int32), 0) != 0
    if OL is None:
        need_log = use_attention
    q = QueryView.load([b, chunk * BT + qi * BQ, h, 0]).reshape(BQ, D).to(tl.float32)
    pt = tl.load(P + tok)
    e = tl.load(E + tok)
    ell = tl.load(L + ci * D + d)
    b_log = tl.where(e[:, None] == 0, q + ell[None, :] + pt.to(tl.float32)[:, None], -float("inf"))
    b_max = tl.max(b_log, 1)
    b_w = tl.exp(b_log - tl.where(b_max == -float("inf"), 0., b_max)[:, None])
    z = tl.full((BQ,),0.,tl.float32)
    tail = tl.full((BQ,),0.,tl.float32)
    if need_log:
        z = tl.sum(b_w, 1)
        tail = tl.sum(tl.where(b_w < 1., b_w, 0.), 1)
    state = StateView.load([b, chunk, sh, 0, vi * BV]).reshape(D, BV)
    b_w = b_w.to(value_dtype)
    rounded_mass = tl.sum(b_w.to(tl.float32), 1)
    result = tl.dot(b_w, state.to(value_dtype), input_precision=value_precision)
    peak = b_max

    first = 0
    while first < (qi+1)*BQ:
        col = first+j
        width = tl.load(Width + ci*BT + first)
        a = tl.load(Anchor + (ci*BT+first)*D+d)
        anchor_key = tl.load(K + ((base+a)*HS+sh)*D+d, a<BT, -float("inf")).to(tl.float32)
        anchor_decay = tl.load(Rel + ci*BT+a, a<BT, 0.)
        q_feat = q + anchor_key[None,:] + anchor_decay[None,:]
        q_peak = tl.max(q_feat,1)
        qsafe = tl.where(q_peak != -float("inf"), q_peak, 0.)
        current_qw = tl.exp(q_feat-qsafe[:,None])
        if SCORE_PRECISION == "tf32":
            current_qw = current_qw.to(tl.bfloat16).to(tl.float32)
        g_idx = tl.arange(0,BT)
        gates = tl.load(Gate + (base+g_idx)*HS+sh)
        gates = tl.where(gates > -float("inf"),gates,0.)
        end = first+width-1
        after = (g_idx[None,:] > end) & (g_idx[None,:] <= t[:,None])
        before = (g_idx[None,:] > t[:,None]) & (g_idx[None,:] <= end)
        difference = tl.sum(tl.where(after,gates[None,:],tl.where(before,-gates[None,:],0.)),1)
        current_ref = q_peak + difference
        k_w = tl.load(W+ci*BT*D+d[:,None]*BT+col[None,:],j[None,:]<width,0.)
        dot = adaptive_score_tile(current_qw, k_w, SCORE_PRECISION)
        visible = t[:,None] >= col[None,:]
        key_epoch = tl.load(E + (base+col)*HS+sh,j<width,-1)
        visible &= (j[None,:]<width) & (e[:,None]==key_epoch[None,:])
        mass = tl.where(visible,dot,0.)
        max_mass = tl.max(mass, 1)
        panel_peak = tl.where(max_mass > 0., current_ref + tl.log(tl.where(max_mass > 0., max_mass, 1.)),
                              -float("inf"))

        new_peak = tl.maximum(peak, panel_peak)
        safe_peak = tl.where(new_peak == -float("inf"), 0., new_peak)
        rebase = tl.exp(peak - safe_peak)
        # Normalize the panel scale before rebasing, keeping the exponential <= 1.
        normalized = mass / tl.where(max_mass > 0., max_mass, 1.)[:, None]
        w = normalized * tl.exp(panel_peak - safe_peak)[:, None]
        value_weights = w.to(value_dtype)
        values = tl.load(V+((base+col[:,None])*HS+sh)*DV+v[None,:],
                         (j[:,None]<width)&(v[None,:]<DV),0.)
        result = tl.dot(value_weights, values, result * rebase[:, None], input_precision=value_precision)
        rounded_mass = rounded_mass * rebase + tl.sum(value_weights.to(tl.float32), 1)
        if need_log:
            tail = tail * rebase + tl.where(rebase < 1., (z - tail) * rebase, 0.)
            tail += tl.sum(tl.where(w < 1., w, 0.), 1)
            z = z * rebase + tl.sum(w, 1)
        peak = new_peak
        first += width
    result = tl.where(rounded_mass[:, None] > 0.,
                      result / tl.where(rounded_mass > 0., rounded_mass, 1.)[:, None], 0.)
    lm = tl.full((BQ,),-float("inf"),tl.float32)
    if need_log:
        log_z = tl.where(z == 1., libdevice.log1p(tail), tl.log(tl.where(z > 0., z, 1.)))
        lm = tl.where(z > 0., peak + log_z + LS, -float("inf"))
    if O is not None:
        tl.store(O + qo[:, None] * DV + v[None, :], result, v[None, :] < DV)
    if OL is not None and vi == 0:
        tl.store(OL + qo, lm)
    if Blend is not None:
        if use_attention:
            has_l = (lm > -float("inf")) & (lm < float("inf"))
            both = has_a & has_l
            hi = tl.maximum(lm, al)
            lo = tl.minimum(lm, al)
            w = libdevice.exp(tl.where(both, lo - tl.where(both, hi, 0.), -float("inf")))
            a = tl.load(AM + qo[:, None] * DV + v[None, :],
                        has_a[:, None] & (v[None, :] < DV), 0.).to(tl.float32)
            dominant = tl.where((lm >= al)[:, None], result, a)
            other = tl.where((lm >= al)[:, None], a, result)
            mix = dominant + (w / (1. + w))[:, None] * (other - dominant)
            result = tl.where(has_l[:, None], mix, a)
        tl.store(Blend + qo[:, None] * DV + v[None, :], result, v[None, :] < DV)


@triton.jit(do_not_specialize=["T"])
def adaptive_shared_readout_kernel(Q,K,Gate,Route,W,Scale,P,E,L,V,O,OL,AM,AL,Blend,
                                   Width,Anchor,Rel,Good,T,
                                   HQ:tl.constexpr,HS:tl.constexpr,D:tl.constexpr,DV:tl.constexpr,
                                   BT:tl.constexpr,BQ:tl.constexpr,BN:tl.constexpr,BV:tl.constexpr,
                                   LS:tl.constexpr,STAGES:tl.constexpr,
                                   SHIFT_BITS:tl.constexpr,
                                   FirstRoute=None,QView=None,HView=None,KView=None,VView=None,KeyLogView=None,KeyDecay=None):
    bh,chunk = tl.program_id(1),tl.program_id(2)
    b,h = bh//HQ,bh%HQ
    sh = h//(HQ//HS)
    ci = (b.to(tl.int64)*(T//BT)+chunk)*HS+sh
    use_common = tl.load(Good+ci)
    score_precision: tl.constexpr = (
        "ieee" if Q.dtype.element_ty == tl.float32 or K.dtype.element_ty == tl.float32 else "tf32"
    )
    if use_common:
        adaptive_common_tile(
            Route,W,Scale,P,E,L,V,O,OL,AM,AL,Blend,T,HQ,HS,D,DV,BT,BQ,BN,BV,LS,
            STAGES,SHIFT_BITS,
            score_precision,FirstRoute,QView,HView,KView,VView,KeyLogView,KeyDecay,
        )
    else:
        adaptive_group_tile(
            K,Gate,W,P,E,L,V,O,OL,AM,AL,Blend,
            Width,Anchor,Rel,T,HQ,HS,D,DV,BT,BQ,BN,BV,LS,
            score_precision,QView,HView,
        )



@triton.jit(do_not_specialize=["N"])
def pack_key_groups_kernel(Partial,Good,Ids,Count,N,
                           ND:tl.constexpr,PACK:tl.constexpr):
    block=tl.program_id(0)
    local=tl.arange(0,PACK)
    index=block*PACK+local
    d=tl.arange(0,ND)
    valid=tl.load(Partial+index[:,None]*ND+d[None,:],index[:,None]<N,True)
    good=tl.min(valid.to(tl.int32),1)==1
    bad=(index<N)&~good
    rank=tl.cumsum(bad.to(tl.int32),0)-1
    tl.store(Good+index,good,index<N)
    tl.store(Ids+block*PACK+rank,index,bad)
    tl.store(Count+block,tl.sum(bad.to(tl.int32),0))


@triton.jit(do_not_specialize=["T"])
def packed_key_group_plan_kernel(K,G,Route,Epoch,W,Ids,Count,Width,Anchor,Rel,T,
                                 H:tl.constexpr,D:tl.constexpr,BT:tl.constexpr,
                                 BN:tl.constexpr,PACK:tl.constexpr,
                                 DECAY_RANGE:tl.constexpr):
    panel,block=tl.program_id(0),tl.program_id(1)
    length=tl.load(Count+block)
    n=T//BT
    for work in range(length):
        ci=tl.load(Ids+block*PACK+work).to(tl.int64)
        h=ci%H
        chunk=(ci//H)%n
        b=ci//(H*n)
        j = tl.arange(0,BN)
        d = tl.arange(0,D)
        lead = panel*BN
        t = (b.to(tl.int64)*T+chunk*BT+lead+j)*H+h
        keys = tl.load(K+t[None,:]*D+d[:,None]).to(tl.float32)
        gates = tl.load(G+t+H,j+1<BN,0.)
        ep = tl.load(Epoch+t)
        routed = tl.load(Route+t)
        begin = 0
        width = BN
        while begin<BN:
            owned = (j>=begin)&(j<begin+width)
            rel_gates = tl.where(owned&(j+1<begin+width)&(gates>-float("inf")),gates,0.)
            decay = tl.associative_scan(rel_gates,0,add_gate,reverse=True)
            decay_span = tl.min(tl.where(owned,decay,0.),0)
            epoch_start = tl.min(tl.where(owned,ep,9223372036854775807),0)
            epoch_end = tl.max(tl.where(owned,ep,-1),0)
            active = owned&routed
            hi,lo = tl.reduce(
                (tl.where(active[None,:],keys,-float("inf")),
                 tl.where(active[None,:],keys,float("inf"))),1,_combine_key_extrema,
            )
            present = hi != -float("inf")
            hi_safe = tl.where(present,hi,0.)
            range_width = hi_safe - tl.where(present,lo,0.) - decay_span
            incompatible = present&((lo==-float("inf")) | (range_width>32.))
            valid = (tl.max(incompatible.to(tl.int32),0)==0)&(epoch_start==epoch_end)
            if DECAY_RANGE < 32.0:
                valid &= decay_span >= -DECAY_RANGE
            if valid:
                terms = tl.where(active[None,:],keys-hi_safe[:,None]+decay[None,:],-float("inf"))
                peak = tl.max(terms,1)
                peak_safe = tl.where(present,peak,0.)
                w = tl.exp(terms-peak_safe[:,None])
                chosen = tl.min(tl.where(present[:,None] & (terms==peak[:,None]) & active[None,:],
                                         lead+j[None,:],BT),1)
                addr = d[:,None]*BT+lead+j[None,:]
                tl.store(W+ci*BT*D+addr,w,owned[None,:])
                tl.store(Width+ci*BT+lead+begin,width)
                tl.store(Anchor+(ci*BT+lead+begin)*D+d,chosen)
                tl.store(Rel+ci*BT+lead+j,decay,owned)
                begin += width
                width = begin&-begin
            else:
                width //= 2


def chunk_log_state_fwd_o(
    q, k, value, route, p, e, mean, ell, scale,
    attention_mean=None, attention_log_mass=None, output_dtype=torch.float32,
    return_linear=True, return_mean=True, *, chunk_size, linear_output_dtype=torch.float32,
    gates, key_weights, key_shift, key_tile_valid, first_route, readout_decay_range, key_decay=None, blended_out=None,
    kbias_log_mass_shift=None, linear_branch_uses_rope=False,
):
    """Write the requested linear statistics and blended output."""
    if not isinstance(linear_branch_uses_rope, bool):
        raise TypeError("linear_branch_uses_rope must be bool")
    if linear_branch_uses_rope:
        raise ValueError(
            "SO(2) RoPE cannot be folded into a scalar k_bias log-mass shift on Ark's "
            "positive-kernel linear branch (signed inner products break positive mass)."
        )
    if not return_linear and attention_mean is None:
        raise ValueError("omitting linear outputs requires a blended output")
    if kbias_log_mass_shift is not None:
        if attention_log_mass is None:
            raise ValueError("kbias_log_mass_shift requires attention_log_mass")
        if kbias_log_mass_shift.shape != attention_log_mass.shape:
            raise ValueError(
                f"kbias_log_mass_shift must match attention_log_mass shape {tuple(attention_log_mass.shape)}, "
                f"got {tuple(kbias_log_mass_shift.shape)}"
            )
        if kbias_log_mass_shift.device != attention_log_mass.device:
            raise ValueError("kbias_log_mass_shift must be on the same device as attention_log_mass")
        if not bool(torch.isfinite(kbias_log_mass_shift).all().item()):
            raise ValueError("kbias_log_mass_shift must be finite")
        has_att = torch.isfinite(attention_log_mass)
        shifted = (attention_log_mass.double() + kbias_log_mass_shift.double()).to(
            dtype=attention_log_mass.dtype
        )
        attention_log_mass = torch.where(has_att, shifted, attention_log_mass).contiguous()
    batch, tokens, query_heads, features = q.shape
    state_heads = k.shape[2]
    values = value.shape[-1]
    chunks = tokens // chunk_size
    output_shape = (batch, tokens, query_heads, values)
    out = torch.empty(output_shape, device=q.device, dtype=linear_output_dtype) if return_linear and return_mean else None
    log_mass = torch.empty(output_shape[:-1], device=q.device, dtype=torch.float32) if return_linear else None
    blended = blended_out
    if blended is None and attention_mean is not None:
        blended = torch.empty(output_shape, device=q.device, dtype=output_dtype)

    # The 32-key tile fits Hopper shared memory for 129 features padded to 256.
    query_tile, key_tile, value_tile = 64, 32, 128
    query_view = TensorDescriptor.from_tensor(q, [1, query_tile, 1, features])
    state_view = TensorDescriptor.from_tensor(mean, [1, 1, 1, features, value_tile])
    key_tile_shape = [features, key_tile]
    key_view = None if key_decay is not None else TensorDescriptor.from_tensor(
        key_weights, [1, 1, 1, *key_tile_shape],
    )
    key_log_view = TensorDescriptor.from_tensor(k, [1, key_tile, 1, features]) if key_decay is not None else None
    value_view = TensorDescriptor.from_tensor(value, [1, key_tile, 1, value_tile])
    group_shape = (batch, chunks, state_heads)
    width = torch.empty((*group_shape, chunk_size), device=q.device, dtype=torch.int32)
    anchors = torch.empty((*group_shape, chunk_size, features), device=q.device, dtype=torch.int32)
    relative = torch.empty((*group_shape, chunk_size), device=q.device, dtype=torch.float32)
    good = torch.empty(group_shape, device=q.device, dtype=torch.bool)
    pack = 16
    groups = batch * chunks * state_heads
    blocks = host_cdiv(groups, pack)
    ids = torch.empty((blocks, pack), device=q.device, dtype=torch.int32)
    counts = torch.empty((blocks,), device=q.device, dtype=torch.int32)
    pack_key_groups_kernel[(blocks,)](
        key_tile_valid, good, ids, counts, groups, key_tile_valid.shape[-1], pack, num_warps=4,
    )
    packed_key_group_plan_kernel[(chunk_size // key_tile, blocks)](
        k, gates, route, e, key_weights, ids, counts, width, anchors, relative,
        tokens, state_heads, features, chunk_size, key_tile, pack, readout_decay_range, num_warps=4,
    )
    tiles = (chunk_size // query_tile) * host_cdiv(values, value_tile)
    adaptive_shared_readout_kernel[(tiles, batch * query_heads, chunks)](
        q, k, gates, route, key_weights, key_shift, p, e, ell, value,
        out, log_mass, attention_mean, attention_log_mass, blended, width, anchors,
        relative, good, tokens, query_heads, state_heads, features, values,
        chunk_size, query_tile, key_tile, value_tile, math.log(scale), 2, 4,
        FirstRoute=first_route, QView=query_view, HView=state_view, KView=key_view,
        VView=value_view, KeyLogView=key_log_view, KeyDecay=key_decay, num_warps=4,
    )
    return out, log_mass, blended
