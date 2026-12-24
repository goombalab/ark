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
from fla.ops.utils.dot import dot_with_precision
from .prefill_types import KeyScales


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
def _wide_weight_tile(delta, BITS: tl.constexpr):
    # Form 2**BITS * exp(delta) without flushing exp(delta) before scaling.
    half = tl.exp(delta * 0.5) * (2.0 ** (BITS / 2))
    return half * half


@triton.jit
def key_scales_kernel(K, Route, Weight, Maxima, Offset,
                      H: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    ci = tl.program_id(0).to(tl.int64)
    j, d = tl.arange(0, BT), tl.arange(0, BD)
    row = (ci // H * BT + j) * H + ci % H
    offset = (ci * BT + j[:, None]) * D + d[None, :]
    k = tl.load(K + row[:, None] * D + d[None, :], d[None, :] < D, -float("inf")).to(tl.float32)
    active = tl.load(Route + row).to(tl.int1)
    k = tl.where(active[:, None], k, -float("inf"))
    # Balance both ends of each feature's finite range before choosing
    # row offsets. A later key can raise the maximum of a feature that
    # an earlier key needs even when their row maxima are identical.
    top = tl.max(k, 0)
    bottom = tl.min(tl.where(k == -float("inf"), float("inf"), k), 0)
    midpoint = 0.5 * tl.where(top == -float("inf"), 0., top) + 0.5 * tl.where(bottom == float("inf"), 0., bottom)
    offset_k = tl.max(k - midpoint[None, :], 1)
    k_row = tl.where(offset_k == -float("inf"), 0., offset_k)
    centered = k - k_row[:, None]
    peak = tl.max(centered, 0)
    tl.store(Maxima + ci * D + d, peak, d < D)
    tl.store(Offset + ci * BT + j, offset_k)
    k_col = tl.where(peak == -float("inf"), 0., peak)
    if K.dtype.element_ty == tl.float32:
        weights = _exp_terms(k, -k_row[:, None], -k_col[None, :], 0., 0., 0., MASS_SHIFT=44)
    else:
        weights = _wide_weight_tile(centered - k_col[None, :], 44)
    tl.store(Weight + offset, weights, d[None, :] < D)


def key_scales(k, route, chunk_size):
    batch, length, heads, features = k.shape
    chunks = batch * (length // chunk_size) * heads
    weights = k.new_empty((chunks, chunk_size, features), dtype=torch.float32)
    maxima = weights.new_empty((chunks, features))
    offsets = weights.new_empty((chunks, chunk_size))
    key_scales_kernel[(chunks,)](
        k, route, weights, maxima, offsets, heads, features,
        max(16, triton.next_power_of_2(features)), chunk_size, num_warps=4,
    )
    return KeyScales(weights, maxima, offsets)


@triton.jit
def _exp_terms(a, b, c, d, e, f, MASS_SHIFT: tl.constexpr = 0, ACCURATE: tl.constexpr = True):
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
    if MASS_SHIFT and ACCURATE:
        half = libdevice.exp(high * 0.5) * (2.0 ** (MASS_SHIFT / 2))
    else:
        half = tl.exp(high * 0.5) * (2.0 ** (MASS_SHIFT / 2))
    whole = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $1;",
        constraints="=f,f",
        args=[half],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    if MASS_SHIFT and ACCURATE:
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
def scaled_query_tile(q, Maxima, ci, D: tl.constexpr, BD: tl.constexpr, PRECISE: tl.constexpr):
    d = tl.arange(0, BD)
    peak = tl.load(Maxima + ci * D + d, d < D, -float("inf"))
    scores = q + peak[None, :]
    maximum = tl.max(scores, 1)
    shift = tl.where(maximum == -float("inf"), 0., maximum)
    if PRECISE:
        qw = _exp_terms(q, peak[None, :], -shift[:, None], 0., 0., 0., MASS_SHIFT=44)
    else:
        qw = _wide_weight_tile(scores - shift[:, None], 44)
    return qw, maximum


@triton.jit
def score_tile(query_weights, key_weights, SCORE_PRECISION: tl.constexpr):
    if SCORE_PRECISION == "tf32":
        key_weights = tl.inline_asm_elementwise(
            "cvt.rn.tf32.f32 $0, $1;", "=f,f", [key_weights],
            dtype=tl.float32, is_pure=True, pack=1,
        )
    if SCORE_PRECISION == "bf16x3" or SCORE_PRECISION == "nine":
        return dot_with_precision(query_weights, key_weights, SCORE_PRECISION)
    if SCORE_PRECISION == "ieee":
        return tl.dot(query_weights, key_weights, input_precision="ieee")
    return tl.dot(query_weights, key_weights, input_precision="tf32")


@triton.jit
def readout_weights_tile(q, W, Maxima, Offset, Gate, E, P, L, ci, base, sh,
                         HS: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
                         BT: tl.constexpr, BQ: tl.constexpr, qi, PREC: tl.constexpr):
    t = qi * BQ + tl.arange(0, BQ)
    j, d = tl.arange(0, BT), tl.arange(0, BD)
    tok = (base + t) * HS + sh
    col = (base + j) * HS + sh
    offset = tl.load(Offset + ci * BT + j)
    keys = tl.load(W + (ci * BT + j[:, None]) * D + d[None, :], d[None, :] < D, 0.)
    qw, maximum = scaled_query_tile(q, Maxima, ci, D, BD, PREC == "nine")
    mass = score_tile(qw, tl.trans(keys), PREC)
    log_scale = maximum[:, None] + offset[None, :]

    # Form g[j+1] + ... + g[i] directly. The reverse inclusive scan
    # avoids subtracting two nearly equal large decay prefixes.
    epoch = tl.load(E + tok)
    visible = (t[:, None] >= j[None, :]) & (epoch[:, None] == tl.load(E + col)[None, :])
    gate = tl.load(Gate + col + HS, j + 1 < BT, 0.)
    decay = tl.cumsum(tl.where((t[:, None] > j[None, :]) & (gate[None, :] != -float("inf")),
                               gate[None, :], 0.), 1, reverse=True)
    local = tl.where(visible, log_scale + decay, -float("inf"))
    ell = tl.load(L + ci * D + d, d < D, -float("inf"))
    prefix = tl.load(P + tok).to(tl.float32)
    boundary = tl.where(epoch[:, None] == 0, q + ell[None, :] + prefix[:, None], -float("inf"))
    peak = tl.maximum(tl.max(local, 1), tl.max(boundary, 1))
    shift = tl.where(peak == -float("inf"), 0., peak)
    if PREC == "bf16x3" or PREC == "nine":
        factor = _exp_terms(tl.where(visible, maximum[:, None], -float("inf")), offset[None, :], decay, -shift[:, None], 0., 0.,
                            MASS_SHIFT=24, ACCURATE=PREC == "nine")
        bw = _exp_terms(tl.where(epoch[:, None] == 0, q, -float("inf")),
                        ell[None, :], prefix[:, None], -shift[:, None], 0., 0.,
                        MASS_SHIFT=112, ACCURATE=PREC == "nine")
    else:
        factor = _wide_weight_tile(local - shift[:, None], 24)
        bw = _wide_weight_tile(boundary - shift[:, None], 112)
    # Q and K carry 44 bits each. The pair factor needs 24 more to
    # keep small relative weights normal. Remove all 112, keeping 32 bits
    # of headroom for small rows before BF16 conversion and division.
    local_mass = mass * factor
    largest = tl.maximum(tl.max(local_mass, 1), tl.max(bw, 1))
    exponent = (largest.to(tl.int32, bitcast=True) >> 23) - 127
    exponent = tl.where(largest > 0., tl.minimum(112, tl.maximum(-126, exponent + 32)), 112)
    gain = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
    old_shift = shift
    power = (exponent - 112).to(tl.float32)
    shift = old_shift + power * 0.6931471805599453
    if PREC == "nine":
        # Correct the rounding of the log shift in the FP32 VJP. Split
        # ln(2) so the leading product is exact for these integer powers.
        residual = ((old_shift - shift) + power * 0.693145751953125) + power * 1.4286068203094172e-6
        gain *= 1. + residual
    return local_mass * gain[:, None], bw * gain[:, None], shift, factor * gain[:, None]


@triton.jit(do_not_specialize=["T"])
def matrix_readout_kernel(Gate, W, Maxima, Offset, P, E, L, V, O, OL, AM, AL, Blend, T,
                          HQ: tl.constexpr, HS: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
                          BT: tl.constexpr, BQ: tl.constexpr, BV: tl.constexpr,
                          LS: tl.constexpr, SCORE_PRECISION: tl.constexpr, QueryView, StateView):
    tile = tl.program_id(0)
    bh, chunk = tl.program_id(1), tl.program_id(2)
    qi, vi = tile // tl.cdiv(DV, BV), tile % tl.cdiv(DV, BV)
    b, h = bh // HQ, bh % HQ
    sh = h // (HQ // HS)
    ci = (b.to(tl.int64) * (T // BT) + chunk) * HS + sh
    t = qi * BQ + tl.arange(0, BQ)
    d = tl.arange(0, D)
    j = tl.arange(0, BT)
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
    # Keep FP32 mass reductions identical with and without log export.
    if OL is None and value_dtype != tl.float32:
        need_log = use_attention
    q = QueryView.load([b, chunk * BT + qi * BQ, h, 0]).reshape(BQ, D).to(tl.float32)
    w, b_w, peak, _ = readout_weights_tile(
        q, W, Maxima, Offset, Gate, E, P, L, ci, base, sh, HS, D, D, BT, BQ, qi, SCORE_PRECISION,
    )
    lm = tl.full((BQ,), -float("inf"), tl.float32)
    if need_log:
        z = tl.sum(b_w, 1) + tl.sum(w, 1)
        tail = tl.sum(tl.where(b_w < 1., b_w, 0.), 1) + tl.sum(tl.where(w < 1., w, 0.), 1)
        log_z = tl.where((z == 1.) & (tail < 0.5), libdevice.log1p(tail), tl.log(tl.where(z > 0., z, 1.)))
        lm = tl.where(z > 0., peak + log_z + LS, -float("inf"))
    state = StateView.load([b, chunk, sh, 0, vi * BV]).reshape(D, BV)
    values = tl.load(V + ((base + j[:, None]) * HS + sh) * DV + v[None, :], v[None, :] < DV, 0.)
    b_w = b_w.to(value_dtype)
    w = w.to(value_dtype)
    result = tl.dot(b_w, state.to(value_dtype), input_precision=value_precision)
    result = tl.dot(w, values, result, input_precision=value_precision)
    rounded_mass = tl.sum(b_w.to(tl.float32), 1) + tl.sum(w.to(tl.float32), 1)
    result = tl.where(rounded_mass[:, None] > 0.,
                      tl.div_rn(result, tl.where(rounded_mass > 0., rounded_mass, 1.)[:, None]), 0.)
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
            ratio = libdevice.exp(tl.where(both, lo - tl.where(both, hi, 0.), -float("inf")))
            a = tl.load(AM + qo[:, None] * DV + v[None, :],
                        has_a[:, None] & (v[None, :] < DV), 0.).to(tl.float32)
            dominant = tl.where((lm >= al)[:, None], result, a)
            other = tl.where((lm >= al)[:, None], a, result)
            mix = dominant + (ratio / (1. + ratio))[:, None] * (other - dominant)
            result = tl.where(has_l[:, None], mix, a)
        tl.store(Blend + qo[:, None] * DV + v[None, :], result, v[None, :] < DV)


def chunk_log_state_fwd_o(
    q, k, value, route, p, e, mean, ell, scale,
    attention_mean=None, attention_log_mass=None, output_dtype=torch.float32,
    return_linear=True, return_mean=True, *, chunk_size, linear_output_dtype=torch.float32,
    gates, blended_out=None,
):
    """Write the requested linear statistics and blended output."""
    if not return_linear and attention_mean is None:
        raise ValueError("omitting linear outputs requires a blended output")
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

    score_precision = "ieee" if torch.float32 in (q.dtype, k.dtype) else "tf32"
    query_tile, value_tile = 64, min(128, values)
    query_view = TensorDescriptor.from_tensor(q, [1, query_tile, 1, features])
    state_view = TensorDescriptor.from_tensor(mean, [1, 1, 1, features, value_tile])
    keys = key_scales(k, route, chunk_size)
    tiles = (chunk_size // query_tile) * host_cdiv(values, value_tile)
    matrix_readout_kernel[(tiles, batch * query_heads, chunks)](
        gates, *keys, p, e, ell, value, out, log_mass,
        attention_mean, attention_log_mass, blended, tokens,
        query_heads, state_heads, features, values, chunk_size, query_tile,
        value_tile, math.log(scale),
        score_precision,
        query_view, state_view, num_warps=8 if features >= 128 else 4, num_stages=1,
    )
    return out, log_mass, blended
