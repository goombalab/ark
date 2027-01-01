"""Chunked training and inference QK construction and normalized output in log space.

Strictly lower tiles use feature-wise key scales and query-wise shifts.
Diagonal tiles normalize individual pairs so future keys never set the scale.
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
from fla.utils import host_cdiv


@triton.jit
def _safe_mean_interpolation(dominant, other, probability):
    # Halve before subtracting so opposite finite extremes cannot overflow.
    # The smaller branch has probability at most 1/2.
    half_difference = other * 0.5 - dominant * 0.5
    return tl.fma(probability * 2., half_difference, dominant)


# Move the subnormal FP32 range into the normal range for tensor cores.
_MASS_SCALE = tl.constexpr(2.0 ** 32)
# Leave room for the scaled mass and summation of a full readout row.
_VALUE_EXPONENT_LIMIT = tl.constexpr(80)
_LOG_FP32_MAX = tl.constexpr(math.log(torch.finfo(torch.float32).max))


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
    half = libdevice.exp(high * 0.5) * (2.0 ** (MASS_SHIFT / 2))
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
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[whole, correction],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _query_offset(q):
    # Center on the largest feature whose exponential fits in FP32. A lone
    # larger log must cancel its key before it can set the row scale. The
    # minimum retains the shared offset of rows entirely above that range.
    peak = tl.max(tl.where(q < _LOG_FP32_MAX, q, 0.), 1)
    floor = tl.min(tl.where(q == -float("inf"), float("inf"), q), 1)
    common = tl.where(floor == float("inf"), 0., tl.maximum(floor, peak))
    return common - tl.clamp(common, -1., 1.)


@triton.jit
def _causal_keys(K, Route, Gate, E, base, sh, kj, HS: tl.constexpr, D: tl.constexpr):
    # A strictly lower rectangle sees the entire key tile after its last
    # reset. Include decay through that tile's end before choosing scales.
    # The remaining decay is common to all its keys for each query.
    i = tl.arange(0, 16)
    d = tl.arange(0, max(16, triton.next_power_of_2(D)))
    key = (base + kj * 16 + i) * HS + sh
    epoch = tl.load(E + (base + kj * 16 + 15) * HS + sh)
    active = tl.load(Route + key).to(tl.int1) & (tl.load(E + key) == epoch)
    g = tl.load(Gate + key + HS, i < 15, 0.)
    decay = tl.cumsum(tl.where(g == -float("inf"), 0., g), 0, reverse=True)
    k = tl.load(K + key[:, None] * D + d[None, :], d[None, :] < D, -float("inf")).to(tl.float32)
    k = tl.where(active[:, None], k, -float("inf"))
    shifted = k + decay[:, None]
    km = tl.max(shifted, 0)
    center = tl.where(km == -float("inf"), 0., km)
    delta = shifted - center[None, :]
    # Recover decay lost to rounding when a large key cancels its query.
    # Recenter before exponentiation so even a large residual cannot overflow.
    recovered = shifted - k
    error = (k - (shifted - recovered)) + (decay[:, None] - recovered)
    delta += tl.where(shifted == -float("inf"), 0., error)
    peak = tl.max(delta, 0)
    adjustment = tl.where(peak == -float("inf"), 0., peak)
    delta -= adjustment[None, :]
    # Peel off the common factor of each key after centering. The
    # readout applies the decay directly to avoid a rounded log sum.
    peak_key = tl.max(delta, 1)
    key_shift = tl.where(peak_key == -float("inf"), 0., peak_key)
    kp = libdevice.exp(delta - key_shift[:, None]) * _MASS_SCALE
    return kp, km, adjustment, active, key_shift - decay


@triton.jit
def _center_queries(Q, base, h, qi, HQ: tl.constexpr, D: tl.constexpr, Offset=None):
    i = tl.arange(0, 16)
    d = tl.arange(0, max(16, triton.next_power_of_2(D)))
    row = (base + qi * 16 + i) * HQ + h
    q = tl.load(Q + row[:, None] * D + d[None, :], d[None, :] < D, -float("inf")).to(tl.float32)
    offset = _query_offset(q) if Offset is None else tl.load(Offset + row)
    return q - offset[:, None]


@triton.jit
def _causal_queries(centered, km, adjustment):
    q = centered + km[None, :]
    q += adjustment[None, :]
    qm = tl.max(q, 1)
    qp = libdevice.exp(q - tl.where(qm == -float("inf"), 0., qm)[:, None])
    return qp, qm


@triton.jit(do_not_specialize=["T"])
def _lower_scores(Q, K, Route, Gate, E, Scores, T, HQ: tl.constexpr, HS: tl.constexpr,
                  D: tl.constexpr, BT: tl.constexpr, GROUP: tl.constexpr = 1, Offset=None):
    kj, chunk, bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if kj >= BT // 16 - 1:
        return
    base = (bh // (HQ // GROUP)).to(tl.int64) * T + chunk * BT
    first = bh % (HQ // GROUP) * GROUP
    # Reuse the same key factors across query heads and later query tiles.
    k, km, adjustment, _, key_shift = _causal_keys(
        K, Route, Gate, E, base, first // (HQ // HS), kj, HS, D,
    )
    for item in tl.range(0, (BT // 16 - kj - 1) * GROUP, num_stages=1):
        qi = kj + 1 + item // GROUP
        h = first + item % GROUP
        q, shift = _causal_queries(_center_queries(Q, base, h, qi, HQ, D, Offset), km, adjustment)
        precision: tl.constexpr = "ieee" if Q.dtype.element_ty == tl.float32 else "tf32x3"
        mass = tl.dot(q, tl.trans(k), input_precision=precision)
        log = tl.where(mass > 0, shift[:, None] + (libdevice.log(mass / _MASS_SCALE) + key_shift[None, :]), -float("inf"))
        t, j = qi * 16 + tl.arange(0, 16), kj * 16 + tl.arange(0, 16)
        tl.store(Scores + ((base + t[:, None]) * HQ + h) * BT + j[None, :], log)
        tl.store(Scores + ((base + j[:, None]) * HQ + h) * BT + t[None, :], -float("inf"))


@triton.jit(do_not_specialize=["T"])
def _diagonal_scores(Q, K, Route, Scores, T, HQ: tl.constexpr, HS: tl.constexpr,
                      D: tl.constexpr, BT: tl.constexpr, BLOCK: tl.constexpr, Offset=None):
    # Log features can have disjoint extrema. A shared key scale can
    # erase all visible mass, so reduce each pair about its own maximum.
    tile, chunk, bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = bh // HQ, bh % HQ
    sh = h // (HQ // HS)
    base = b.to(tl.int64) * T + chunk * BT
    origin = tile // 4 * 16
    rows = origin + tile % 4 // 2 * BLOCK + tl.arange(0, BLOCK)
    cols = origin + tile % 2 * BLOCK + tl.arange(0, BLOCK)
    dest = Scores + ((base + rows[:, None]) * HQ + h) * BT + cols[None, :]
    if tile % 4 == 1:
        tl.store(dest, -float("inf"))
        return
    d = tl.arange(0, D)
    q = tl.load(Q + ((base + rows[:, None]) * HQ + h) * D + d[None, :]).to(tl.float32)
    k = tl.load(K + ((base + cols[:, None]) * HS + sh) * D + d[None, :]).to(tl.float32)
    active = tl.load(Route + (base + cols) * HS + sh).to(tl.int1)
    offset = _query_offset(q)
    if Offset is not None:
        # Only the two on-diagonal subtiles own their query rows.
        tl.store(Offset + (base + rows) * HQ + h, offset, rows == cols)
    q = q - offset[:, None]
    # Keep pair lanes adjacent so a thread can reduce several features
    # locally before sharing its partial sums with the rest of the warp.
    terms = tl.trans(q)[:, :, None] + tl.trans(k)[:, None, :]
    peak = tl.max(terms, 0)
    shift = tl.where(peak == -float("inf"), 0., peak)
    if Q.dtype.element_ty == tl.float32:
        total = tl.sum(_exp_terms(tl.trans(q)[:, :, None], tl.trans(k)[:, None, :],
                                  -shift[None, :, :], 0., 0., 0., MASS_SHIFT=2), 0) * 0.25
        score = shift + libdevice.log(tl.where(total > 0, total, 1.))
    else:
        # Keep unit-scale feature sums in their natural coordinates. This
        # avoids subtracting and restoring a small peak around log(sum).
        shift -= tl.clamp(shift, 0., 1.)
        total = tl.sum(libdevice.exp(terms - shift[None, :, :]), 0)
        score = shift + libdevice.log(tl.where(total > 0, total, 1.))
    visible = (rows[:, None] >= cols[None, :]) & active[None, :] & (total > 0)
    tl.store(dest, tl.where(visible, score, -float("inf")))


def _log_scores(q, k, route, gates, epoch, chunk_size):
    batch, tokens, heads, features = q.shape
    scores = q.new_empty((batch, tokens, heads, chunk_size), dtype=torch.float32)
    block = 8
    tiles = chunk_size // 16
    grid = (4 * tiles, tokens // chunk_size, batch * heads)
    group = heads // k.shape[2]
    offset = q.new_empty((batch, tokens, heads), dtype=torch.float32)
    _diagonal_scores[grid](q, k, route, scores, tokens, heads, k.shape[2], features, chunk_size, block,
                           Offset=offset, num_warps=min(8, max(1, features // 32)))
    _lower_scores[(tiles - 1, grid[1], batch * k.shape[2])](
        q, k, route, gates, epoch, scores, tokens, heads, k.shape[2], features, chunk_size,
        GROUP=group, Offset=offset, num_warps=max(1, features // 64),
    )
    return scores, offset


@triton.jit
def readout_weights_tile(query, Scores, Gate, E, P, L, ci, base, sh,
                         HS: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
                         BT: tl.constexpr, BQ: tl.constexpr, qi, h, G: tl.constexpr, Offset=None):
    q = query.to(tl.float32)
    t = qi * BQ + tl.arange(0, BQ)
    offset = _query_offset(q) if Offset is None else tl.load(Offset + (base + t) * (HS * G) + h)
    q = q - offset[:, None]
    j, d = tl.arange(0, BT), tl.arange(0, BD)
    tok = (base + t) * HS + sh
    col = (base + j) * HS + sh
    log_scale = tl.load(Scores + (base + t[:, None]) * (HS * G) * BT + h * BT + j[None, :],
                        t[:, None] >= j[None, :], -float("inf"))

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
    if query.dtype == tl.float32:
        w = _exp_terms(tl.where(visible, log_scale, -float("inf")), decay, -shift[:, None], 0., 0., 0., MASS_SHIFT=2)
        bw = _exp_terms(tl.where(epoch[:, None] == 0, q, -float("inf")), ell[None, :], prefix[:, None],
                        -shift[:, None], 0., 0., MASS_SHIFT=2)
        return w * 0.25, bw * 0.25, shift + offset, offset
    else:
        return libdevice.exp(local - shift[:, None]), libdevice.exp(boundary - shift[:, None]), shift + offset, offset


@triton.jit
def _scaled_contraction_inputs(weights, values):
    magnitude = tl.max(tl.abs(values.to(tl.float32)), 1)
    factor = tl.where(magnitude >= 2.0 ** _VALUE_EXPONENT_LIMIT, _MASS_SCALE, 1.)
    scaled = (weights * factor[None, :]).to(tl.bfloat16)
    normalized = (values.to(tl.float32) / factor[:, None]).to(tl.bfloat16)
    return scaled, normalized, tl.sum(scaled.to(tl.float32) / factor[None, :], 1)


@triton.jit(do_not_specialize=["T"])
def matrix_readout_kernel(Gate, Scores, Offset, P, E, L, V, O, OL, AM, AL, Blend, T,
                          HQ: tl.constexpr, HS: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
                          BT: tl.constexpr, BQ: tl.constexpr, BV: tl.constexpr,
                          LS: tl.constexpr, QueryView, StateView):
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
    q = QueryView.load([b, chunk * BT + qi * BQ, h, 0]).reshape(BQ, D)
    w, b_w, peak, _ = readout_weights_tile(
        q, Scores, Gate, E, P, L, ci, base, sh, HS, D, D, BT, BQ, qi, h, HQ // HS, Offset,
    )
    lm = tl.full((BQ,), -float("inf"), tl.float32)
    if need_log:
        z = tl.sum(b_w, 1) + tl.sum(w, 1)
        tail = tl.sum(tl.where(b_w < 1., b_w, 0.), 1) + tl.sum(tl.where(w < 1., w, 0.), 1)
        log_z = tl.where((z == 1.) & (tail < 0.5), libdevice.log1p(tail), libdevice.log(tl.where(z > 0., z, 1.)))
        lm = tl.where(z > 0., peak + log_z + LS, -float("inf"))
    state = StateView.load([b, chunk, sh, 0, vi * BV]).reshape(D, BV)
    values = tl.load(V + ((base + j[:, None]) * HS + sh) * DV + v[None, :], v[None, :] < DV, 0.)
    # Scale each value vector independently. Future keys must not change
    # the precision of an earlier row. Undo the scale in its own weight.
    if value_dtype == tl.bfloat16:
        w, values, local_mass = _scaled_contraction_inputs(w, values)
        b_w, state, boundary_mass = _scaled_contraction_inputs(b_w, state)
        rounded_mass = boundary_mass + local_mass
    else:
        b_w = b_w.to(value_dtype)
        w = w.to(value_dtype)
        rounded_mass = tl.sum(b_w.to(tl.float32), 1) + tl.sum(w.to(tl.float32), 1)
    result = tl.dot(b_w, state.to(value_dtype), input_precision=value_precision)
    result = tl.dot(w, values, result, input_precision=value_precision)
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
            mix = _safe_mean_interpolation(dominant, other, (ratio / (1. + ratio))[:, None])
            result = tl.where(has_l[:, None], mix, a)
        tl.store(Blend + qo[:, None] * DV + v[None, :], result, v[None, :] < DV)


def chunk_log_state_fwd_o(
    q, k, value, route, p, e, mean, ell, scale,
    attention_mean=None, attention_log_mass=None, output_dtype=torch.float32,
    return_linear=True, return_mean=True, *, chunk_size, linear_output_dtype=torch.float32,
    gates, blended_out=None, prepared_scores=None,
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

    # Bound shared memory for wide FP32 state and query descriptors.
    # For the FP32 attention output used by AMP training, four warps
    # process 32 rows with less cross-warp communication.
    half_tile = (
        features == values == 64 and q.dtype == value.dtype == torch.bfloat16
        and blended is not None and blended.dtype == torch.float32
    )
    query_tile = 32 if half_tile else 64
    value_tile = min(64 if features > 128 else 128, values)
    query_view = TensorDescriptor.from_tensor(q, [1, query_tile, 1, features])
    state_view = TensorDescriptor.from_tensor(mean, [1, 1, 1, features, value_tile])
    if prepared_scores is None:
        prepared_scores = _log_scores(q, k, route, gates, e, chunk_size)
    scores, offset = prepared_scores
    tiles = (chunk_size // query_tile) * host_cdiv(values, value_tile)
    matrix_readout_kernel[(tiles, batch * query_heads, chunks)](
        gates, scores, offset, p, e, ell, value, out, log_mass,
        attention_mean, attention_log_mass, blended, tokens,
        query_heads, state_heads, features, values, chunk_size, query_tile,
        value_tile, math.log(scale),
        query_view, state_view, num_warps=8 if features >= 64 and not half_tile else 4, num_stages=1,
    )
    return out, log_mass, blended
