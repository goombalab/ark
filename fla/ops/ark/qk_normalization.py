"""Normalize Ark Q/K projections and prepare recurrent features.

Grouped streams retain independent statistics and affine parameters. Recurrent
preactivations stay FP32 through log-feature evaluation. The existing FP64
normalization for FP32 inputs preserves the singleton reference error budget.
"""

from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from fla.modules.layernorm import LayerNorm, RMSNorm, layer_norm_bwd
from fla.modules.linear import _can_bypass_module_calls
from fla.modules.layernorm import _grouped_log_feature_grad_kernel as _log_norm_grad_kernel

from fla.ops.ark.projections import ArkProjectionOutputs
from fla.utils import host_cdiv, host_next_power_of_2, use_eager_pdl

if TYPE_CHECKING:
    from fla.layers.ark import Ark


# With |x| <= 1e18 / D, the unscaled sum of D squares is at most 1e36 / D,
# leaving headroom below the FP32 maximum.
_UNSCALED_NORM_LIMIT = tl.constexpr(1.0e18)
# Scale the largest finite input below 2**48 without rounding its significand.
_NORM_DOWNSCALE = tl.constexpr(2.0 ** -80)


class ArkNormalizedFeatures(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    recurrent_features: Tuple[torch.Tensor, torch.Tensor]
    q_feature_preactivation: Optional[torch.Tensor]
    k_feature_preactivation: Optional[torch.Tensor]


class _ArkNormStream:
    """Run the grouped kernel's normalization tile inside a PyTorch module call."""

    def forward(self, x, *, feature_map=None, is_decode=False):
        return _normalize_streams((x,), (self,), feature_map, True, torch.float32, is_decode)[0]


class ArkRMSNorm(_ArkNormStream, RMSNorm):
    pass


class ArkLayerNorm(_ArkNormStream, LayerNorm):
    pass


_ARK_NORMS = (ArkRMSNorm, ArkLayerNorm)


def normalize_ark(
    layer: "Ark",
    projected: ArkProjectionOutputs,
    *,
    is_decode: bool,
    retain_preactivations: bool = False,
) -> ArkNormalizedFeatures:
    """Return ready-to-use features regardless of the normalization fast path.

    Training, autograd, and attention materialization retain preactivations.
    Otherwise fused log-feature prefill may omit them to avoid materializing
    tensors that recurrence does not consume. Decode retains its existing
    normalization outputs, including preactivations.
    """
    q, k = projected.q, projected.k
    q_pre, k_pre = projected.q_feature_preactivation, projected.k_feature_preactivation
    recurrent_features = None
    bf16_logs = not is_decode and q.dtype == k.dtype == torch.bfloat16
    if layer.qk_norm:
        inputs = (q_pre, k_pre, q, k)
        modules = (layer.q_norm_lin, layer.k_norm_lin, layer.q_norm_attn, layer.k_norm_attn)
        log_map = {"exp": "log_exp", "1+elu": "log_1plus_elu", "relu": "log_relu"}[layer.feature_map]
        if _can_bypass_module_calls(modules, supported_types=_ARK_NORMS):
            values = qk_norm(
                inputs, modules, is_decode=is_decode,
                feature_map=log_map,
                return_linear=is_decode or retain_preactivations or layer.training or torch.is_grad_enabled(),
                log_dtype=torch.bfloat16 if bf16_logs else torch.float32,
            )
            q_pre, k_pre, q, k = values[:4]
            recurrent_features = values[4:]
        else:
            # PyTorch owns hook ordering, replacement values and backward hooks.
            streams = []
            for i, (module, x) in enumerate(zip(modules, inputs)):
                if type(module) in _ARK_NORMS and "forward" not in vars(module):
                    streams.append(module(x, feature_map=log_map if i < 2 else None, is_decode=is_decode))
                else:
                    streams.append(module(x))
            q_pre, k_pre, q, k = streams
    if recurrent_features is None:
        recurrent_features = (layer.log_feature_fn(q_pre), layer.log_feature_fn(k_pre))
        if bf16_logs:
            recurrent_features = tuple(feature.to(torch.bfloat16) for feature in recurrent_features)
    return ArkNormalizedFeatures(q, k, recurrent_features, q_pre, k_pre)


@triton.jit
def _row_sum_tile(values, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    total = values
    for level in tl.static_range(32):
        if (1 << level) < WIDTH:
            a, b = tl.split(tl.reshape(total, (ROWS, WIDTH >> (level + 1), 2)))
            total = a + b
    return tl.reshape(total, (ROWS,))


@triton.jit
def _row_square_sum_tile(values, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    if WIDTH == 1:
        return tl.reshape(values * values, (ROWS,))
    else:
        a, b = tl.split(tl.reshape(values, (ROWS, WIDTH // 2, 2)))
        # Use the same fused pair and reduction order regardless of whether
        # normalized preactivations or statistics are exported.
        pairs = tl.fma(a, a, b * b)
        return _row_sum_tile(pairs, ROWS, WIDTH // 2)


@triton.jit
def _qk_norm_forward_tile(
    X,
    W,
    B,
    Y,
    L,
    M,
    R,
    T,
    D: tl.constexpr,
    HEADS: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    EPS,
    RMS: tl.constexpr,
    FEATURE_MAP: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    block,
    DECODE: tl.constexpr,
):
    # Preserve runtime-scalar FP32 rounding when epsilon is specialized.
    EPS = tl.full((), EPS, tl.float32)
    r = block * BT + tl.arange(0, BT)
    c = tl.arange(0, BD)
    x = tl.load(
        X + (r // HEADS)[:, None].to(tl.int64) * TOKEN_STRIDE + (r % HEADS)[:, None] * D + c[None, :], (r[:, None] < T) & (c[None, :] < D), other=0
    ).to(tl.float32)
    fp32_decode: tl.constexpr = X.dtype.element_ty == tl.float32 and DECODE
    scaled: tl.constexpr = X.dtype.element_ty == tl.bfloat16 or fp32_decode
    if scaled:
        peak = tl.max(tl.abs(x), 1)
        factor = tl.where(peak > _UNSCALED_NORM_LIMIT / D, _NORM_DOWNSCALE, 1.0)
        x = x * factor[:, None]
    elif X.dtype.element_ty == tl.float32:
        x = x.to(tl.float64)
    if RMS:
        mean = tl.full((BT,), 0, tl.float32)
        center = x
    else:
        if fp32_decode:
            # Average differences so a large common offset cannot erase the mean residual.
            origin = tl.gather(x, tl.full((BT, 1), 0, tl.int32), axis=1)
            x = tl.where(c[None, :] < D, x - origin, 0.)
        # Specify the FP32 mean division independently of optional statistics
        # stores; otherwise reciprocal multiplication can fold into centering.
        total = _row_sum_tile(x, BT, BD) if FEATURE_MAP == "log_relu" else tl.sum(x, 1)
        mean = (total / D if X.dtype.element_ty == tl.float32
                else tl.div_rn(total, D))
        center = tl.where(c[None, :] < D, x - mean[:, None], 0.0)
    if FEATURE_MAP == "log_relu":
        var = _row_square_sum_tile(center, BT, BD) / D
    else:
        var = tl.sum(center * center, 1) / D
    if scaled:
        # A constant row still needs its original inverse standard deviation.
        stat_factor = factor if RMS else tl.where(var == 0., 1., factor)
        EPS = EPS * stat_factor * stat_factor
    if X.dtype.element_ty == tl.float32 and not DECODE:
        # Keep the FP32 reference budget at singleton/near-zero outputs.
        rs = 1.0 / libdevice.sqrt_rn(var + EPS.to(tl.float64))
    elif not DECODE and (FEATURE_MAP == "log_exp" or FEATURE_MAP == "log_1plus_elu"):
        rs = tl.rsqrt(var + EPS)
    else:
        rs = 1 / tl.sqrt(var + EPS)
    if not RMS and M is not None:
        if fp32_decode:
            mean += tl.reshape(origin, (BT,))
        if scaled:
            mean = mean / factor
        tl.store(M + r, mean, r < T)
    if R is not None:
        tl.store(R + r, rs * stat_factor if scaled else rs, r < T)
    y = center * rs[:, None]
    if W is not None:
        y = y * tl.load(W + c, c < D, other=0).to(tl.float32)
    if B is not None:
        y = y + tl.load(B + c, c < D, other=0).to(tl.float32)
    normalized = y.to(tl.float32) if FEATURE_MAP != "none" else y.to(X.dtype.element_ty)
    # EXP log-features share FP32 normalized output storage. Write it once.
    if Y is not None and (FEATURE_MAP != "log_exp" or L.dtype.element_ty == tl.bfloat16):
        tl.store(
            Y + r[:, None] * D + c[None, :], normalized, (r[:, None] < T) & (c[None, :] < D)
        )
    if FEATURE_MAP != "none":
        z = normalized.to(tl.float32)
        if FEATURE_MAP == "log_exp":
            log = z
        elif FEATURE_MAP == "log_relu":
            positive = z > 0
            log = tl.where(positive, libdevice.log(tl.where(positive, z, 1.0)), -float("inf"))
            log = tl.where((z == z) & (tl.abs(z) != float("inf")), log, float("nan"))
        else:
            pos = z >= 0
            log = tl.where(pos, libdevice.log1p(tl.abs(z)), z)
        tl.store(
            L + r[:, None] * D + c[None, :], log, (r[:, None] < T) & (c[None, :] < D)
        )


@triton.jit(do_not_specialize=["T"])
def _norm_stream_kernel(X, W, B, Y, L, M, R, T, D: tl.constexpr, H: tl.constexpr,
                        stride: tl.constexpr, eps, rms: tl.constexpr, feature: tl.constexpr,
                        tile: tl.constexpr, decode: tl.constexpr):
    _qk_norm_forward_tile(X, W, B, Y, L, M, R, T, D, H, stride, eps, rms, feature,
                          tile, triton.next_power_of_2(D), tl.program_id(0), decode)


@triton.jit(do_not_specialize=["T0", "T1", "T2", "T3"])
def _qk_norm_forward_kernel(
    X0,
    X1,
    X2,
    X3,
    W0,
    W1,
    W2,
    W3,
    B0,
    B1,
    B2,
    B3,
    Y0,
    Y1,
    Y2,
    Y3,
    L0,
    L1,
    M0,
    M1,
    M2,
    M3,
    R0,
    R1,
    R2,
    R3,
    HS: tl.constexpr,
    SS: tl.constexpr,
    T0,
    T1,
    T2,
    T3,
    DS: tl.constexpr,
    ES: tl.constexpr,
    RS: tl.constexpr,
    BT: tl.constexpr,
    FEATURE_MAP: tl.constexpr,
    DECODE: tl.constexpr,
    RELEASE_APPEND: tl.constexpr = False,
):
    if RELEASE_APPEND:
        tl.extra.cuda.gdc_launch_dependents()
    s = tl.program_id(0)
    n0 = tl.cdiv(T0, BT)
    n1 = tl.cdiv(T1, BT)
    n2 = tl.cdiv(T2, BT)
    if s < n0:
        _qk_norm_forward_tile(
            X0,
            W0,
            B0,
            Y0,
            L0,
            M0,
            R0,
            T0,
            DS[0],
            HS[0],
            SS[0],
            ES[0],
            RS[0],
            FEATURE_MAP,
            BT,
            triton.next_power_of_2(DS[0]),
            s,
            DECODE,
        )
    elif s < n0 + n1:
        _qk_norm_forward_tile(
            X1,
            W1,
            B1,
            Y1,
            L1,
            M1,
            R1,
            T1,
            DS[1],
            HS[1],
            SS[1],
            ES[1],
            RS[1],
            FEATURE_MAP,
            BT,
            triton.next_power_of_2(DS[1]),
            s - n0,
            DECODE,
        )
    elif s < n0 + n1 + n2:
        _qk_norm_forward_tile(
            X2,
            W2,
            B2,
            Y2,
            L0,
            M2,
            R2,
            T2,
            DS[2],
            HS[2],
            SS[2],
            ES[2],
            RS[2],
            "none",
            BT,
            triton.next_power_of_2(DS[2]),
            s - n0 - n1,
            DECODE,
        )
    else:
        _qk_norm_forward_tile(
            X3,
            W3,
            B3,
            Y3,
            L0,
            M3,
            R3,
            T3,
            DS[3],
            HS[3],
            SS[3],
            ES[3],
            RS[3],
            "none",
            BT,
            triton.next_power_of_2(DS[3]),
            s - n0 - n1 - n2,
            DECODE,
        )


def _token_stride(x):
    # With one token per sequence, successive tokens are separated by the
    # batch stride. A packed QKV view can have padding between requests.
    return x.stride(0) if x.shape[1] == 1 else x.stride(1)


def _qk_norm_forward(eps, rms, tile, warps, feature_map, args, *, need_stats, return_linear, log_dtype=torch.float32, is_decode=False):
    n = len(eps)
    xs, ws, bs = args[:n], args[n:2*n], args[2*n:3*n]
    def supported(x):
        return (x.ndim == 4 and x.stride(-1) == 1 and x.stride(-2) == x.shape[-1]
                and (x.shape[0] == 1 or x.stride(0) == x.shape[1] * _token_stride(x)))
    sources, hs, ss = [], [], []
    for x in xs:
        layout_supported = supported(x)
        if not layout_supported:
            x = x.contiguous()
            layout_supported = supported(x)
        sources.append(x)
        hs.append(x.shape[-2] if layout_supported else 1)
        ss.append(_token_stride(x) if layout_supported else x.shape[-1])
    xs, hs, ss = tuple(sources), tuple(hs), tuple(ss)
    ws = tuple(w.contiguous() if w is not None else None for w in ws)
    bs = tuple(b.contiguous() if b is not None else None for b in bs)
    assert all(
        x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        for x in xs
    )
    ds = tuple(x.shape[-1] for x in xs)
    ts = tuple(x.numel() // d for x, d in zip(xs, ds))
    ys = tuple(
        torch.empty(x.shape, device=x.device, dtype=torch.float32 if feature_map and i < 2 else x.dtype) if return_linear or i >= 2 else None
        for i, x in enumerate(xs)
    )
    # Distinct views preserve shared FP32 storage while giving compiled autograd
    # separate normalized and log-feature outputs.
    ls = tuple(
        ys[i].view_as(ys[i]) if feature_map == "log_exp" and ys[i] is not None and log_dtype == torch.float32
        else torch.empty(x.shape, device=x.device, dtype=log_dtype)
        for i, x in enumerate(xs[:2])
    ) if feature_map else (None, None)
    ms = tuple(
        None if rms[i] or not need_stats else torch.empty(t, device=xs[0].device)
        for i, t in enumerate(ts)
    )
    rs = tuple(torch.empty(t, device=xs[0].device) if need_stats else None for t in ts)
    if max(ts) and n == 1:
        _norm_stream_kernel[(host_cdiv(ts[0], tile),)](
            xs[0], ws[0], bs[0], ys[0], ls[0], ms[0], rs[0], ts[0], ds[0],
            hs[0], ss[0], eps[0], rms[0], feature_map or "none", tile, is_decode, num_warps=warps,
        )
    elif max(ts):
        _qk_norm_forward_kernel[(sum(host_cdiv(t, tile) for t in ts),)](
            *xs,
            *ws,
            *bs,
            *ys,
            *ls,
            *ms,
            *rs,
            hs,
            ss,
            *ts,
            ds,
            eps,
            rms,
            tile,
            feature_map or "none",
            is_decode,
            RELEASE_APPEND=is_decode and use_eager_pdl(xs[0].device),
            num_warps=warps,
            num_stages=1,
        )
    return xs, ws, bs, ys, ls, ms, rs


@triton.jit
def _normalization_sum(values, D: tl.constexpr, BC: tl.constexpr):
    # Fold the two halves in the original butterfly order, keeping only
    # the first copy of each partial sum.
    if BC > 1 and BC <= 64:
        halves = tl.reshape(values, (values.shape[0], 2, BC // 2))
        a, b = tl.split(tl.permute(halves, (0, 2, 1)))
        return _normalization_sum(a + b, D, BC // 2)
    else:
        return tl.sum(values, 1)


@triton.jit
def _qk_norm_backward_tile(X, DY, DL, W, B, DX, rows, valid_rows,
                          D: tl.constexpr, EPS: tl.constexpr, RMS: tl.constexpr,
                          FEATURE_MAP: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    cols = tl.arange(0, BC)
    mask = valid_rows[:, None] & (cols[None, :] < D)
    off = rows[:, None].to(tl.int64) * D + cols[None, :]
    x = tl.load(X + off, mask, 0).to(tl.float32)
    if not RMS:
        origin = tl.load(X + rows.to(tl.int64) * D, valid_rows, 0).to(tl.float32)
        x = tl.where(mask, x - origin[:, None], 0.0)
        mean = libdevice.mul_rn(_normalization_sum(x, D, BC), 1.0 / D)
        x = tl.where(mask, x - mean[:, None], 0.0)
    max_abs = tl.max(tl.abs(x), 1)
    if FEATURE_MAP == "log_exp" or (
        RMS and B is None and X.dtype.element_ty == tl.float32 and FEATURE_MAP != "log_relu"
    ):
        # Use the unscaled FP32 formula when the sum of squares has headroom.
        scale = tl.where(max_abs > _UNSCALED_NORM_LIMIT / D, max_abs, 1.0)
    else:
        scale = tl.maximum(max_abs, 1.0)
    u = tl.div_rn(x, scale[:, None])
    # Eager scalar / Tensor multiplies by the rounded reciprocal.
    epsilon = tl.div_rn(tl.div_rn(1.0, scale) * tl.full((BT,), EPS, tl.float32), scale)
    # Keep eager's rounding boundaries even when Inductor enables FMA.
    squares = libdevice.mul_rn(u, u)
    mean_square = libdevice.mul_rn(_normalization_sum(squares, D, BC), 1.0 / D)
    reciprocal = tl.rsqrt(libdevice.add_rn(mean_square, epsilon))
    z = libdevice.mul_rn(u, reciprocal[:, None])
    weight = tl.load(W + cols, cols < D, 0).to(tl.float32) if W is not None else 1.0
    g = tl.full((BT, BC), 0.0, tl.float32)
    if DY is not None:
        g = tl.load(DY + off, mask, 0).to(tl.float32)
    if DL is not None:
        dl = tl.load(DL + off, mask, 0).to(tl.float32)
        y = libdevice.mul_rn(z, weight)
        if B is not None:
            y = libdevice.add_rn(y, tl.load(B + cols, cols < D, 0).to(tl.float32))
        if FEATURE_MAP == "log_relu":
            positive = (y > 0) & (tl.abs(y) != float("inf"))
            log_grad = tl.where(positive, tl.div_rn(dl, tl.where(positive, y, 1.0)), 0.0)
        else:
            log_grad = tl.where(y >= 0, tl.div_rn(dl, 1.0 + tl.maximum(y, 0.0)), dl)
        g = libdevice.add_rn(g, log_grad)
    if DX is not None:
        weighted = libdevice.mul_rn(g, weight)
        dr = _normalization_sum(libdevice.mul_rn(weighted, u), D, BC)
        cube = libdevice.mul_rn(libdevice.mul_rn(reciprocal, reciprocal), reciprocal)
        dsquare = tl.div_rn((-0.5 * dr) * cube, D)
        direct = libdevice.mul_rn(weighted, reciprocal[:, None])
        variance_grad = libdevice.mul_rn(dsquare[:, None], 2.0 * u)
        du = libdevice.add_rn(direct, variance_grad)
        dx = tl.div_rn(du, scale[:, None])
        if not RMS:
            correction = tl.div_rn(-_normalization_sum(dx, D, BC), D)
            dx += correction[:, None]
        tl.store(DX + off, dx, mask)
    return tl.where(mask, g, 0.0), tl.where(mask, z, 0.0)


@triton.jit(do_not_specialize=["ROWS"])
def _qk_norm_backward_kernel(X, DY, DL, W, B, DX, ROWS,
                            D: tl.constexpr, EPS: tl.constexpr, RMS: tl.constexpr,
                            FEATURE_MAP: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    _qk_norm_backward_tile(X, DY, DL, W, B, DX, rows, rows < ROWS, D, EPS, RMS, FEATURE_MAP, BT, BC)


@triton.jit
def _qk_norm_affine_accumulate(X, DY, DL, W, B, DX, DW, DB, rows, valid_rows, dw, db,
                              D: tl.constexpr, EPS: tl.constexpr, RMS: tl.constexpr,
                              FEATURE_MAP: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    g, z = _qk_norm_backward_tile(X, DY, DL, W, B, DX, rows, valid_rows, D, EPS, RMS, FEATURE_MAP, BT, BC)
    if DW is not None:
        # The staged path rounded each product before adding it to its subsequence.
        dw += libdevice.mul_rn(g, z)
    if DB is not None:
        db += g
    return dw, db


@triton.jit
def _qk_norm_affine_store(partial, OUT, part, D: tl.constexpr, LANES: tl.constexpr,
                          LANE_LOG: tl.constexpr, BC: tl.constexpr):
    lane = tl.arange(0, LANES)
    col = tl.arange(0, BC)
    indices = tl.broadcast_to(lane[:, None], (LANES, BC))
    total = tl.gather(partial, indices, 0)
    for group in tl.static_range(1, 4):
        total += tl.gather(partial, indices + group * LANES, 0)
    value = _qk_norm_affine_merge_lanes(total, lane, LANES, LANE_LOG, BC)
    tl.store(OUT + part.to(tl.int64) * D + col, value, col < D)


@triton.jit(do_not_specialize=["ROWS", "PARTS"])
def _qk_norm_affine_backward_kernel(X, DY, DL, W, B, DX, DW, DB, ROWS, PARTS,
                                   D: tl.constexpr, EPS: tl.constexpr, RMS: tl.constexpr,
                                   FEATURE_MAP: tl.constexpr, LANES: tl.constexpr,
                                   LANE_LOG: tl.constexpr, BC: tl.constexpr, VECTOR_INPUT: tl.constexpr):
    part = tl.program_id(0)
    subsequence = tl.arange(0, 4 * LANES)
    group = subsequence // LANES
    thread = subsequence % LANES + part.to(tl.int64) * LANES
    stride = LANES * PARTS
    dw = tl.full((4 * LANES, BC), 0.0, tl.float32)
    db = tl.full((4 * LANES, BC), 0.0, tl.float32)

    # Reuse the staged reducer's row assignment. Each FP32 partial sees the
    # same sequence of rounded contributions, and each dX row has one writer.
    if VECTOR_INPUT:
        end = ROWS // 4 * 4
        for start in range(0, end, 4 * stride):
            rows = start.to(tl.int64) + 4 * thread + group
            dw, db = _qk_norm_affine_accumulate(
                X, DY, DL, W, B, DX, DW, DB, rows, rows < end, dw, db,
                D, EPS, RMS, FEATURE_MAP, 4 * LANES, BC,
            )
        if part == 0 and ROWS != end:
            rows = end.to(tl.int64) + thread
            dw, db = _qk_norm_affine_accumulate(
                X, DY, DL, W, B, DX, DW, DB, rows, (rows < ROWS) & (group == 0), dw, db,
                D, EPS, RMS, FEATURE_MAP, 4 * LANES, BC,
            )
    else:
        for start in range(0, ROWS, 4 * stride):
            rows = start.to(tl.int64) + thread + group * stride
            dw, db = _qk_norm_affine_accumulate(
                X, DY, DL, W, B, DX, DW, DB, rows, rows < ROWS, dw, db,
                D, EPS, RMS, FEATURE_MAP, 4 * LANES, BC,
            )
    if DW is not None:
        _qk_norm_affine_store(dw, DW, part, D, LANES, LANE_LOG, BC)
    if DB is not None:
        _qk_norm_affine_store(db, DB, part, D, LANES, LANE_LOG, BC)


@triton.jit
def _qk_norm_affine_merge_lanes(value, lane, LANES: tl.constexpr, LANE_LOG: tl.constexpr, BC: tl.constexpr):
    for stage in tl.static_range(LANE_LOG):
        partner = lane ^ (LANES >> (stage + 1))
        indices = tl.broadcast_to(partner[:, None], (LANES, BC))
        value += tl.gather(value, indices, 0)
    return tl.sum(tl.where(lane[:, None] == 0, value, 0.0), 0)


@triton.jit(do_not_specialize=["PARTS"])
def _qk_norm_affine_finalize(P, OUT, PARTS, D: tl.constexpr, LANES: tl.constexpr,
                             LANE_LOG: tl.constexpr, BC: tl.constexpr):
    lane = tl.arange(0, LANES)
    col = tl.program_id(0) * BC + tl.arange(0, BC)
    value = tl.full((LANES, BC), 0.0, tl.float32)
    for start in range(0, PARTS, LANES):
        row = start.to(tl.int64) + lane[:, None]
        value += tl.load(P + row * D + col[None, :], (row < PARTS) & (col[None, :] < D), 0.0)
    value = _qk_norm_affine_merge_lanes(value, lane, LANES, LANE_LOG, BC)
    tl.store(OUT + col, value, col < D)


@torch.compiler.assume_constant_result
@lru_cache(maxsize=None)
def _affine_cuda_capacity(device_index):
    properties = torch.cuda.get_device_properties(device_index)
    return properties.multi_processor_count, properties.max_threads_per_multi_processor


def _affine_reduction_geometry(rows, width, device_index):
    vector_input = width == 1 and rows >= 128
    if width == 1:
        lanes = min(512, 1 << ((rows // (4 if vector_input else 1)).bit_length() - 1))
        block_size = lanes
        grid = 1
        split = host_cdiv(rows, lanes) >= 16
    else:
        out_vec = 4 if width % 4 == 0 else 2 if width % 2 == 0 else 1
        col_groups = 1 << ((width // out_vec).bit_length() - 1)
        x = min(32, col_groups)
        y = min(512 // (out_vec * x), 1 << (rows.bit_length() - 1))
        x = min(col_groups, 512 // (out_vec * y))
        split = rows >= min(y * 16, 256)
        lanes = y if split else 1
        block_size = x * y
        grid = host_cdiv(width // out_vec, x)
    parts = 1
    rows_per_lane = host_cdiv(rows, lanes)
    if split and rows_per_lane >= 256:
        sms, threads_per_sm = _affine_cuda_capacity(device_index)
        target = sms * (threads_per_sm // block_size)
        if grid <= target:
            parts = max(min(host_cdiv(target, grid), host_cdiv(rows_per_lane, 16)),
                        host_cdiv(rows_per_lane, 256))
    return lanes, vector_input, parts


class _QKNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, eps, rms, tile, warps, feature_map, *args):
        xs, ws, bs, ys, ls, ms, rs = _qk_norm_forward(
            eps, rms, tile, warps, feature_map, args[:-2],
            need_stats=True, return_linear=True, log_dtype=args[-2], is_decode=args[-1],
        )
        # Nonlinear log features need normalized values for their VJP.
        feature_inputs = ys[:2] if feature_map in ("log_1plus_elu", "log_relu") else (None, None)
        ctx.save_for_backward(*xs, *ws, *bs, *ms, *rs, *feature_inputs)
        ctx.rms = rms
        ctx.eps = eps
        ctx.feature_map = feature_map
        ctx.set_materialize_grads(False)
        return (*ys, *ls) if feature_map else ys

    @staticmethod
    def backward(ctx, *grads):
        args = ctx.saved_tensors
        n = len(ctx.eps)
        xs, ws, bs, ms, rs = (args[i:i + n] for i in range(0, 5 * n, n))
        ys = args[5 * n:]
        dxs = []
        dws = []
        dbs = []
        for i, x in enumerate(xs):
            need_x = ctx.needs_input_grad[5 + i]
            need_w = ctx.needs_input_grad[5 + n + i]
            need_b = ctx.needs_input_grad[5 + 2 * n + i]
            has_log_grad = ctx.feature_map and i < 2 and grads[n + i] is not None
            if (grads[i] is None and not has_log_grad) or not (need_x or need_w or need_b):
                dxs.append(None)
                dws.append(None)
                dbs.append(None)
                continue
            dy = None if grads[i] is None else grads[i].contiguous()
            log_dy = None
            if ctx.feature_map and i < 2 and grads[n + i] is not None:
                if ctx.feature_map == "log_exp":
                    # Internal cotangents remain FP32 until normalization's VJP.
                    dl = grads[n + i].float().contiguous()
                    dy = dl if dy is None else dy.float() + dl
                else:
                    log_dy = grads[n + i].contiguous()
            d = x.shape[-1]
            if x.dtype == torch.float32 or d == 1 or (ctx.feature_map and i < 2):
                x = x.contiguous()
                rows = x.numel() // d
                dx = torch.empty_like(x) if need_x else None
                dw = torch.empty_like(ws[i]) if need_w else None
                db = torch.empty_like(bs[i]) if need_b else None
                if rows:
                    width = host_next_power_of_2(d)
                    if need_w or need_b:
                        lanes, vector_input, parts = _affine_reduction_geometry(rows, d, x.device.index)
                        lane_log = lanes.bit_length() - 1
                        if parts > 1:
                            pw = torch.empty((parts, d), device=x.device, dtype=torch.float32) if need_w else None
                            pb = torch.empty((parts, d), device=x.device, dtype=torch.float32) if need_b else None
                        else:
                            pw, pb = dw, db
                        _qk_norm_affine_backward_kernel[(parts,)](
                            x, dy, log_dy, ws[i], bs[i], dx, pw, pb, rows, parts,
                            d, ctx.eps[i], ctx.rms[i], ctx.feature_map, lanes, lane_log,
                            width, vector_input, num_warps=4, enable_fp_fusion=False,
                        )
                        if parts > 1:
                            bc = min(16, width)
                            for partial, output in ((pw, dw), (pb, db)):
                                if partial is not None:
                                    _qk_norm_affine_finalize[(host_cdiv(d, bc),)](
                                        partial, output, parts, d, lanes, lane_log, bc,
                                        num_warps=4, enable_fp_fusion=False,
                                    )
                    else:
                        tile = 4 if d > 128 else 32
                        if (d == 1 and rows >= 4096) or (
                            x.dtype != torch.float32 and d <= 128 and rows >= 65536
                        ):
                            tile = 128
                        _qk_norm_backward_kernel[(host_cdiv(rows, tile),)](
                            x, dy, log_dy, ws[i], bs[i], dx, rows, d, ctx.eps[i], ctx.rms[i],
                            ctx.feature_map, tile, width, num_warps=8 if tile == 128 else 4,
                            enable_fp_fusion=False,
                        )
                else:
                    if dw is not None:
                        dw.zero_()
                    if db is not None:
                        db.zero_()
            else:
                # Fuse feature-map differentiation and branch addition without
                # rounding either intermediate to the activation storage dtype.
                if log_dy is not None:
                    dl = torch.empty_like(ys[i], dtype=torch.float32)
                    n = dl.numel()
                    if n:
                        _log_norm_grad_kernel[(host_cdiv(n, 1024),)](
                            ys[i], log_dy, dy, dl, n, "1+elu", 1024
                        )
                    dy = dl
                if dy is None:
                    dy = torch.zeros_like(x)
                dx, dw, db, _ = layer_norm_bwd(
                    dy.view(-1, d), x, ws[i], bs[i],
                    None if ctx.rms[i] else ms[i], rs[i],
                    is_rms_norm=ctx.rms[i], x_dtype=x.dtype, eps=ctx.eps[i],
                    compute_input_grad=need_x, compute_weight_grad=need_w, compute_bias_grad=need_b,
                    input_heads=x.shape[-2] if x.ndim == 4 else 1,
                    input_token_stride=_token_stride(x) if x.ndim == 4 else d,
                )
            dxs.append(dx.view_as(x) if dx is not None else None)
            dws.append(dw)
            dbs.append(db)
        return None, None, None, None, None, *dxs, *dws, *dbs, None, None


def qk_norm(inputs, modules, *, feature_map=None, return_linear=True, log_dtype=torch.float32, is_decode=False):
    """Normalize four independent streams in one launch.

    feature_map=None returns four normalized tensors. ``log_1plus_elu``, ``log_relu``, or
    ``log_exp`` keeps the first two normalized streams in FP32 and additionally
    returns their FP32 log-features. Backward owns its statistics.
    When no gradients are required, ``return_linear=False`` omits the first two
    normalized tensors (returns None in their slots), retaining their log-features.
    The omitted tensors are normalized linear Q and K, not the final linear
    attention output. Their normalization still runs inside
    the kernel to produce the log-features; only allocation and global-memory
    writes of the normalized tensors are skipped. Attention Q/K and linear
    log-features are still returned. Omission requires a feature map and no
    required gradients; otherwise this function raises ValueError.
    """
    if feature_map not in (None, "log_1plus_elu", "log_exp", "log_relu"):
        raise ValueError(f"Unsupported Q/K feature map: {feature_map!r}")
    assert len(inputs) == len(modules) == 4
    return _normalize_streams(inputs, modules, feature_map, return_linear, log_dtype, is_decode)


def _normalize_streams(inputs, modules, feature_map, return_linear, log_dtype, is_decode):
    q = inputs[2] if len(inputs) == 4 else inputs[0]
    small_wide = q.shape[-1] == 128 and q.numel() // 128 <= 1280
    tile = 4 if small_wide else 32
    warps = 2 if small_wide else 4
    if q.dtype == torch.bfloat16:
        if q.shape[-1] == 128 and not small_wide:
            tile, warps = 8, 2
        elif q.shape[-1] == 64 and q.numel() // 64 <= 4096:
            tile, warps = 16, 4
    eps = tuple(m.eps for m in modules)
    rms = tuple(isinstance(m, RMSNorm) for m in modules)
    # Keep branch identities distinct when linear and attention streams share
    # a tensor; AOTAutograd must retain both input cotangents.
    if torch.compiler.is_compiling():
        inputs = tuple(x.view_as(x) for x in inputs)
    args = (*inputs, *(m.weight for m in modules), *(m.bias for m in modules))
    needs_grad = torch.is_grad_enabled() and any(
        x is not None and x.requires_grad for x in args
    )
    if not return_linear and (feature_map is None or needs_grad):
        raise ValueError("Omitting linear normalized outputs requires log-features and no gradients")
    if needs_grad:
        return _QKNorm.apply(eps, rms, tile, warps, feature_map, *args, log_dtype, is_decode)
    _, _, _, ys, ls, _, _ = _qk_norm_forward(
        eps, rms, tile, warps, feature_map, args,
        need_stats=False, return_linear=return_linear, log_dtype=log_dtype, is_decode=is_decode,
    )
    return (*ys, *ls) if feature_map is not None else ys
