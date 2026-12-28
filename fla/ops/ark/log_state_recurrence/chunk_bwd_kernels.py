"""FP32 VJP for the original, frozen 64-token matrix prefill.

All derivative-only statistics are reconstructed here, never in forward.
Tensor-core contractions use FP32 accumulation. Forward states are never changed.

The complete 64-token causal matrix is reconstructed with the same scales
as forward. The VJP contracts the scaled score gradients against the same
query and key factors as forward, and differentiates diagonal pairs directly.
"""

import math
from typing import NamedTuple
import torch
import triton
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from .chunk_o import (
    _MASS_SCALE, _causal_keys, _causal_queries, _center_queries,
    _exp_terms, readout_weights_tile,
)
from fla.ops.utils.dot import dot_with_precision
from fla.ops.utils.op import compensated_add
from fla.utils import host_cdiv, host_next_power_of_2
from fla.ops.ark.packed_forgetting_attention.packed_causal import (
    PackedBackwardPreparation, _prepare_backward_rows_tile,
)


_STATE_SCAN_WARPS = 2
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
    defer = need_linear and grad.dtype == torch.bfloat16
    return MatrixBlendVJP(
        attention_log, grad,
        torch.empty_like(grad, dtype=dtype) if need_linear and not defer else None,
        torch.empty_like(grad, dtype=dtype) if need_attention and packed_rows is None else None,
        torch.empty(attention_log.shape, device=grad.device, dtype=torch.float32) if need_log else None,
        math.log(scale), value_exponent, packed_rows,
        torch.empty_like(attention_log,dtype=torch.float32) if defer else None,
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


@triton.jit(do_not_specialize=["T"])
def _matrix_readout_statistics(Q, Gate, Scores, P, E, L, A, BW, Shift, Den, Offset,
                               T, HQ: tl.constexpr, HS: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    chunk, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // HQ, bh % HQ
    sh = h // (HQ // HS)
    frame = b.to(tl.int64) * (T // 64) + chunk
    half = tl.program_id(2)
    t, d = half * 32 + tl.arange(0, 32), tl.arange(0, BD)
    row = (frame * 64 + t) * HQ + h
    addr = row[:, None] * D + d[None, :]
    q = tl.load(Q + addr, d[None, :] < D, -float("inf"))
    a, bw, shift, offset = readout_weights_tile(
        q, Scores, Gate, E, P, L, frame * HS + sh,
        frame * 64, sh, HS, D, BD, 64, 32, half, h, HQ // HS,
    )
    pair = (frame * HQ + h) * 4096 + t[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(A + pair, a)
    tl.store(BW + addr, bw, d[None, :] < D)
    tl.store(Shift + row, shift)
    # Both triangular gradient kernels reuse this per-query reduction.
    tl.store(Offset + row, offset)
    tl.store(Den + row, tl.sum(a, 1) + tl.sum(bw, 1))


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
def _backward_blend(
    Shift, Den, T, HQ: tl.constexpr, HS: tl.constexpr, BQ: tl.constexpr,
    TL=None,GO=None,LU=None,TU=None,TR=None,Exponent=None,V:tl.constexpr=1,BV:tl.constexpr=1,LS:tl.constexpr=0.,N=1,
    PO=None, PM=None, PG=None, PD=None, PQ=None, PT=0, QD:tl.constexpr=1,
    LW=None):
    qi, chunk, bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = bh // HQ, bh % HQ
    t = qi * BQ + tl.arange(0, BQ)
    qr = (b.to(tl.int64) * T + chunk * 64 + t) * HQ + h
    den = tl.load(Den + qr)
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


def _supports_tma(tensor: torch.Tensor) -> bool:
    strides = tensor.stride()
    if strides[-1] != 1 or any(size <= 0 for size in tensor.shape):
        return False
    element_size = tensor.element_size()
    if any(stride * element_size % 16 != 0 for stride in strides[:-1]):
        return False
    return torch.compiler.is_compiling() or type(tensor).__name__ in ("FakeTensor", "FunctionalTensor") or tensor.data_ptr() % 16 == 0


def _recompute_readout_statistics(q, gate, scores, prefix, epoch, ell, blend=None):
    B, T, HQ, D = q.shape
    HS = gate.shape[2]
    n = T // 64
    la = q.new_empty((B, n, HQ, 64, 64), dtype=torch.float32)
    bw = torch.empty_like(q, dtype=torch.float32)
    shift = q.new_empty((B, T, HQ), dtype=torch.float32)
    den = torch.empty_like(shift)
    offset = torch.empty_like(shift)
    _matrix_readout_statistics[(n, B * HQ, 2)](
        q, gate, scores, prefix, epoch, ell, la, bw, shift, den, offset,
        T, HQ, HS, D, max(16, tr.next_power_of_2(D)),
        num_warps=8 if D >= 128 else 4, num_stages=1,
    )
    if blend is None:
        return la, bw, shift, den, offset
    packed = blend.packed_rows
    _backward_blend[(4, n, B * HQ)](
        shift, den, T, HQ, HS, 16, num_warps=_DEN_GRAD_WARPS,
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
    return la, bw, shift, den, offset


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
        num_warps=_STATE_SCAN_WARPS,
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
    BW = WORK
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
    weights = tl.load(LA + ix, j[None, :] <= t[:, None], 0.0)
    pw = weights * inv[:, None]
    out = tl.load(S + ix)
    dot = tl.load(DQ + qr[:,None]*D+d[None,:], d[None,:]<D, 0.0)
    pr = (b.to(tl.int64) * T + chunk * 64 + t) * HS + sh
    epoch = tl.load(E + pr)
    history = tl.load(BW + qr[:, None] * D + d[None, :], d[None, :] < D, 0.0)
    bw = history * inv[:, None]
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
    # Apply the normalization Jacobian before the exponential Jacobian.
    # This avoids rounding a small probability before multiplying by its VJP.
    divisor = tl.where(den > 0., den, 1.)[:, None]
    pair = weights * tl.div_rn(out, divisor)
    boundary = history * tl.div_rn(dot, divisor)
    tl.store(S + ix, pair)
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
    PIPE: tl.constexpr = 0, LW=None, Exp=None, RAW_U: tl.constexpr = False,
):
    # Raw BF16 cotangents are scaled after both contractions. Other
    # cotangents include normalization before the products.
    precision: tl.constexpr = "tf32x3"
    if RAW_U:
        tile,c,bh=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    else:
        c,bh,tile=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    G: tl.constexpr = HQ // HS
    b, sh = bh // HS, bh % HS
    first = sh * G
    BW = WORK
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
        if not RAW_U and not FP32_VALUES:
            u = u * inv[:, None]
        if DKV is not None:
            a = tl.load(LA + ai, t[None, :] <= t[:, None], 0.0)
            if FP32_VALUES:
                a = tl.where(den[:, None] > 0, tl.div_rn(a, safe_den[:, None]), 0.0)
                dv_total += dot_with_precision(tl.trans(a), u, "tf32")
            else:
                if RAW_U:
                    a = a * inv[:, None]
                dv_total += dot_with_precision(tl.trans(a), u, precision)
        if DU is not None:
            w = tl.load(BW + qr[:, None] * D + d[None, :], d[None, :] < D, 0.0)
            if RAW_U or FP32_VALUES:
                w *= inv[:, None]
            du_total += (tl.dot(tl.trans(w), u, input_precision="ieee")
                         if FP32_VALUES else dot_with_precision(tl.trans(w), u, precision))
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


@triton.jit
def _feature_sum(x, D: tl.constexpr):
    # Use the same reduction tree for the query basis and factored keys,
    # independent of the number of warps assigned to each tile.
    if D == 1:
        return tl.sum(x, 0)
    else:
        pairs = tl.reshape(x, (D // 2, 2, x.shape[1], x.shape[2]))
        a, b = tl.split(tl.permute(pairs, (0, 2, 3, 1)))
        return _feature_sum(a + b, D // 2)


@triton.jit
def _query_basis(centered, K, base, h, HQ: tl.constexpr, HS: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    # Center all pair derivatives on the same causal feature distribution.
    d = tl.arange(0, BD)
    key = tl.load(K + (base * HS + h // (HQ // HS)) * D + d, d < D, -float("inf"))
    log = centered + key[None, :].to(tl.float32)
    peak = tl.max(log, 1)
    # Match the forward exponential. Round both basis and anchor before
    # subtraction so identical keys give exactly zero query gradient.
    weight = libdevice.exp(log - tl.where(peak == -float("inf"), 0., peak)[:, None])
    total = tl.reshape(_feature_sum(tl.trans(weight)[:, :, None], BD), (centered.shape[0],))
    inv_total = tl.div_rn(tl.full(total.shape, 1., tl.float32), tl.where(total > 0., total, 1.))
    return _mul_rn(weight, inv_total[:, None])


@gluon.jit(do_not_specialize=["T"])
def _diagonal_dqk(Q, K, Offset, Scores, S, DQ, DK, T, HQ: gl.constexpr, HS: gl.constexpr,
                  D: gl.constexpr, BD: gl.constexpr, Target, Negate: gl.constexpr):
    # Distribute query rows across warps. Keep each feature reduction
    # within a warp, including the basis used to center query gradients.
    layout: gl.constexpr = gl.BlockedLayout([1, 1, 4 if D % 4 == 0 else 1], [1, 4, 8] if gl.num_warps() == 8 else [2, 2, 8], [gl.num_warps(), 1, 1], [2, 1, 0])
    query_layout: gl.constexpr = gl.SliceLayout(1, layout)
    key_layout: gl.constexpr = gl.SliceLayout(0, layout)
    pair_layout: gl.constexpr = gl.SliceLayout(2, layout)
    tile, chunk, bh = gl.program_id(0), gl.program_id(1), gl.program_id(2)
    base = (bh // HQ).to(gl.int64) * T + chunk * 64
    h = bh % HQ
    sh = h // (HQ // HS)
    d = gl.arange(0, BD, layout=gl.SliceLayout(0, query_layout))
    kd = gl.arange(0, BD, layout=gl.SliceLayout(0, key_layout))
    first_key = gl.load(K + (base * HS + sh) * D + d, d < D, -float("inf")).to(gl.float32)

    # Match the forward's three causal 8x8 subtiles. Accumulate each
    # shared row or column before its single store.
    for idx in gl.static_range(3):
        qt = tile * 16 + ((idx + 1) // 2) * 8
        kt = tile * 16 + (idx // 2) * 8
        t = qt + gl.arange(0, 8, layout=gl.SliceLayout(1, query_layout))
        j = kt + gl.arange(0, 8, layout=gl.SliceLayout(1, key_layout))
        row = (base + t) * HQ + h
        out = row[:, None] * D + d[None, :]
        key = ((base + j[:, None]) * HS + sh) * D + kd[None, :]
        q = gl.load(Q + out, d[None, :] < D, -float("inf")).to(gl.float32)
        k = gl.load(K + key, kd[None, :] < D, -float("inf")).to(gl.float32)
        tq = qt + gl.arange(0, 8, layout=gl.SliceLayout(1, pair_layout))
        jk = kt + gl.arange(0, 8, layout=gl.SliceLayout(0, pair_layout))
        score = gl.load(Scores + ((base + tq[:, None]) * HQ + h) * 64 + jk[None, :])
        grad = gl.load(S + ((base // 64 * HQ + h) * 64 + tq[:, None]) * 64 + jk[None, :])

        q -= gl.load(Offset + row)[:, None]
        terms = q[:, None, :] + k[None, :, :]
        shift = gl.where(score == -float("inf"), float("inf"), gl.max(terms, 2))
        mass = gl.exp(terms - shift[:, :, None])
        den = gl.sum(mass, 2)
        prob = mass * gl.div_rn(gl.full_like(den, 1.), gl.where(den > 0., den, 1.))[:, :, None]
        if DQ is not None:
            log = q + first_key[None, :]
            peak = gl.max(log, 1)
            weight = gl.exp(log - gl.where(peak == -float("inf"), 0., peak)[:, None])
            total = gl.sum(weight, 1)
            basis = weight * gl.div_rn(gl.full_like(total, 1.), gl.where(total > 0., total, 1.))[:, None]
            dq = gl.sum(grad[:, :, None] * (prob - basis[:, None, :]), 1)
            if idx == 1:
                dq_first = dq
            else:
                if idx == 2:
                    dq = dq_first + dq
                boundary = gl.load(DQ + out, d[None, :] < D, 0.)
                target = gl.full_like(total, 0.)
                if Target is not None:
                    target = gl.load(Target + row)
                    if Negate:
                        target = -target
                dq += basis * (target - gl.sum(boundary, 1))[:, None]
                gl.store(DQ + out, boundary + dq, d[None, :] < D)
        if DK is not None:
            dk = gl.sum(prob * grad[:, :, None], 0)
            if idx == 0:
                dk_first = dk
            else:
                if idx == 1:
                    dk = dk_first + dk
                key_out = ((base + j[:, None]) * HQ + h) * D + kd[None, :]
                gl.store(DK + key_out, dk, kd[None, :] < D)


@triton.jit(do_not_specialize=["T"])
def _query_key_factors_kernel(K, Route, Gate, E, Factors, T, HS: tl.constexpr, D: tl.constexpr,
                              ROWS: tl.constexpr, NEED_Q: tl.constexpr, NEED_K: tl.constexpr):
    # Only the first three key tiles participate in strictly lower products.
    # Both gradients share two feature scales. dQ uses a floor and 16
    # residual rows, while dK uses the original 16 scaled key rows.
    pid = tl.program_id(0).to(tl.int64)
    base = pid // (3 * HS) * 64
    sh = (pid // 3) % HS
    k, km, adjustment, active, _ = _causal_keys(K, Route, Gate, E, base, sh, pid % 3, HS, D)
    BD: tl.constexpr = max(16, triton.next_power_of_2(D))
    d = tl.arange(0, BD)
    ptr = Factors + pid * ROWS * D
    tl.store(ptr + d, km, d < D)
    tl.store(ptr + D + d, adjustment, d < D)
    if NEED_K:
        rows = ROWS - 16 + tl.arange(0, 16)
        tl.store(ptr + rows[:, None] * D + d[None, :], k, d[None, :] < D)
    if not NEED_Q:
        return
    # Factor the shared nonnegative part out of every active key.
    # Identical keys then cancel before the tensor-core product.
    # The per-key scalar cancels from the feature softmax.
    # Remove it before factoring so decay cannot perturb the basis.
    row_max = tl.max(k, 1)
    k = tl.div_rn(k, tl.broadcast_to(tl.where(row_max > 0., row_max, 1.)[:, None], 16, BD))
    floor = tl.min(tl.where(active[:, None], k, float("inf")), 0)
    floor = tl.where(floor == float("inf"), 0., floor)
    delta = tl.where(active[:, None], k - floor[None, :], 0.)
    tl.store(ptr + 2 * D + d, floor, d < D)
    tl.store(ptr + (3 + tl.arange(0, 16)[:, None]) * D + d[None, :], delta, d[None, :] < D)


@triton.jit(do_not_specialize=["T"])
def _lower_dqk(Q, K, Offset, Factors, S, Out, T, HQ: tl.constexpr, HS: tl.constexpr,
               D: tl.constexpr, IS_QUERY: tl.constexpr, ROWS: tl.constexpr):
    chunk, bh, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    base = (bh // HQ).to(tl.int64) * T + chunk * 64
    h = bh % HQ
    i = tl.arange(0, 16)
    BD: tl.constexpr = max(16, triton.next_power_of_2(D))
    acc = tl.full((16, BD), 0., tl.float32)
    precision: tl.constexpr = "ieee" if Q.dtype.element_ty == tl.float32 else "tf32"
    d = tl.arange(0, BD)
    factors = Factors + (base // 64 * HS + h // (HQ // HS)) * 3 * ROWS * D
    if IS_QUERY:
        centered = _center_queries(Q, base, h, tile + 1, HQ, D, Offset)
        basis = _query_basis(centered, K, base, h, HQ, HS, D, BD)
    else:
        ptr = factors + tile * ROWS * D
        km = tl.load(ptr + d, d < D, -float("inf"))
        adjustment = tl.load(ptr + D + d, d < D, 0.)
        k = tl.load(ptr + (ROWS - 16 + i[:, None]) * D + d[None, :], d[None, :] < D, 0.)
    for block in tl.range(0 if IS_QUERY else tile + 1, tile + 1 if IS_QUERY else 4, num_stages=2):
        qi = tile + 1 if IS_QUERY else block
        kj = block if IS_QUERY else tile
        if IS_QUERY:
            ptr = factors + kj * ROWS * D
            km = tl.load(ptr + d, d < D, -float("inf"))
            adjustment = tl.load(ptr + D + d, d < D, 0.)
            floor = tl.load(ptr + 2 * D + d, d < D, 0.)
            delta = tl.load(ptr + (3 + i[:, None]) * D + d[None, :], d[None, :] < D, 0.)
        else:
            centered = _center_queries(Q, base, h, qi, HQ, D, Offset)
        q, _ = _causal_queries(centered, km, adjustment)
        pair = ((base // 64 * HQ + h) * 64 + qi * 16 + i[:, None]) * 64 + kj * 16 + i[None, :]
        grad = tl.load(S + pair)
        if IS_QUERY:
            common = q * floor[None, :]
            total = tl.reshape(_feature_sum(tl.trans(common)[:, :, None], BD), (16,))
            mass = tl.dot(q, tl.trans(delta), input_precision=precision) + total[:, None]
            safe = tl.where(mass > 0, mass, 1.)
            coeff = tl.div_rn(grad, safe)
            share = tl.div_rn(tl.broadcast_to(total[:, None], 16, 16), safe)
            weight = tl.sum(grad * share, 1)
            # Both factors are bounded by one. Scale before taking the reciprocal
            # so even the smallest nonzero FP32 mass has a finite inverse.
            inv_total = tl.div_rn(tl.full((16,), 1., tl.float32), tl.where(total > 0., total * _MASS_SCALE, 1.))
            anchor = _mul_rn(common * _MASS_SCALE, inv_total[:, None])
            contribution = q * tl.dot(coeff, delta, input_precision=precision)
            acc += contribution - basis * tl.sum(grad * (1. - share), 1)[:, None] + (anchor - basis) * weight[:, None]
        else:
            mass = tl.dot(q, tl.trans(k), input_precision=precision)
            coeff = tl.div_rn(grad, tl.where(mass > 0, mass, 1.))
            acc += k * tl.dot(tl.trans(coeff), q, input_precision=precision)
    t = (tile + 1 if IS_QUERY else tile) * 16 + i
    d = tl.arange(0, BD)
    out = ((base + t[:, None]) * HQ + h) * D + d[None, :]
    tl.store(Out + out, tl.load(Out + out, d[None, :] < D, 0.) + acc, d[None, :] < D)


@tr.jit(do_not_specialize=["T"])
def chunk_log_state_bwd_kernel_reduce_dqk(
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
):
    pid = tl.program_id(0)
    qblocks = tl.cdiv(B * T * HQ, QR) if DQ is not None else 0
    if DQ is not None and pid < qblocks:
        row_id = pid.to(tl.int64) * QR + tl.arange(0, QR)
        query_d = tl.arange(0, FD)
        query_x = row_id[:, None] * D + query_d[None, :]
        query_valid = (row_id[:, None] < B*T*HQ) & (query_d[None, :] < D)
        query_total = tl.load(QBOUND + query_x, query_valid, 0.0).to(tl.float32)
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
        live = key_time < tl.cast(T, tl.int64) * B
        total = tl.zeros((X,), tl.float32)
        for group in tl.static_range(HQ // HS):
            h = sh * (HQ // HS) + group
            total += tl.load(KP + (key_time * HQ + h) * D + d, live, 0.)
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
        if PREC == "bf16":
            dot = tl.dot(ub.to(tl.bfloat16), (h_tile - av[:, None]).to(tl.bfloat16), acc=dot)
        elif DIRECT_ACC:
            dot=tl.dot(ub.to(tl.float32),h_tile-av[:,None],acc=dot,input_precision=PREC)
        else:
            d_piece=dot_with_precision(ub,h_tile-av[:,None],PREC)
            dot += d_piece
    if LW is not None:
        dot=_mul_rn(dot,tl.load(LW+qr)[:,None])
    tl.store(DQ+qr[:,None]*D+d[None,:],dot,d[None,:]<D)


@triton.jit(do_not_specialize=["T"])
def _prefix_residual(P, PL, G, T, HS: tl.constexpr):
    c, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // HS, bh % HS
    row = (b.to(tl.int64) * T + c * 64 + tl.arange(0, 64)) * HS + h
    p = tl.load(P + row).to(tl.float32)
    raw = tl.load(G + row)
    values = tl.where(raw == -float("inf"), 0., raw)
    high, low = tl.associative_scan((values, tl.full((64,), 0., tl.float32)), 0, compensated_add)
    tl.store(PL + row, (high - p) + low)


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


@triton.jit(do_not_specialize=["T"])
def chunk_log_state_bwd_kernel_dv(
    summary_probability,
    local_bar_mean,
    grad_value,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BQ: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr, PREC:tl.constexpr="ieee",
):
    """Contract a chunk of summary value cotangents in IEEE FP32."""

    i_program = tl.program_id(0)
    value_tiles: tl.constexpr = tl.cdiv(V, BV)
    query_tiles: tl.constexpr = tl.cdiv(BT, BQ)
    i_v = i_program % value_tiles
    i_q = (i_program // value_tiles) % query_tiles
    i_bch = i_program // (value_tiles * query_tiles)
    chunks = tl.cdiv(T, BT)
    i_b = i_bch // (chunks * H)
    i_chunk = (i_bch // H) % chunks
    i_h = i_bch % H
    token_offset = i_q * BQ + tl.arange(0, BQ)
    token = i_chunk * BT + token_offset
    token_present = token < T
    feature = tl.arange(0, BD)
    feature_present = feature < D
    lane = i_v * BV + tl.arange(0, BV)
    lane_present = lane < V
    probability_offset = (
        (((i_b * chunks + i_chunk) * H + i_h) * BT + token_offset[:, None]) * D
        + feature[None, :]
    ).to(tl.int64)
    probability = tl.load(
        summary_probability + probability_offset,
        mask=token_present[:, None] & feature_present[None, :],
        other=0.0,
    ).to(tl.float32)
    state_offset = (((i_b * chunks + i_chunk) * H + i_h) * D + feature).to(tl.int64)
    state_mean_cotangent = tl.load(
        local_bar_mean + state_offset[:, None] * V + lane[None, :],
        mask=feature_present[:, None] & lane_present[None, :],
        other=0.0,
    ).to(tl.float32)
    if PREC == "bf16":
        value_cotangent = tl.dot(probability.to(tl.bfloat16), state_mean_cotangent.to(tl.bfloat16))
    else:
        value_cotangent = tl.dot(probability, state_mean_cotangent, input_precision=PREC)
    output_index = ((i_b.to(tl.int64) * T + token[:,None]) * H + i_h) * V + lane[None,:]
    tl.store(
        grad_value + output_index,
        value_cotangent,
        mask=token_present[:, None] & lane_present[None, :],
    )
