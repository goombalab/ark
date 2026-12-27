# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

# Copyright (c) 2023, Tri Dao
# https://github.com/state-spaces/mamba/blob/fb7b5310fa865dbd62aa059b1e26f2b431363e2a/mamba_ssm/ops/triton/layernorm.py
# Implement residual + layer_norm / rms_norm.

# Based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
# For the backward pass, we keep weight_grad and bias_grad in registers and accumulate.
# This is faster for dimensions up to 8k, but after that it's much slower due to register spilling.
# The models we train have hidden dim up to 8k anyway (e.g. Llama 70B), so this is fine.

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice
from einops import rearrange
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Replicate, Shard, distribute_module
from torch.distributed.tensor.parallel import ParallelStyle

from fla.ops.utils import eager_cuda_launchers
from fla.modules.norm_grad import finalize_norm_grads
from fla.utils import get_multiprocessor_count, input_guard, is_hopper_device, is_nvidia

# Hoist device property query out of torch.compile/fullgraph path.
# Assumes one visible GPU class (true for your current setup).
try:
    _CONV_MP_COUNT = max(1, int(get_multiprocessor_count(0)))
except Exception:
    _CONV_MP_COUNT = 1

try:
    from torch.distributed.tensor import DTensor
except (ImportError, AttributeError):
    DTensor = None


def layer_norm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor = None,
    eps: float = 1e-5,
    prenorm: bool = False,
    upcast: bool = False
):
    dtype = x.dtype
    if upcast:
        weight = weight.float()
        bias = bias.float() if bias is not None else None
    if upcast:
        x = x.float()
        residual = residual.float() if residual is not None else residual
    if residual is not None:
        x = (x + residual).to(x.dtype)
    out = F.layer_norm(x.to(weight.dtype), x.shape[-1:], weight=weight, bias=bias, eps=eps).to(
        dtype
    )
    return out if not prenorm else (out, x)


def rms_norm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor = None,
    eps: float = 1e-5,
    prenorm: bool = False,
    upcast: bool = False
):
    dtype = x.dtype
    if upcast:
        weight = weight.float()
        bias = bias.float() if bias is not None else None
    if upcast:
        x = x.float()
        residual = residual.float() if residual is not None else residual
    if residual is not None:
        x = (x + residual).to(x.dtype)
    rstd = 1 / torch.sqrt((x.square()).mean(dim=-1, keepdim=True) + eps)
    out = (x * rstd * weight) + bias if bias is not None else (x * rstd * weight)
    out = out.to(dtype)
    return out if not prenorm else (out, x)


def group_norm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    residual: torch.Tensor = None,
    eps: float = 1e-5,
    is_rms_norm: bool = False,
    prenorm: bool = False,
    upcast: bool = False
):
    dtype = x.dtype
    if upcast:
        weight = weight.float()
        bias = bias.float() if bias is not None else None
    if upcast:
        x = x.float()
        residual = residual.float() if residual is not None else residual
    if residual is not None:
        x = (x + residual).to(x.dtype)
    residual = x
    x, weight = [
        rearrange(data, "... (g d) -> ... g d", g=num_groups) for data in (x, weight)
    ]
    if bias is not None:
        bias = rearrange(bias, '... (g d) -> ... g d', g=num_groups)
    if not is_rms_norm:
        mean = x.mean(dim=-1, keepdim=True)
        x = x - mean
    rstd = 1 / torch.sqrt((x.square()).mean(dim=-1, keepdim=True) + eps)
    out = (x * rstd * weight) + bias if bias is not None else (x * rstd * weight)
    out = rearrange(out, "... g d -> ... (g d)")
    out = out.to(dtype)
    return out if not prenorm else (out, residual)


class GroupNormRef(nn.Module):

    def __init__(
        self,
        num_groups: int,
        hidden_size: int,
        elementwise_affine: bool = True,
        bias: bool = False,
        eps: float = 1e-5,
        is_rms_norm: bool = False
    ) -> GroupNormRef:
        super().__init__()

        if hidden_size % num_groups != 0:
            raise ValueError('num_channels must be divisible by num_groups')

        self.num_groups = num_groups
        self.hidden_size = hidden_size
        self.elementwise_affine = elementwise_affine
        self.eps = eps
        self.is_rms_norm = is_rms_norm

        self.register_parameter("weight", None)
        self.register_parameter("bias", None)
        if elementwise_affine:
            self.weight = nn.Parameter(torch.empty(hidden_size))
            if bias:
                self.bias = nn.Parameter(torch.empty(hidden_size))

        self.reset_parameters()

    def reset_parameters(self):
        if self.elementwise_affine:
            nn.init.ones_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    def __repr__(self) -> str:
        s = f"{self.__class__.__name__}({self.num_groups}, {self.hidden_size}"
        if not self.elementwise_affine:
            s += f", elementwise_affine={self.elementwise_affine}"
        if self.is_rms_norm:
            s += f", is_rms_norm={self.is_rms_norm}"
        s += f", eps={self.eps}"
        s += ")"
        return s

    def forward(self, x, residual=None, prenorm=False):
        return group_norm_ref(
            x,
            self.weight,
            self.bias,
            num_groups=self.num_groups,
            residual=residual,
            eps=self.eps,
            is_rms_norm=self.is_rms_norm,
            prenorm=prenorm,
            upcast=True
        )


@triton.autotune(
    configs=[
        triton.Config({'BT': BT}, num_warps=num_warps)
        for BT in [32, 64, 128]
        for num_warps in [2, 4, 8]
    ],
    key=['D', 'NB', 'HAS_RESIDUAL', 'STORE_RESIDUAL_OUT', 'IS_RMS_NORM'],
)
@triton.jit(do_not_specialize=["T", "NB"])
def layer_norm_fwd_kernel(
    x,  # pointer to the input
    y,  # pointer to the output
    w,  # pointer to the weights
    b,  # pointer to the biases
    res,  # pointer to the res
    res_out,  # pointer to the res
    mean,  # pointer to the mean
    rstd,  # pointer to the 1/std
    eps: tl.constexpr,  # identical precision in eager and compiled launches
    T,
    G: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    NB,
    IS_RMS_NORM: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    STORE_RESIDUAL_OUT: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr
):
    i_t = tl.program_id(0)

    o_t = i_t * BT + tl.arange(0, BT)
    o_g = o_t % G
    o_d = tl.arange(0, BD)
    m_d = o_d < D

    p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
    if HAS_RESIDUAL:
        p_res = tl.make_block_ptr(res, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
        b_x += tl.load(p_res, boundary_check=(0, 1)).to(tl.float32)
    if STORE_RESIDUAL_OUT:
        p_res_out = tl.make_block_ptr(res_out, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
        tl.store(p_res_out, b_x.to(p_res_out.dtype.element_ty), boundary_check=(0, 1))
    if not IS_RMS_NORM:
        b_mean = tl.sum(b_x, axis=1) / D
        p_mean = tl.make_block_ptr(mean, (T,), (1,), (i_t * BT,), (BT,), (0,))
        tl.store(p_mean, b_mean.to(p_mean.dtype.element_ty), boundary_check=(0,))
        b_xbar = tl.where(m_d[None, :], b_x - b_mean[:, None], 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
    else:
        b_xbar = tl.where(m_d[None, :], b_x, 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
    # Match eager FP32 variance arithmetic when compiled scalars arrive as FP64.
    b_rstd = 1 / tl.sqrt(b_var + tl.full((), eps, tl.float32))

    p_rstd = tl.make_block_ptr(rstd, (T,), (1,), (i_t * BT,), (BT,), (0,))
    tl.store(p_rstd, b_rstd.to(p_rstd.dtype.element_ty), boundary_check=(0,))

    if HAS_WEIGHT:
        b_w = tl.load(w + o_g[:, None] * D + o_d[None, :], mask=m_d[None, :]).to(tl.float32)
    if HAS_BIAS:
        b_b = tl.load(b + o_g[:, None] * D + o_d[None, :], mask=m_d[None, :]).to(tl.float32)
    b_x_hat = (b_x - b_mean[:, None]) * b_rstd[:, None] if not IS_RMS_NORM else b_x * b_rstd[:, None]
    b_y = b_x_hat * b_w if HAS_WEIGHT else b_x_hat
    if HAS_BIAS:
        b_y = b_y + b_b

    # Write output
    p_y = tl.make_block_ptr(y, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))


# Warp count changes the reduction tree. Select it deterministically from
# padded width in layer_norm_fwd, rather than from noisy autotune timings.
@triton.jit(do_not_specialize_on_alignment=["res", "y"])
def layer_norm_fwd_kernel1(
    x,  # pointer to the input
    y,  # pointer to the output
    w,  # pointer to the weights
    b,  # pointer to the biases
    res,  # pointer to the res
    res_out,  # pointer to the res
    mean,  # pointer to the mean
    rstd,  # pointer to the 1/std
    eps: tl.constexpr,  # specialize identically in eager and compiled launches
    G: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    STORE_RESIDUAL_OUT: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr
):
    i_t = tl.program_id(0).to(tl.int64)
    i_g = i_t % G

    x += i_t * D
    y += i_t * D
    if HAS_RESIDUAL:
        res += i_t * D
    if STORE_RESIDUAL_OUT:
        res_out += i_t * D

    o_d = tl.arange(0, BD)
    m_d = o_d < D
    b_x = tl.load(x + o_d, mask=m_d, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        b_x += tl.load(res + o_d, mask=m_d, other=0.0).to(tl.float32)
    if STORE_RESIDUAL_OUT:
        tl.store(res_out + o_d, b_x, mask=m_d)
    if not IS_RMS_NORM:
        b_mean = tl.sum(b_x, axis=0) / D
        tl.store(mean + i_t, b_mean)
        b_xbar = tl.where(m_d, b_x - b_mean, 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=0) / D
    else:
        b_xbar = tl.where(m_d, b_x, 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=0) / D
    # Match eager FP32 variance arithmetic when compiled scalars arrive as FP64.
    b_rstd = 1 / tl.sqrt(b_var + tl.full((), eps, tl.float32))
    tl.store(rstd + i_t, b_rstd)

    if HAS_WEIGHT:
        b_w = tl.load(w + i_g * D + o_d, mask=m_d).to(tl.float32)
    if HAS_BIAS:
        b_b = tl.load(b + i_g * D + o_d, mask=m_d).to(tl.float32)
    b_x_hat = (b_x - b_mean) * b_rstd if not IS_RMS_NORM else b_x * b_rstd
    b_y = b_x_hat * b_w if HAS_WEIGHT else b_x_hat
    if HAS_BIAS:
        b_y = b_y + b_b

    # Write output
    tl.store(y + o_d, b_y, mask=m_d)


# Timing-selected warps/row tiles change the FP32 reduction order, and can
# change model parameter gradients across fresh processes. Keep this schedule
# deterministic, as in the forward normalization dispatch.
@triton.heuristics({
    'RECOMPUTE_OUTPUT': lambda args: args['y'] is not None,
    'BT': lambda args: 32,
    'num_warps': lambda args: 4,
    'num_stages': lambda args: 3,
})
@triton.jit(do_not_specialize=["T", "BS"])
def layer_norm_bwd_kernel(
    x,  # pointer to the input
    w,  # pointer to the weights
    b,  # pointer to the biases
    y,  # pointer to the output to be recomputed
    dy,  # pointer to the output gradient
    dx,  # pointer to the input gradient
    dw,  # pointer to the partial sum of weights gradient
    db,  # pointer to the partial sum of biases gradient
    dres,
    dres_in,
    mean,
    rstd,
    T,
    G: tl.constexpr,
    D: tl.constexpr,
    BS,
    BT: tl.constexpr,
    BD: tl.constexpr,
    GS: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    HAS_DRESIDUAL: tl.constexpr,
    STORE_DRESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RECOMPUTE_OUTPUT: tl.constexpr,
    INPUT_HEADS: tl.constexpr = 1,
    INPUT_TOKEN_STRIDE: tl.constexpr = 0,
    EPS: tl.constexpr = None,
):
    i_s = tl.program_id(0)
    i_g, i_sg = i_s // GS, i_s % GS

    o_d = tl.arange(0, BD)
    m_d = o_d < D
    if HAS_WEIGHT:
        b_w = tl.load(w + i_g * D + o_d, mask=m_d).to(tl.float32)
    if dw is not None:
        b_dw = tl.zeros((BT, BD), dtype=tl.float32)
    if HAS_BIAS:
        b_b = tl.load(b + i_g * D + o_d, mask=m_d, other=0.0).to(tl.float32)
    if db is not None:
        b_db = tl.zeros((BT, BD), dtype=tl.float32)

    T = min(i_sg * BS + BS, T // G)
    for i_t in range(i_sg * BS, T, BT):
        p_x = tl.make_block_ptr(x + i_g * D, (T, D), (G*D, 1), (i_t, 0), (BT, BD), (1, 0))
        p_dy = tl.make_block_ptr(dy + i_g * D, (T, D), (G*D, 1), (i_t, 0), (BT, BD), (1, 0))
        if dx is not None:
            p_dx = tl.make_block_ptr(dx + i_g * D, (T, D), (G*D, 1), (i_t, 0), (BT, BD), (1, 0))
        # [BT, BD]
        if INPUT_TOKEN_STRIDE:
            rows = i_t + tl.arange(0, BT)
            offsets = ((rows // INPUT_HEADS)[:, None].to(tl.int64) * INPUT_TOKEN_STRIDE
                       + (rows % INPUT_HEADS)[:, None] * D + o_d[None, :])
            b_x = tl.load(x + offsets, (rows[:, None] < T) & m_d[None, :], 0).to(tl.float32)
        else:
            b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
        b_dy = tl.load(p_dy, boundary_check=(0, 1)).to(tl.float32)

        if not IS_RMS_NORM:
            p_mean = tl.make_block_ptr(mean + i_g, (T,), (G,), (i_t,), (BT,), (0,))
            b_mean = tl.load(p_mean, boundary_check=(0,))
        p_rstd = tl.make_block_ptr(rstd + i_g, (T,), (G,), (i_t,), (BT,), (0,))
        b_rstd = tl.load(p_rstd, boundary_check=(0,))
        # Compute dx
        b_xhat = (b_x - b_mean[:, None]) * b_rstd[:, None] if not IS_RMS_NORM else b_x * b_rstd[:, None]
        b_xhat = tl.where(m_d[None, :], b_xhat, 0.0)

        b_y = b_xhat * b_w[None, :] if HAS_WEIGHT else b_xhat
        if HAS_BIAS:
            b_y = b_y + b_b[None, :]
        if RECOMPUTE_OUTPUT:
            p_y = tl.make_block_ptr(y + i_g * D, (T, D), (G*D, 1), (i_t, 0), (BT, BD), (1, 0))
            tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))

        b_wdy = b_dy

        if HAS_WEIGHT or HAS_BIAS:
            m_t = (i_t + tl.arange(0, BT)) < T
        if HAS_WEIGHT:
            b_wdy = b_dy * b_w
        if dw is not None:
            b_dw += tl.where(m_t[:, None], b_dy * b_xhat, 0.0)
        if db is not None:
            b_db += tl.where(m_t[:, None], b_dy, 0.0)
        if dx is not None:
            if not IS_RMS_NORM:
                b_c1 = tl.sum(b_xhat * b_wdy, axis=1) / D
                b_c2 = tl.sum(b_wdy, axis=1) / D
                b_dx = (b_wdy - (b_xhat * b_c1[:, None] + b_c2[:, None])) * b_rstd[:, None]
                if D == 1:
                    # Singleton LayerNorm is constant in x. FMA contraction of
                    # FP32 cotangents can otherwise leave a cancellation residue.
                    b_dx = tl.full((BT, BD), 0.0, tl.float32)
            else:
                b_c1 = tl.sum(b_xhat * b_wdy, axis=1) / D
                b_dx = (b_wdy - b_xhat * b_c1[:, None]) * b_rstd[:, None]
                if D == 1 and EPS is not None:
                    # Use the epsilon form where the ordinary derivative
                    # cancels, retaining the well-conditioned form near zero.
                    tail = (b_wdy * b_rstd[:, None]) * (EPS * b_rstd[:, None]) * b_rstd[:, None]
                    b_dx = tl.where(tl.abs(b_xhat) < 0.5, b_dx, tail)
            if HAS_DRESIDUAL:
                p_dres = tl.make_block_ptr(dres + i_g * D, (T, D), (G*D, 1), (i_t, 0), (BT, BD), (1, 0))
                b_dres = tl.load(p_dres, boundary_check=(0, 1)).to(tl.float32)
                b_dx += b_dres
            # Write dx
            if STORE_DRESIDUAL:
                p_dres_in = tl.make_block_ptr(dres_in + i_g * D, (T, D), (G*D, 1), (i_t, 0), (BT, BD), (1, 0))
                tl.store(p_dres_in, b_dx.to(p_dres_in.dtype.element_ty), boundary_check=(0, 1))

            tl.store(p_dx, b_dx.to(p_dx.dtype.element_ty), boundary_check=(0, 1))

    if dw is not None:
        tl.store(dw + i_s * D + o_d, tl.sum(b_dw, axis=0), mask=m_d)
    if db is not None:
        tl.store(db + i_s * D + o_d, tl.sum(b_db, axis=0), mask=m_d)


@triton.heuristics({
    'RECOMPUTE_OUTPUT': lambda args: args['y'] is not None,
    'num_warps': lambda args: 8 if args['BD'] > 4096 else 4,
    'num_stages': lambda args: 3,
})
@triton.jit(do_not_specialize=["T", "BS"])
def layer_norm_bwd_kernel1(
    x,  # pointer to the input
    w,  # pointer to the weights
    b,  # pointer to the biases
    y,  # pointer to the output to be recomputed
    dy,  # pointer to the output gradient
    dx,  # pointer to the input gradient
    dw,  # pointer to the partial sum of weights gradient
    db,  # pointer to the partial sum of biases gradient
    dres,
    dres_in,
    mean,
    rstd,
    T,
    G: tl.constexpr,
    D: tl.constexpr,
    BS,
    BD: tl.constexpr,
    GS: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    HAS_DRESIDUAL: tl.constexpr,
    STORE_DRESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RECOMPUTE_OUTPUT: tl.constexpr,
    INPUT_HEADS: tl.constexpr = 1,
    INPUT_TOKEN_STRIDE: tl.constexpr = 0,
    UNFUSED_ADD: tl.constexpr = False,
):
    i_s = tl.program_id(0)
    i_g, i_sg = i_s // GS, i_s % GS

    o_d = tl.arange(0, BD)
    mask = o_d < D

    if HAS_WEIGHT:
        b_w = tl.load(w + i_g * D + o_d, mask=mask).to(tl.float32)
    if dw is not None:
        b_dw = tl.zeros((BD,), dtype=tl.float32)
    if RECOMPUTE_OUTPUT and HAS_BIAS:
        b_b = tl.load(b + i_g * D + o_d, mask=mask, other=0.0).to(tl.float32)
    if db is not None:
        b_db = tl.zeros((BD,), dtype=tl.float32)

    for i_t in range(i_sg * BS * G + i_g, min((i_sg * BS + BS) * G + i_g, T), G):
        if INPUT_TOKEN_STRIDE:
            offset = (i_t // INPUT_HEADS).to(tl.int64) * INPUT_TOKEN_STRIDE + (i_t % INPUT_HEADS) * D
        else:
            offset = i_t * D
        b_x = tl.load(x + offset + o_d, mask=mask, other=0).to(tl.float32)
        b_dy = tl.load(dy + i_t * D + o_d, mask=mask, other=0).to(tl.float32)

        if not IS_RMS_NORM:
            b_mean = tl.load(mean + i_t)
        b_rstd = tl.load(rstd + i_t)
        # Compute dx
        b_xhat = (b_x - b_mean) * b_rstd if not IS_RMS_NORM else b_x * b_rstd
        b_xhat = tl.where(mask, b_xhat, 0.0)
        if RECOMPUTE_OUTPUT:
            b_y = b_xhat * b_w if HAS_WEIGHT else b_xhat
            if HAS_BIAS:
                b_y = b_y + b_b
            tl.store(y + i_t * D + o_d, b_y, mask=mask)
        b_wdy = b_dy
        if HAS_WEIGHT:
            b_wdy = b_dy * b_w
        if dw is not None:
            b_dw += b_dy * b_xhat
        if db is not None:
            b_db += b_dy
        if dx is not None:
            if not IS_RMS_NORM:
                b_c1 = tl.sum(b_xhat * b_wdy, axis=0) / D
                b_c2 = tl.sum(b_wdy, axis=0) / D
                b_dx = (b_wdy - (b_xhat * b_c1 + b_c2)) * b_rstd
                if D == 1:
                    b_dx = tl.full((BD,), 0.0, tl.float32)
            else:
                b_c1 = tl.sum(b_xhat * b_wdy, axis=0) / D
                b_dx = (b_wdy - b_xhat * b_c1) * b_rstd
            if HAS_DRESIDUAL:
                b_dres = tl.load(dres + i_t * D + o_d, mask=mask, other=0).to(tl.float32)
                if UNFUSED_ADD:
                    # Match a separate residual add after rounding the norm gradient.
                    b_dx = tl.inline_asm_elementwise(
                        "add.rn.f32 $0, $1, $2;", "=f,f,f", [b_dx, b_dres], tl.float32, True, 1,
                    )
                else:
                    b_dx += b_dres
            # Write dx
            b_dx = tl.cast(b_dx, dtype=dx.dtype.element_ty, fp_downcast_rounding='rtne')
            if STORE_DRESIDUAL:
                tl.store(dres_in + i_t * D + o_d, b_dx, mask=mask)
            tl.store(dx + i_t * D + o_d, b_dx, mask=mask)

    if dw is not None:
        tl.store(dw + i_s * D + o_d, b_dw, mask=mask)
    if db is not None:
        tl.store(db + i_s * D + o_d, b_db, mask=mask)


class NormalizationWorkspace:
    """Private statistics for one inference forward on one CUDA stream.

    Outputs never alias this workspace. Its owner must serialize uses on the
    creating stream; separate forwards/streams must construct separate objects.
    Statistics remain written by the original kernels, with aligned pointers.
    """

    def __init__(self, max_rows, device):
        if not torch.is_inference_mode_enabled():
            raise RuntimeError("normalization workspace requires inference mode")
        self.buffer = torch.empty(
            (2, triton.cdiv(max_rows, 64) * 64), device=device, dtype=torch.float32
        )
        self.views = {}

    def statistics(self, rows, is_rms_norm, device):
        if device != self.buffer.device or rows > self.buffer.shape[1]:
            raise ValueError("normalization workspace device/capacity mismatch")
        key = (rows, is_rms_norm)
        if key not in self.views:
            self.views[key] = (
                None if is_rms_norm else self.buffer[0, :rows], self.buffer[1, :rows]
            )
        return self.views[key]


def layer_norm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
    residual: torch.Tensor = None,
    out_dtype: torch.dtype = None,
    residual_dtype: torch.dtype = None,
    is_rms_norm: bool = False,
    num_groups: int = 1,
    workspace: NormalizationWorkspace = None,
):
    if residual is not None and residual_dtype is None:
        residual_dtype = residual.dtype
    T, D, G = *x.shape, num_groups
    if residual is not None:
        assert residual.shape == (T, D)
    if weight is not None:
        assert weight.shape == (G * D,)
    if bias is not None:
        assert bias.shape == (G * D,)
    # allocate output
    y = torch.empty_like(x, dtype=x.dtype if out_dtype is None else out_dtype)
    if residual is not None or (residual_dtype is not None and residual_dtype != x.dtype):
        res_out = torch.empty(T, D, device=x.device, dtype=residual_dtype)
    else:
        res_out = None
    if workspace is None:
        mean = torch.empty((T,), dtype=torch.float, device=x.device) if not is_rms_norm else None
        rstd = torch.empty((T,), dtype=torch.float, device=x.device)
    else:
        mean, rstd = workspace.statistics(T, is_rms_norm, x.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    # heuristics for number of warps

    if D <= 512:
        NB = min(4, triton.cdiv(T, 2048))
        def grid(meta): return (triton.cdiv(T, meta['BT']), )
        layer_norm_fwd_kernel[grid](
            x,
            y,
            weight,
            bias,
            residual,
            res_out,
            mean,
            rstd,
            eps,
            T=T,
            G=G,
            D=D,
            BD=BD,
            NB=NB,
            IS_RMS_NORM=is_rms_norm,
            HAS_RESIDUAL=residual is not None,
            STORE_RESIDUAL_OUT=res_out is not None,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
        )
    else:
        num_warps = min(16, max(4, BD // 2048))
        # Small aligned Hopper RMSNorm grids benefit from more warps per row.
        # Keep large grids at the original schedule: sixteen warps restrict
        # residency to four blocks/SM, and an extra wave can erase the gain.
        if is_nvidia and is_rms_norm and x.dtype == torch.bfloat16 and BD == 4096 and D % 512 == 0:
            props = torch.cuda.get_device_properties(x.device)
            if (props.major, props.minor) == (9, 0) and T <= 4 * props.multi_processor_count:
                num_warps = 16
        layer_norm_fwd_kernel1[(T,)](
            x,
            y,
            weight,
            bias,
            residual,
            res_out,
            mean,
            rstd,
            eps,
            G=G,
            D=D,
            BD=BD,
            num_warps=num_warps,
            IS_RMS_NORM=is_rms_norm,
            HAS_RESIDUAL=residual is not None,
            STORE_RESIDUAL_OUT=res_out is not None,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
        )
    # res_out is None if residual is None and residual_dtype == input_dtype
    return y, mean, rstd, res_out if res_out is not None else x


def layer_norm_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean: torch.Tensor = None,
    rstd: torch.Tensor = None,
    dres: torch.Tensor = None,
    has_residual: bool = False,
    is_rms_norm: bool = False,
    x_dtype: torch.dtype = None,
    recompute_output: bool = False,
    num_groups: int = 1,
    input_heads: int = 1,
    input_token_stride: int = 0,
    compute_input_grad: bool = True,
    compute_weight_grad: bool = True,
    compute_bias_grad: bool = True,
    eps: float = None,
    unfused_add: bool = False,
):
    T, D = dy.shape
    G = num_groups
    if input_token_stride:
        # Packed Q/K views have contiguous heads but gaps between tokens.
        assert G == 1 and x.numel() == T * D and x.stride(-1) == 1
        assert not has_residual and not recompute_output
    else:
        assert x.shape == (T, D)
    assert dy.shape == (T, D)
    if dres is not None:
        assert dres.shape == (T, D)
    if weight is not None:
        assert weight.shape == (G * D,)
    if bias is not None:
        assert bias.shape == (G * D,)
    if not compute_input_grad and has_residual:
        raise ValueError("residual backward requires an input gradient buffer")
    # allocate output
    dx = torch.empty((T, D), dtype=x.dtype if x_dtype is None else x_dtype, device=x.device) if compute_input_grad else None
    dres_in = torch.empty_like(x) if has_residual and dx.dtype != x.dtype else None
    y = torch.empty(T, D, dtype=dy.dtype, device=dy.device) if recompute_output else None

    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    # each program handles one group only
    NS = triton.cdiv(_CONV_MP_COUNT, G) * G
    if is_rms_norm and G == 1 and (BD <= 1024 or D == 2560) and T >= 16 * NS and is_hopper_device(x.device):
        # More independent row blocks give the full-width RMSNorm enough
        # work per SM while reducing each program's serial row loop.
        NS *= 4 if BD <= 1024 else 3
    BS = triton.cdiv(T, NS)
    GS = NS // G

    dw = torch.empty((NS, D), dtype=torch.float, device=weight.device) if weight is not None and compute_weight_grad else None
    db = torch.empty((NS, D), dtype=torch.float, device=bias.device) if bias is not None and compute_bias_grad else None
    grid = (NS,)

    if D <= 512:
        layer_norm_bwd_kernel[grid](
            x,
            weight,
            bias,
            y,
            dy,
            dx,
            dw,
            db,
            dres,
            dres_in,
            mean,
            rstd,
            T=T,
            INPUT_HEADS=input_heads, INPUT_TOKEN_STRIDE=input_token_stride,
            G=G,
            D=D,
            BS=BS,
            BD=BD,
            EPS=eps,
            GS=GS,
            IS_RMS_NORM=is_rms_norm,
            HAS_DRESIDUAL=dres is not None,
            STORE_DRESIDUAL=dres_in is not None,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
        )
    else:
        layer_norm_bwd_kernel1[grid](
            x,
            weight,
            bias,
            y,
            dy,
            dx,
            dw,
            db,
            dres,
            dres_in,
            mean,
            rstd,
            T=T,
            INPUT_HEADS=input_heads, INPUT_TOKEN_STRIDE=input_token_stride,
            G=G,
            D=D,
            BS=BS,
            BD=BD,
            GS=GS,
            IS_RMS_NORM=is_rms_norm,
            UNFUSED_ADD=unfused_add,
            HAS_DRESIDUAL=dres is not None,
            STORE_DRESIDUAL=dres_in is not None,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
        )
    dw, db = finalize_norm_grads(dw, db, weight, bias, G)
    # Don't need to compute dres_in separately in this case
    if has_residual and dx.dtype == x.dtype:
        dres_in = dx
    return (dx, dw, db, dres_in) if not recompute_output else (dx, dw, db, dres_in, y)


class LayerNormFunction(torch.autograd.Function):

    @staticmethod
    @eager_cuda_launchers.autograd_forward(
        attributes=("eps", "is_rms_norm", "num_groups", "has_residual", "prenorm", "x_dtype"),
        shape_attribute="x_shape_og",
    )
    @input_guard
    def forward(
        ctx,
        x,
        weight,
        bias,
        residual: torch.Tensor = None,
        eps: float = 1e-5,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
        is_rms_norm: bool = False,
        num_groups: int = 1,
        workspace: NormalizationWorkspace = None,
    ):
        x_shape_og = x.shape

        if x.shape[-1] % num_groups != 0:
            raise ValueError('num_channels must be divisible by num_groups')
        # reshape input data into 2D tensor
        x = x.reshape(-1, (x.shape[-1] // num_groups))
        if residual is not None:
            assert residual.shape == x_shape_og
            residual = residual.reshape_as(x)
        residual_dtype = (
            residual.dtype
            if residual is not None
            else (torch.float32 if residual_in_fp32 else None)
        )
        # Keep statistic outputs even in inference: removing these pointers
        # changes autotuning signatures and can change floating-point rounding.
        y, mean, rstd, res_out = layer_norm_fwd(
            x,
            weight,
            bias,
            eps,
            residual,
            residual_dtype=residual_dtype,
            is_rms_norm=is_rms_norm,
            num_groups=num_groups,
            workspace=workspace,
        )
        if ctx is not None:
            ctx.save_for_backward(res_out, weight, bias, mean, rstd)
            ctx.x_shape_og = x_shape_og
            ctx.eps = eps
            ctx.is_rms_norm = is_rms_norm
            ctx.num_groups = num_groups
            ctx.has_residual = residual is not None
            ctx.prenorm = prenorm
            ctx.x_dtype = x.dtype
        y = y.reshape(x_shape_og)
        return y if not prenorm else (y, res_out.reshape(x_shape_og))

    @staticmethod
    @eager_cuda_launchers.autograd_backward(
        attributes=("x_shape_og", "eps", "is_rms_norm", "num_groups", "has_residual", "prenorm", "x_dtype"),
        shape_attribute="x_shape_og", flat_rows=(0, 4),
    )
    @input_guard
    def backward(ctx, dy, *args):
        x, weight, bias, mean, rstd = ctx.saved_tensors
        dy = dy.reshape(-1, (dy.shape[-1] // ctx.num_groups))
        assert dy.shape == x.shape
        if ctx.prenorm:
            dresidual = args[0]
            dresidual = dresidual.reshape(-1, x.shape[-1])
            assert dresidual.shape == x.shape
        else:
            dresidual = None
        dx, dw, db, dresidual_in = layer_norm_bwd(
            dy,
            x,
            weight,
            bias,
            mean,
            rstd,
            dresidual,
            ctx.has_residual,
            ctx.is_rms_norm,
            x_dtype=ctx.x_dtype,
            num_groups=ctx.num_groups
        )
        return (
            dx.reshape(ctx.x_shape_og),
            dw,
            db,
            dresidual_in.reshape(ctx.x_shape_og) if ctx.has_residual else None,
            None,
            None,
            None,
            None,
            None
        )


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor = None,
    eps: float = 1e-5,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    is_rms_norm: bool = False,
    workspace: NormalizationWorkspace = None,
):
    # Inference has no backward consumer. Reuse the forward without autograd
    # bookkeeping; compiled/training calls retain the autograd entry point.
    if not torch.compiler.is_compiling() and torch.is_inference_mode_enabled():
        return LayerNormFunction.forward(
            None, x, weight, bias, residual, eps, prenorm, residual_in_fp32, is_rms_norm, workspace=workspace
        )
    if workspace is not None:
        raise RuntimeError("normalization workspace requires eager inference mode")
    return LayerNormFunction.apply(
        x,
        weight,
        bias,
        residual,
        eps,
        prenorm,
        residual_in_fp32,
        is_rms_norm
    )


def group_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor = None,
    eps: float = 1e-5,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    is_rms_norm: bool = False,
    num_groups: int = 1,
    workspace: NormalizationWorkspace = None,
):
    # Inference has no backward consumer. Reuse the forward without autograd
    # bookkeeping; compiled/training calls retain the autograd entry point.
    if not torch.compiler.is_compiling() and torch.is_inference_mode_enabled():
        return LayerNormFunction.forward(
            None, x, weight, bias, residual, eps, prenorm, residual_in_fp32, is_rms_norm, num_groups, workspace=workspace
        )
    if workspace is not None:
        raise RuntimeError("normalization workspace requires eager inference mode")
    return LayerNormFunction.apply(
        x,
        weight,
        bias,
        residual,
        eps,
        prenorm,
        residual_in_fp32,
        is_rms_norm,
        num_groups
    )


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor = None,
    eps: float = 1e-5,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    workspace: NormalizationWorkspace = None,
):
    # Inference has no backward consumer. Reuse the forward without autograd
    # bookkeeping; compiled/training calls retain the autograd entry point.
    if not torch.compiler.is_compiling() and torch.is_inference_mode_enabled():
        return LayerNormFunction.forward(
            None, x, weight, bias, residual, eps, prenorm, residual_in_fp32, True, workspace=workspace
        )
    if workspace is not None:
        raise RuntimeError("normalization workspace requires eager inference mode")
    return LayerNormFunction.apply(
        x,
        weight,
        bias,
        residual,
        eps,
        prenorm,
        residual_in_fp32,
        True
    )


def layer_norm_linear(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    linear_weight: torch.Tensor,
    linear_bias: torch.Tensor,
    residual: torch.Tensor = None,
    eps: float = 1e-5,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    is_rms_norm: bool = False,
    num_groups: int = 1
):
    return LayerNormLinearFunction.apply(
        x,
        norm_weight,
        norm_bias,
        linear_weight,
        linear_bias,
        residual,
        eps,
        prenorm,
        residual_in_fp32,
        is_rms_norm,
        num_groups
    )


def rms_norm_linear(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    linear_weight: torch.Tensor,
    linear_bias: torch.Tensor,
    residual: torch.Tensor = None,
    eps: float = 1e-5,
    prenorm: bool = False,
    residual_in_fp32: bool = False
):
    return layer_norm_linear(
        x=x,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        linear_weight=linear_weight,
        linear_bias=linear_bias,
        residual=residual,
        eps=eps,
        prenorm=prenorm,
        residual_in_fp32=residual_in_fp32,
        is_rms_norm=True
    )


def group_norm_linear(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    linear_weight: torch.Tensor,
    linear_bias: torch.Tensor,
    residual: torch.Tensor = None,
    eps: float = 1e-5,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    is_rms_norm: bool = False,
    num_groups: int = 1
):
    return layer_norm_linear(
        x=x,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        linear_weight=linear_weight,
        linear_bias=linear_bias,
        residual=residual,
        eps=eps,
        prenorm=prenorm,
        residual_in_fp32=residual_in_fp32,
        is_rms_norm=is_rms_norm,
        num_groups=num_groups
    )


class LayerNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        elementwise_affine: bool = True,
        bias: bool = False,
        eps: float = 1e-5
    ) -> LayerNorm:
        super().__init__()

        self.hidden_size = hidden_size
        self.elementwise_affine = elementwise_affine
        self.eps = eps

        self.register_parameter("weight", None)
        self.register_parameter("bias", None)
        if elementwise_affine:
            self.weight = nn.Parameter(torch.empty(hidden_size))
            if bias:
                self.bias = nn.Parameter(torch.empty(hidden_size))

        self.reset_parameters()

    def reset_parameters(self):
        if self.elementwise_affine:
            nn.init.ones_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    def __repr__(self) -> str:
        s = f"{self.__class__.__name__}({self.hidden_size}"
        if not self.elementwise_affine:
            s += f", elementwise_affine={self.elementwise_affine}"
        s += f", eps={self.eps}"
        s += ")"
        return s

    def forward(self, x, residual=None, prenorm=False, residual_in_fp32=False, workspace=None):
        return layer_norm(
            x,
            self.weight,
            self.bias,
            residual=residual,
            eps=self.eps,
            prenorm=prenorm,
            residual_in_fp32=residual_in_fp32,
            workspace=workspace,
        )


class GroupNorm(nn.Module):

    def __init__(
        self,
        num_groups: int,
        hidden_size: int,
        elementwise_affine: bool = True,
        bias: bool = False,
        eps: float = 1e-5,
        is_rms_norm: bool = False
    ) -> GroupNorm:
        super().__init__()

        if hidden_size % num_groups != 0:
            raise ValueError('num_channels must be divisible by num_groups')

        self.num_groups = num_groups
        self.hidden_size = hidden_size
        self.elementwise_affine = elementwise_affine
        self.eps = eps
        self.is_rms_norm = is_rms_norm

        self.register_parameter("weight", None)
        self.register_parameter("bias", None)
        if elementwise_affine:
            self.weight = nn.Parameter(torch.empty(hidden_size))
            if bias:
                self.bias = nn.Parameter(torch.empty(hidden_size))

        self.reset_parameters()

    def reset_parameters(self):
        if self.elementwise_affine:
            nn.init.ones_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    def __repr__(self) -> str:
        s = f"{self.__class__.__name__}({self.num_groups}, {self.hidden_size}"
        if not self.elementwise_affine:
            s += f", elementwise_affine={self.elementwise_affine}"
        if self.is_rms_norm:
            s += f", is_rms_norm={self.is_rms_norm}"
        s += f", eps={self.eps}"
        s += ")"
        return s

    def forward(self, x, residual=None, prenorm=False, residual_in_fp32=False, workspace=None):
        return group_norm(
            x,
            self.weight,
            self.bias,
            residual=residual,
            eps=self.eps,
            prenorm=prenorm,
            residual_in_fp32=residual_in_fp32,
            workspace=workspace,
            is_rms_norm=self.is_rms_norm,
            num_groups=self.num_groups
        )


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        elementwise_affine: bool = True,
        bias: bool = False,
        eps: float = 1e-5
    ) -> RMSNorm:
        super().__init__()

        self.hidden_size = hidden_size
        self.elementwise_affine = elementwise_affine
        self.eps = eps

        self.register_parameter("weight", None)
        self.register_parameter("bias", None)
        if elementwise_affine:
            self.weight = nn.Parameter(torch.empty(hidden_size))
            if bias:
                self.bias = nn.Parameter(torch.empty(hidden_size))

        self.reset_parameters()

    def reset_parameters(self):
        if self.elementwise_affine:
            nn.init.ones_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    def __repr__(self) -> str:
        s = f"{self.__class__.__name__}({self.hidden_size}"
        if not self.elementwise_affine:
            s += f", elementwise_affine={self.elementwise_affine}"
        s += f", eps={self.eps}"
        s += ")"
        return s

    def forward(self, x, residual=None, prenorm=False, residual_in_fp32=False, workspace=None):
        return rms_norm(
            x,
            self.weight,
            self.bias,
            residual=residual,
            eps=self.eps,
            prenorm=prenorm,
            residual_in_fp32=residual_in_fp32,
            workspace=workspace,
        )


class LayerNormLinearFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        x,
        norm_weight,
        norm_bias,
        linear_weight,
        linear_bias,
        residual=None,
        eps=1e-5,
        prenorm=False,
        residual_in_fp32=False,
        is_rms_norm=False,
        num_groups=1
    ):
        x_shape_og = x.shape

        if x.shape[-1] % num_groups != 0:
            raise ValueError('num_channels must be divisible by num_groups')
        # reshape input data into 2D tensor
        x = x.reshape(-1, (x.shape[-1] // num_groups))
        if residual is not None:
            assert residual.shape == x_shape_og
            residual = residual.reshape_as(x)
        residual_dtype = (
            residual.dtype
            if residual is not None
            else (torch.float32 if residual_in_fp32 else None)
        )
        y, mean, rstd, res_out = layer_norm_fwd(
            x,
            norm_weight,
            norm_bias,
            eps,
            residual,
            out_dtype=None if not torch.is_autocast_enabled() else torch.get_autocast_gpu_dtype(),
            residual_dtype=residual_dtype,
            is_rms_norm=is_rms_norm,
            num_groups=num_groups
        )
        y = y.reshape(x_shape_og)
        dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else y.dtype
        linear_weight = linear_weight.to(dtype)
        linear_bias = linear_bias.to(dtype) if linear_bias is not None else None
        out = F.linear(y.to(linear_weight.dtype), linear_weight, linear_bias)
        # We don't store y, will be recomputed in the backward pass to save memory
        ctx.save_for_backward(res_out, norm_weight, norm_bias, linear_weight, mean, rstd)
        ctx.x_shape_og = x_shape_og
        ctx.eps = eps
        ctx.is_rms_norm = is_rms_norm
        ctx.num_groups = num_groups
        ctx.has_residual = residual is not None
        ctx.prenorm = prenorm
        ctx.x_dtype = x.dtype
        ctx.linear_bias_is_none = linear_bias is None
        return out if not prenorm else (out, res_out.reshape(x_shape_og))

    @staticmethod
    @input_guard
    def backward(ctx, dout, *args):
        x, norm_weight, norm_bias, linear_weight, mean, rstd = ctx.saved_tensors
        dout = dout.reshape(-1, dout.shape[-1])
        dy = F.linear(dout, linear_weight.t())
        dy = dy.reshape(-1, (dy.shape[-1] // ctx.num_groups))
        dlinear_bias = None if ctx.linear_bias_is_none else dout.sum(0)
        assert dy.shape == x.shape
        if ctx.prenorm:
            dresidual = args[0]
            dresidual = dresidual.reshape(-1, x.shape[-1])
            assert dresidual.shape == x.shape
        else:
            dresidual = None
        dx, dnorm_weight, dnorm_bias, dresidual_in, y = layer_norm_bwd(
            dy,
            x,
            norm_weight,
            norm_bias,
            mean,
            rstd,
            dresidual,
            ctx.has_residual,
            ctx.is_rms_norm,
            x_dtype=ctx.x_dtype,
            recompute_output=True,
            num_groups=ctx.num_groups
        )
        dlinear_weight = torch.einsum("bo,bi->oi", dout, y.view(-1, linear_weight.shape[-1]))
        return (
            dx.reshape(ctx.x_shape_og),
            dnorm_weight,
            dnorm_bias,
            dlinear_weight,
            dlinear_bias,
            dresidual_in.reshape(ctx.x_shape_og) if ctx.has_residual else None,
            None,
            None,
            None,
            None,
            None
        )


class LayerNormLinear(nn.Module):

    def __init__(
        self,
        hidden_size,
        elementwise_affine: bool = True,
        bias: bool = False,
        eps: float = 1e-5
    ) -> LayerNormLinear:
        super().__init__()

        self.hidden_size = hidden_size
        self.elementwise_affine = elementwise_affine
        self.eps = eps

        self.register_parameter("weight", None)
        self.register_parameter("bias", None)
        if elementwise_affine:
            self.weight = nn.Parameter(torch.empty(hidden_size))
            if bias:
                self.bias = nn.Parameter(torch.empty(hidden_size))

        self.reset_parameters()

    def reset_parameters(self):
        if self.elementwise_affine:
            nn.init.ones_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    def __repr__(self) -> str:
        s = f"{self.__class__.__name__}({self.hidden_size}"
        if not self.elementwise_affine:
            s += f", elementwise_affine={self.elementwise_affine}"
        s += f", eps={self.eps}"
        s += ")"
        return s

    def forward(self, x, weight, bias, residual=None, prenorm=False, residual_in_fp32=False):
        return layer_norm_linear(
            x=x,
            norm_weight=self.weight,
            norm_bias=self.bias,
            linear_weight=weight,
            linear_bias=bias,
            residual=residual,
            eps=self.eps,
            prenorm=prenorm,
            residual_in_fp32=residual_in_fp32,
            is_rms_norm=False
        )


class GroupNormLinear(nn.Module):

    def __init__(
        self,
        num_groups: int,
        hidden_size: int,
        elementwise_affine: bool = True,
        bias: bool = False,
        eps: float = 1e-5,
        is_rms_norm: bool = False
    ) -> GroupNormLinear:
        super().__init__()

        if hidden_size % num_groups != 0:
            raise ValueError('num_channels must be divisible by num_groups')

        self.num_groups = num_groups
        self.hidden_size = hidden_size
        self.elementwise_affine = elementwise_affine
        self.eps = eps
        self.is_rms_norm = is_rms_norm

        self.register_parameter("weight", None)
        self.register_parameter("bias", None)
        if elementwise_affine:
            self.weight = nn.Parameter(torch.empty(hidden_size))
            if bias:
                self.bias = nn.Parameter(torch.empty(hidden_size))

        self.reset_parameters()

    def reset_parameters(self):
        if self.elementwise_affine:
            nn.init.ones_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    def __repr__(self) -> str:
        s = f"{self.__class__.__name__}({self.num_groups}, {self.hidden_size}"
        if not self.elementwise_affine:
            s += f", elementwise_affine={self.elementwise_affine}"
        if self.is_rms_norm:
            s += f", is_rms_norm={self.is_rms_norm}"
        s += f", eps={self.eps}"
        s += ")"
        return s

    def forward(self, x, weight, bias, residual=None, prenorm=False, residual_in_fp32=False):
        return layer_norm_linear(
            x=x,
            norm_weight=self.weight,
            norm_bias=self.bias,
            linear_weight=weight,
            linear_bias=bias,
            residual=residual,
            eps=self.eps,
            prenorm=prenorm,
            residual_in_fp32=residual_in_fp32,
            is_rms_norm=self.is_rms_norm,
            num_groups=self.num_groups
        )


class RMSNormLinear(nn.Module):

    def __init__(
        self,
        hidden_size,
        elementwise_affine: bool = True,
        bias: bool = False,
        eps: float = 1e-5
    ) -> RMSNormLinear:
        super().__init__()

        self.hidden_size = hidden_size
        self.elementwise_affine = elementwise_affine
        self.eps = eps

        self.register_parameter("weight", None)
        self.register_parameter("bias", None)
        if elementwise_affine:
            self.weight = nn.Parameter(torch.empty(hidden_size))
            if bias:
                self.bias = nn.Parameter(torch.empty(hidden_size))

        self.reset_parameters()

    def reset_parameters(self):
        if self.elementwise_affine:
            nn.init.ones_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    def __repr__(self) -> str:
        s = f"{self.__class__.__name__}({self.hidden_size}"
        if not self.elementwise_affine:
            s += f", elementwise_affine={self.elementwise_affine}"
        s += f", eps={self.eps}"
        s += ")"
        return s

    def forward(self, x, weight, bias, residual=None, prenorm=False, residual_in_fp32=False):
        return layer_norm_linear(
            x=x,
            norm_weight=self.weight,
            norm_bias=self.bias,
            linear_weight=weight,
            linear_bias=bias,
            residual=residual,
            eps=self.eps,
            prenorm=prenorm,
            residual_in_fp32=residual_in_fp32,
            is_rms_norm=True
        )


class NormParallel(ParallelStyle):

    def __init__(self, *, sequence_dim: int = 1, use_local_output: bool = False):
        super().__init__()
        self.sequence_sharding = (Shard(sequence_dim),)
        self.use_local_output = use_local_output

    def _replicate_module_fn(
        self, name: str, module: nn.Module, device_mesh: DeviceMesh
    ):
        for p_name, param in module.named_parameters():
            # simple replication with fixed ones_ init from LayerNorm/RMSNorm, which allow
            # us to simply just use from_local
            replicated_param = torch.nn.Parameter(
                DTensor.from_local(param, device_mesh, [Replicate()], run_check=False)
            )
            module.register_parameter(p_name, replicated_param)

    @staticmethod
    def _prepare_input_fn(sequence_sharding, mod, inputs, device_mesh):
        input_tensor = inputs[0]
        if isinstance(input_tensor, DTensor):
            # if the passed in input DTensor is not sharded on the sequence dim, we need to redistribute it
            if input_tensor.placements != sequence_sharding:
                input_tensor = input_tensor.redistribute(
                    placements=sequence_sharding, async_op=True
                )
            return input_tensor
        elif isinstance(input_tensor, torch.Tensor):
            # assume the input passed in already sharded on the sequence dim and create the DTensor
            return DTensor.from_local(
                input_tensor, device_mesh, sequence_sharding, run_check=False
            )
        else:
            raise ValueError(
                f"expecting input of {mod} to be a torch.Tensor or DTensor, but got {input_tensor}"
            )

    @staticmethod
    def _prepare_output_fn(use_local_output, mod, outputs, device_mesh):
        return outputs.to_local() if use_local_output else outputs

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        return distribute_module(
            module,
            device_mesh,
            self._replicate_module_fn,
            partial(self._prepare_input_fn, self.sequence_sharding),
            partial(self._prepare_output_fn, self.use_local_output),
        )

@triton.jit
def grouped_norm_kernel(
    X0,
    X1,
    X2,
    X3,
    W0,
    W1,
    W2,
    W3,
    Y0,
    Y1,
    Y2,
    Y3,
    L0,
    L1,
    S0,
    S1,
    S2,
    S3,
    MODE: tl.constexpr,
    ROWS: tl.constexpr,
    INNER: tl.constexpr,
    BSTRIDE: tl.constexpr,
    RSTRIDE: tl.constexpr,
    CSTRIDE: tl.constexpr,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BN: tl.constexpr,
    BT: tl.constexpr,
):
    # Separate pointer arguments support torch.compile capture.
    X, W, Y = (X0, X1, X2, X3), (W0, W1, W2, W3), (Y0, Y1, Y2, Y3)
    LOGS, STATS = (L0, L1), (S0, S1, S2, S3)
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BN)
    start = 0
    for i in tl.static_range(len(X)):
        blocks = tl.cdiv(ROWS[i], BT)
        if (pid >= start) & (pid < start + blocks):
            rows = (pid - start) * BT + tl.arange(0, BT)
            offset = (rows.to(tl.int64) // INNER[i]) * BSTRIDE[i] + (rows.to(tl.int64) % INNER[i]) * RSTRIDE[i]
            x = tl.load(
                X[i] + offset[:, None] + cols[None, :] * CSTRIDE[i], (rows[:, None] < ROWS[i]) & (cols[None, :] < N), other=0
            ).to(tl.float32)
            w = tl.load(W[i] + cols, cols < N, other=0).to(tl.float32)
            var = tl.sum(x * x, 1) / N
            inv = 1 / tl.sqrt(var + EPS)
            if S0 is not None:
                tl.store(STATS[i] + rows, inv, rows < ROWS[i])
            y = (x * inv[:, None]) * w[None, :]
            tl.store(Y[i] + rows[:, None] * N + cols[None, :], y, (rows[:, None] < ROWS[i]) & (cols[None, :] < N))
            if MODE != "none" and MODE != "exp" and i < 2:
                # Recurrent preactivations and log features share FP32 arithmetic.
                normalized = y
                if MODE == "1+elu":
                    positive = normalized >= 0
                    mapped = tl.where(positive, libdevice.log1p(tl.where(positive, normalized, 0.0)), normalized)
                elif MODE == "relu":
                    mapped = tl.where(normalized > 0, libdevice.log(tl.where(normalized > 0, normalized, 1.0)), -float('inf'))
                    mapped = tl.where((normalized == normalized) & (tl.abs(normalized) != float('inf')), mapped, float('nan'))
                else:
                    mapped = normalized
                tl.store(LOGS[i] + rows[:, None] * N + cols[None, :], mapped, (rows[:, None] < ROWS[i]) & (cols[None, :] < N))
        start += blocks


def grouped_norms(
    xs: Sequence[torch.Tensor],
    mods: Sequence[nn.Module],
    log_mode: str | None = None,
) -> tuple[torch.Tensor, ...] | tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    if log_mode not in (None, "1+elu", "relu", "exp"):
        raise ValueError("unsupported decode log feature")
    n = xs[0].shape[-1]
    dtype = xs[0].dtype
    eligible = not (
        len(xs) != 4
        or len(mods) != 4
        or n <= 0
        or dtype not in (torch.bfloat16, torch.float32)
        or n * xs[0].element_size() > 65536
        or not all(x.is_cuda and x.dtype == dtype and x.shape[-1] == n for x in xs)
        or not is_hopper_device(xs[0].device)
    )
    weights = []
    if eligible:
        for module in mods:
            attributes = vars(module)
            if (
                type(module) is not RMSNorm
                or attributes.get('_forward_hooks')
                or attributes.get('_forward_pre_hooks')
                or attributes.get('_backward_hooks')
                or attributes.get('_backward_pre_hooks')
                or 'forward' in attributes
                or 'parametrizations' in attributes['_modules']
            ):
                eligible = False
                break
            weight = attributes['_parameters']['weight']
            if weight is None or attributes['_parameters']['bias'] is not None:
                eligible = False
                break
            if not weights:
                eps = attributes['eps']
            if attributes['eps'] != eps:
                eligible = False
                break
            weights.append(weight)
    if not eligible:
        out = tuple(
            m(x.float() if log_mode is not None and i < 2 and isinstance(m, (LayerNorm, RMSNorm)) else x)
            for i, (x, m) in enumerate(zip(xs, mods))
        )
        if log_mode is None:
            return out
        from fla.modules.activations import LOG_ACT2FN

        return out, tuple(LOG_ACT2FN[log_mode](x) for x in out[:2])
    needs_grad = torch.is_grad_enabled() and any(x.requires_grad for x in (*xs, *weights))
    if needs_grad:
        # Distinct views let compiled autograd accumulate repeated input slots
        # independently without copying packed projection storage.
        inputs = tuple(x.view_as(x) for x in (*xs, *weights))
        values = _GroupedNorm.apply(eps, log_mode, len(xs), *inputs)
        return values if log_mode is None else (values[: len(xs)], values[len(xs) :])
    out, logs, _ = _grouped_norm_forward(xs, weights, eps, log_mode, save_stats=False)
    return out if log_mode is None else (out, logs)


def _grouped_norm_forward(xs, weights, eps, log_mode, *, save_stats):
    n = xs[0].shape[-1]
    sources = []
    inner = []
    batch_stride = []
    row_stride = []
    col_stride = []
    for x in xs:
        shape, strides = x.shape, x.stride()
        ndim = len(shape)
        expected = strides[-2] * shape[-2] if ndim >= 2 else 0
        compatible = True
        for axis in range(ndim - 3, 0, -1):
            if shape[axis] > 1 and strides[axis] != expected:
                compatible = False
            expected *= shape[axis]
        if not compatible:
            x = x.contiguous()
            strides = x.stride()
        sources.append(x)
        rows = x.numel() // n
        inner.append(max(1, rows // shape[0]) if ndim >= 3 and shape[0] else max(rows, 1))
        batch_stride.append(strides[0] if ndim >= 3 else 0)
        row_stride.append(strides[-2] if ndim >= 2 else 0)
        col_stride.append(strides[-1])
    xs = tuple(sources)
    out = tuple(
        torch.empty(x.shape, device=x.device, dtype=torch.float32 if log_mode is not None and i < 2 else x.dtype)
        for i, x in enumerate(xs)
    )
    rows = tuple(x.numel() // n for x in xs)
    # EXP's FP32 log feature is the normalized preactivation itself. Distinct
    # views keep the two output cotangents separate for compiled autograd.
    logs = (
        tuple(y.view_as(y) for y in out[:2])
        if log_mode == "exp"
        else (
            tuple(torch.empty(x.shape, device=x.device, dtype=torch.float32) for x in xs[:2])
            if log_mode is not None
            else out[:2]
        )
    )
    stats = tuple(torch.empty(r, device=x.device, dtype=torch.float32) for x, r in zip(xs, rows)) if save_stats else None
    if max(rows) == 0:
        return out, logs, stats
    # Concatenate the groups' row ranges: unequal head counts launch no empty rows.
    metadata = (
        log_mode or "none",
        rows,
        tuple(inner),
        tuple(batch_stride),
        tuple(row_stride),
        tuple(col_stride),
        n,
        eps,
        triton.next_power_of_2(n),
        1,
    )
    # Small FP32 rows need no cross-warp reduction scratch. Extra warps
    # introduce duplicate shared-memory writes in the generated reduction.
    warps = 1 if xs[0].dtype == torch.float32 and n <= 128 else 4
    grouped_norm_kernel[(sum(rows),)](
        *xs,
        *weights,
        *out,
        *logs,
        *(stats if stats is not None else (None,) * 4),
        *metadata,
        num_warps=warps,
    )
    return out, logs, stats


@triton.jit(do_not_specialize=["N"])
def _grouped_log_feature_grad_kernel(Y, DL, DY, OUT, N, MODE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(Y + i, i < N, other=0).to(tl.float32)
    dl = tl.load(DL + i, i < N, other=0).to(tl.float32)
    if MODE == "1+elu":
        denominator = tl.where(y >= 0, 1.0 + y, 1.0)
        dl = tl.div_rn(dl, denominator)
    elif MODE == "relu":
        positive = (y > 0) & (tl.abs(y) != float('inf'))
        dl = tl.where(positive, tl.div_rn(dl, tl.where(positive, y, 1.0)), 0.0)
    if DY is not None:
        dl += tl.load(DY + i, i < N, other=0).to(tl.float32)
    tl.store(OUT + i, dl, i < N)


class _GroupedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, eps, log_mode, count, *args):
        xs, weights = args[:count], args[count:]
        out, logs, stats = _grouped_norm_forward(xs, weights, eps, log_mode, save_stats=True)
        ctx.save_for_backward(*xs, *weights, *stats, *out[:2])
        ctx.count, ctx.log_mode, ctx.eps = count, log_mode, eps
        ctx.set_materialize_grads(False)
        return (*out, *logs) if log_mode is not None else out

    @staticmethod
    def backward(ctx, *grads):
        count = ctx.count
        saved = ctx.saved_tensors
        xs, weights, stats = (saved[i : i + count] for i in (0, count, 2 * count))
        outputs = saved[3 * count :]
        dxs, dws = [], []
        for i, (x, weight, rstd) in enumerate(zip(xs, weights, stats)):
            dy = grads[i]
            dy = dy.contiguous() if dy is not None else None
            if ctx.log_mode is not None and i < 2 and grads[count + i] is not None:
                dl = grads[count + i].contiguous()
                combined = torch.empty_like(outputs[i], dtype=torch.float32)
                if combined.numel():
                    _grouped_log_feature_grad_kernel[(triton.cdiv(combined.numel(), 1024),)](
                        outputs[i],
                        dl,
                        dy,
                        combined,
                        combined.numel(),
                        ctx.log_mode,
                        1024,
                    )
                dy = combined
            if dy is None:
                dx, dw = None, None
            elif x.numel() == 0:
                dx, dw = torch.zeros_like(x), torch.zeros_like(weight)
            else:
                width = x.shape[-1]
                dx, dw, _, _ = layer_norm_bwd(
                    dy.reshape(-1, width),
                    x.reshape(-1, width).contiguous(),
                    weight,
                    None,
                    rstd=rstd,
                    is_rms_norm=True,
                    x_dtype=x.dtype,
                    eps=ctx.eps,
                )
                dx = dx.reshape_as(x)
            dxs.append(dx)
            dws.append(dw)
        return None, None, None, *dxs, *dws
