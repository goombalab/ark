# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

# Code adapted from https://github.com/mayank31398/cute-kernels

from typing import Optional

import torch
import triton
import triton.language as tl

from fla.ops.utils.index import prepare_lens
from fla.utils import input_guard


@triton.heuristics({
    "HAS_BIASES": lambda args: args.get("biases") is not None,
    "HAS_STRIDES": lambda args: args["STRIDES"] is not None,
    "BIAS_HAS_DATA": lambda args: args.get("bias_output") is None
    or (args["N"] if args["packing_axis"] == 0 else args["M"]) > 0,
})
@triton.jit(do_not_specialize=["M", "T"])
def pack_tensors_kernel(
    Inputs, Output, WIDTHS: tl.constexpr, PADS: tl.constexpr,
    STRIDES, M, N: tl.constexpr, T,
    BLOCK: tl.constexpr, packing_axis: tl.constexpr, biases=None, bias_output=None,
    BIAS_HAS_DATA: tl.constexpr = True,
    ENCODED_BATCH_STRIDE: tl.constexpr = False,
    HAS_BIASES: tl.constexpr = False,
    HAS_STRIDES: tl.constexpr = False,
):
    """Pack padded matrices vertically or batched feature columns horizontally.

    Axis 0 inputs are matrices with strides (0, row, column); axis 1 inputs
    have (batch, token, column) strides and T tokens per batch. A None
    batch stride denotes a flattened batch/token layout. STRIDES=None
    denotes contiguous inputs without redundant stride metadata. Missing inputs
    and padding become zero. N is the input column count for axis 0; for
    axis 1, M is the flattened row count and N the packed column count.
    Each optional bias output is written once per
    padded feature, independently of the packing axis or presence of inputs.
    Bias packing requires nonempty input columns (axis 0) or rows (axis 1);
    otherwise the data-driven grid has no blocks to produce the bias output.
    """
    tl.static_assert(packing_axis == 0 or packing_axis == 1)
    tl.static_assert(BIAS_HAS_DATA,
                     "bias packing requires nonempty columns (axis 0) or rows (axis 1)")
    tl.static_assert(len(WIDTHS) == len(PADS))
    pid = tl.program_id(0)
    offset = 0
    block_start = 0
    for i in tl.static_range(len(WIDTHS)):
        tl.static_assert(PADS[i] >= WIDTHS[i] and WIDTHS[i] >= 0)
        size = PADS[i] * N if packing_axis == 0 else tl.cast(M, tl.int64) * PADS[i]
        blocks = tl.cdiv(size, BLOCK)
        if pid >= block_start and pid < block_start + blocks:
            pos = (pid - block_start).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            inner = N if packing_axis == 0 else PADS[i]
            row, col = pos // inner, pos % inner
            if packing_axis == 0:
                address = row * STRIDES[i][1] + col * STRIDES[i][2] if HAS_STRIDES else pos
                valid = pos < WIDTHS[i] * N
                destination = offset * N + pos
                output_mask = pos < size
            else:
                if not HAS_STRIDES:
                    address = row * WIDTHS[i] + col
                elif STRIDES[i][0] is None:
                    address = row * STRIDES[i][1] + col * STRIDES[i][2]
                else:
                    batch_stride = STRIDES[i][0] >> 4 if ENCODED_BATCH_STRIDE else STRIDES[i][0]
                    address = row // T * batch_stride + row % T * STRIDES[i][1] + col * STRIDES[i][2]
                valid = (row < M) & (col < WIDTHS[i])
                destination = row * N + offset + col
                output_mask = row < M
            if Inputs[i] is None:
                value = tl.full((BLOCK,), 0, tl.float32)
            else:
                value = tl.load(Inputs[i] + address, valid, other=0)
            tl.store(Output + destination, value.to(Output.dtype.element_ty), output_mask)
            if bias_output is not None:
                feature = row if packing_axis == 0 else col
                owner = col == 0 if packing_axis == 0 else row == 0
                if not HAS_BIASES or biases[i] is None:
                    bias = tl.full((BLOCK,), 0, tl.float32)
                else:
                    bias = tl.load(biases[i] + feature, (feature < WIDTHS[i]) & owner, other=0)
                tl.store(bias_output + offset + feature, bias.to(bias_output.dtype.element_ty),
                         (feature < PADS[i]) & owner)
        offset += PADS[i]
        block_start += blocks


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps)
        for num_warps in [4, 8, 16, 32]
    ],
    key=['D', 'PADDING_SIDE', 'PACK']
)
@triton.jit
def packunpack_sequence_kernel(
    x,
    y,
    cu_seqlens,
    S,
    D,
    BD: tl.constexpr,
    PADDING_SIDE: tl.constexpr,
    PACK: tl.constexpr,
):
    i_d, i_s, i_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    bos, eos = tl.load(cu_seqlens + i_b), tl.load(cu_seqlens + i_b + 1)

    T = eos - bos
    if PADDING_SIDE == 'left':
        NP = S - T
        if i_s < NP:
            return
        i_t = bos + (i_s - NP)
    else:
        if i_s >= T:
            return
        i_t = bos + i_s

    o_d = i_d * BD + tl.arange(0, BD)
    mask = o_d < D

    if PACK:
        b_x = tl.load(x + (i_b * S + i_s) * D + o_d, mask=mask)
        tl.store(y + i_t * D + o_d, b_x, mask=mask)
    else:
        b_x = tl.load(x + i_t * D + o_d, mask=mask)
        tl.store(y + (i_b * S + i_s) * D + o_d, b_x, mask=mask)


def pack_sequence_fwdbwd(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    padding_side: str,
) -> torch.Tensor:
    B, S = x.shape[:2]
    D = x.numel() // (B * S)
    BD = min(triton.next_power_of_2(D), 4096)
    ND = triton.cdiv(D, BD)

    y = torch.empty(cu_seqlens[-1].item(), *x.shape[2:], device=x.device, dtype=x.dtype)
    packunpack_sequence_kernel[ND, S, B](
        x=x,
        y=y,
        cu_seqlens=cu_seqlens,
        S=S,
        D=D,
        BD=BD,
        PADDING_SIDE=padding_side,
        PACK=True,
    )
    return y


def unpack_sequence_fwdbwd(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    padding_side: str,
    desired_shape: torch.Size,
) -> torch.Tensor:
    if desired_shape is None:
        desired_shape = (len(cu_seqlens) - 1, prepare_lens(cu_seqlens).max().item(), *x.shape[1:])
    y = torch.zeros(desired_shape, device=x.device, dtype=x.dtype)
    B, S = y.shape[:2]
    D = y.numel() // (B * S)
    BD = min(triton.next_power_of_2(D), 4096)
    ND = triton.cdiv(D, BD)

    packunpack_sequence_kernel[ND, S, B](
        x=x,
        y=y,
        cu_seqlens=cu_seqlens,
        S=S,
        D=D,
        BD=BD,
        PADDING_SIDE=padding_side,
        PACK=False,
    )
    return y


class PackSequenceFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        padding_side: str,
    ) -> torch.Tensor:
        assert padding_side in ['left', 'right']
        assert x.ndim >= 2

        ctx.cu_seqlens = cu_seqlens
        ctx.padding_side = padding_side
        ctx.desired_shape = x.shape

        y = pack_sequence_fwdbwd(
            x=x,
            cu_seqlens=cu_seqlens,
            padding_side=padding_side,
        )
        return y

    @staticmethod
    @input_guard
    def backward(ctx, dy: torch.Tensor) -> tuple[torch.Tensor | None]:
        dx = unpack_sequence_fwdbwd(
            x=dy,
            cu_seqlens=ctx.cu_seqlens,
            padding_side=ctx.padding_side,
            desired_shape=ctx.desired_shape,
        )
        return dx, *[None] * 10


class UnpackSequenceFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        padding_side: str,
        desired_shape: Optional[torch.Size] = None,
    ) -> torch.Tensor:
        assert padding_side in ['left', 'right']
        assert x.ndim >= 2
        if desired_shape is not None:
            assert desired_shape[0] == cu_seqlens.shape[0] - 1
            assert desired_shape[2:] == x.shape[1:]

        ctx.cu_seqlens = cu_seqlens
        ctx.padding_side = padding_side

        y = unpack_sequence_fwdbwd(
            x=x,
            cu_seqlens=cu_seqlens,
            padding_side=padding_side,
            desired_shape=desired_shape,
        )
        return y

    @staticmethod
    @input_guard
    def backward(ctx, dy: torch.Tensor) -> tuple[torch.Tensor | None]:
        dx = pack_sequence_fwdbwd(
            x=dy,
            cu_seqlens=ctx.cu_seqlens,
            padding_side=ctx.padding_side,
        )
        return dx, None, None, None


def pack_sequence(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    padding_side: str = 'left'
) -> torch.Tensor:
    return PackSequenceFunction.apply(
        x,
        cu_seqlens,
        padding_side,
    )


def unpack_sequence(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    padding_side: str = 'left',
    desired_shape: Optional[torch.Size] = None,
) -> torch.Tensor:
    return UnpackSequenceFunction.apply(
        x,
        cu_seqlens,
        padding_side,
        desired_shape,
    )
