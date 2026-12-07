# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Tri Dao, Yu Zhang, Songlin Yang.

"""Shared scaled log-sigmoid decay kernels and dispatch."""

from typing import NamedTuple

import torch
from torch._subclasses.fake_tensor import is_fake
import triton
import triton.language as tl
from triton.language.extra import libdevice

from fla.ops.utils import eager_cuda_launchers
from fla.ops.utils.op import logsigmoid_triton, scaled_logsigmoid_grad_tile
from fla.utils import is_hopper_device


@triton.jit
def _decode_logsigmoid_kernel(
    X,
    Y,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    SR: tl.constexpr,
    SC: tl.constexpr,
    DIV: tl.constexpr,
    BLOCK: tl.constexpr,
    ROUND: tl.constexpr = False,
    CLAMP: tl.constexpr = None,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    offset = (i.to(tl.int64) // WIDTH) * SR + (i.to(tl.int64) % WIDTH) * SC
    x = tl.load(X + offset, i < N, other=0).to(tl.float32)
    y = logsigmoid_triton(x)
    if ROUND:
        y = y.to(X.dtype.element_ty).to(tl.float32)
    y = y / DIV
    if ROUND:
        y = y.to(Y.dtype.element_ty).to(tl.float32)
    if ROUND:
        # BF16 supports subnormals. The normal FP32 libdevice path flushes
        # exp(-x) below the FP32 normal range; retain the original BF16
        # activation and division rounding for these rare positive tails.
        if tl.sum(((i < N) & (x > 80.0)).to(tl.int32), 0) > 0:
            tiny = -libdevice.exp(-tl.maximum(x, 80.0).to(tl.float64))
            first = tiny.to(tl.float32).to(Y.dtype.element_ty).to(tl.float64)
            scaled = (first / DIV).to(tl.float32).to(Y.dtype.element_ty).to(tl.float32)
            y = tl.where(x > 80.0, scaled, y)
    if CLAMP is not None:
        minimum = tl.full((), CLAMP, tl.float32).to(Y.dtype.element_ty).to(tl.float32)
        y = tl.maximum(y.to(tl.float64), minimum.to(tl.float64)).to(tl.float32) if ROUND else tl.maximum(y, minimum)
    if CLAMP is not None:
        y = tl.where(x != x, float("nan"), y)
    tl.store(Y + i, y, i < N)


def _decode_logsigmoid(
    raw: torch.Tensor,
    div: float,
    storage_rounding: bool = False,
    clamp_min: float | None = None,
) -> torch.Tensor:
    out = torch.empty(raw.shape, device=raw.device, dtype=raw.dtype if storage_rounding else torch.float32)
    if raw.numel() == 0:
        return out
    matrix = raw.reshape(-1, raw.shape[-1])
    # The BF16 output policy benefits from more elements per CTA; the core
    # dataflow is shared, without a model-shape dispatch or extra kernel.
    block = 512 if storage_rounding else 128
    _decode_logsigmoid_kernel[(triton.cdiv(raw.numel(), block),)](
        matrix, out, raw.numel(), matrix.shape[-1], *matrix.stride(), div, block, ROUND=storage_rounding, CLAMP=clamp_min
    )
    return out


@triton.jit
def _decay_offset(index, SHAPE, STRIDES):
    if STRIDES is None:
        return index
    else:
        offset = tl.full(index.shape, 0, tl.int64)
        for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
            extent = SHAPE[dim] >> 4
            offset += (index % extent) * (STRIDES[dim] >> 4)
            index = index // extent
        return offset


def _decay_metadata(values):
    # Triton specializes tuple elements even when the tuple is marked dynamic.
    # Give each runtime integer the same low nibble to suppress alignment keys.
    return tuple((value << 4) | 3 for value in values)


@triton.jit(do_not_specialize=["N", "SHAPE", "X_STRIDES"])
def log_sigmoid_decay_kernel(X, Y, N, DIV: tl.constexpr, BLOCK: tl.constexpr,
                             STORAGE_ROUNDING: tl.constexpr, CLAMP: tl.constexpr,
                             SHAPE, X_STRIDES):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + _decay_offset(i, SHAPE, X_STRIDES), i < N, other=0).to(tl.float32)
    y = logsigmoid_triton(x)
    if STORAGE_ROUNDING:
        y = y.to(X.dtype.element_ty).to(tl.float32)
    y = tl.div_rn(y, DIV).to(Y.dtype.element_ty).to(tl.float32)
    if CLAMP is not None:
        minimum = tl.full((), CLAMP, tl.float32).to(Y.dtype.element_ty).to(tl.float32)
        y = tl.maximum(y, minimum, propagate_nan=tl.PropagateNan.ALL)
    tl.store(Y + i, y, i < N)


def _log_sigmoid_decay_forward(x, div, storage_rounding, clamp_min=None):
    contiguous = x.is_contiguous()
    if not contiguous and (torch.compiler.is_compiling() or (type(x) is not torch.Tensor and is_fake(x))):
        return _log_sigmoid_decay_forward_op(x, div, storage_rounding, clamp_min)
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype if storage_rounding else torch.float32)
    if x.numel():
        log_sigmoid_decay_kernel[(triton.cdiv(x.numel(), 256),)](
            x, y, x.numel(), div, 256, storage_rounding, clamp_min,
            None if contiguous else _decay_metadata(x.shape), None if contiguous else _decay_metadata(x.stride()),
            enable_fp_fusion=False, enable_reflect_ftz=False,
        )
    return y


@torch.library.custom_op("fla::log_sigmoid_decay_forward", mutates_args=())
def _log_sigmoid_decay_forward_op(
    x: torch.Tensor, div: float, storage_rounding: bool, clamp_min: float | None,
) -> torch.Tensor:
    # Inductor's user-defined Triton launch accepts scalar runtime arguments.
    # Resolve the strided layout in the shared launcher at execution time.
    return _log_sigmoid_decay_forward(x, div, storage_rounding, clamp_min)


@_log_sigmoid_decay_forward_op.register_fake
def _log_sigmoid_decay_forward_op_fake(x, div, storage_rounding, clamp_min):
    return x.new_empty(x.shape, dtype=x.dtype if storage_rounding else torch.float32)


@torch.library.custom_op("fla::decay_parameter_sum", mutates_args=())
def _decay_parameter_sum(value: torch.Tensor, shape: list[int]) -> torch.Tensor:
    # Keep the native reduction boundary: fusing the rate multiplication into
    # this sum changes Mamba2 parameter gradients beyond the precision budget.
    result = value.sum_to_size(shape)
    return result.clone() if tuple(shape) == tuple(value.shape) else result


@_decay_parameter_sum.register_fake
def _decay_parameter_sum_fake(value, shape):
    return value.new_empty(shape)


def _decay_sum_setup(ctx, inputs, output):
    ctx.shape = inputs[0].shape


def _decay_sum_backward(ctx, gradient):
    return gradient.expand(ctx.shape), None


_decay_parameter_sum.register_autograd(_decay_sum_backward, setup_context=_decay_sum_setup)


class _Decay(torch.autograd.Function):
    @staticmethod
    @eager_cuda_launchers.autograd_forward(attributes=("clamp_min", "div", "storage_rounding"), materialize=False)
    def forward(ctx, x, div, storage_rounding, clamp_min, prefix, a_log, dt_bias):
        ctx.save_for_backward(x, a_log, dt_bias)
        ctx.clamp_min = clamp_min
        ctx.div = div
        ctx.storage_rounding = storage_rounding
        ctx.set_materialize_grads(False)
        if a_log is not None:
            return a_log.float().exp() * (-torch.nn.functional.softplus(x.float() + dt_bias)) / div
        if prefix:
            from fla.ops.utils.cumsum import chunk_global_cumsum_scalar_kernel
            operand = x.contiguous()
            b, t, h = operand.shape
            decay = torch.empty_like(operand, dtype=torch.float32)
            cumulative = torch.empty_like(decay)
            if operand.numel():
                chunk_global_cumsum_scalar_kernel[(b * h,)](
                    operand, cumulative, None, None, t, B=b, H=h, BT=256,
                    REVERSE=False, HEAD_FIRST=False, DECAY=decay, DECAY_NORMALIZER=div,
                    DECAY_GRAD_X=None, DECAY_GRAD_DIRECT=None, DECAY_GRAD_NORMALIZER=None,
                    num_warps=8, num_stages=2,
                    enable_fp_fusion=False, enable_reflect_ftz=False,
                )
            return decay, cumulative
        return _log_sigmoid_decay_forward(x, div, storage_rounding, clamp_min)

    @staticmethod
    def backward(ctx, dy, d_prefix=None):
        x, a_log, dt_bias = ctx.saved_tensors
        if d_prefix is not None and a_log is None and not torch.is_grad_enabled():
            from fla.ops.utils.cumsum import chunk_global_cumsum_scalar_kernel
            b, t, h = x.shape
            dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
            if x.numel():
                chunk_global_cumsum_scalar_kernel[(b * h,)](
                    d_prefix.contiguous(), dx, None, None, t, B=b, H=h, BT=256,
                    REVERSE=True, HEAD_FIRST=False, DECAY_GRAD_X=x.contiguous(),
                    DECAY=None, DECAY_NORMALIZER=None,
                    DECAY_GRAD_DIRECT=dy.contiguous() if dy is not None else None,
                    DECAY_GRAD_NORMALIZER=ctx.div, num_warps=8, num_stages=2,
                    enable_fp_fusion=False, enable_reflect_ftz=False,
                )
            return dx, None, None, None, None, None, None
        if d_prefix is not None:
            from fla.ops.utils.cumsum import chunk_global_cumsum_autograd
            contribution = chunk_global_cumsum_autograd(d_prefix, reverse=True)
            dy = contribution if dy is None else dy + contribution
        if dy is None:
            return (None,) * 7
        if a_log is not None:
            offset = x.float() + dt_bias
            rate = a_log.float().exp()
            scaled = dy / ctx.div
            grad_offset = None
            if ctx.needs_input_grad[0] or ctx.needs_input_grad[6]:
                grad_offset = torch.ops.aten.softplus_backward.default(-(scaled * rate), offset, 1, 20)
            grad_rate = (_decay_parameter_sum(
                scaled * (-torch.nn.functional.softplus(offset)), list(a_log.shape),
            ) * rate).to(a_log.dtype) if ctx.needs_input_grad[5] else None
            grad_bias = _decay_parameter_sum(grad_offset, list(dt_bias.shape)).to(dt_bias.dtype) if ctx.needs_input_grad[6] else None
            return (grad_offset.to(x.dtype) if ctx.needs_input_grad[0] else None,
                    None, None, None, None, grad_rate, grad_bias)
        if torch.is_grad_enabled():
            # Preserve the existing higher-order autograd contract when the
            # caller explicitly requests a differentiable backward graph.
            if ctx.clamp_min is not None:
                unclamped = _log_sigmoid_decay_forward(x, ctx.div, ctx.storage_rounding)
                dy = torch.where(unclamped >= ctx.clamp_min, dy, 0.)
            scaled_grad = dy / ctx.div
            if ctx.storage_rounding:
                scaled_grad = scaled_grad.to(x.dtype)
            return (scaled_grad * torch.sigmoid(-x.float())).to(x.dtype), None, None, None, None, None, None
        dx = _log_sigmoid_decay_backward(x, dy, ctx.div, ctx.storage_rounding, ctx.clamp_min)
        return dx, None, None, None, None, None, None


def _log_sigmoid_decay_backward(x, dy, div, storage_rounding, clamp_min):
    x_contiguous, dy_contiguous = x.is_contiguous(), dy.is_contiguous()
    contiguous = x_contiguous and dy_contiguous
    if not contiguous and (torch.compiler.is_compiling() or (type(x) is not torch.Tensor and is_fake(x))):
        return _log_sigmoid_decay_backward_op(x, dy, div, storage_rounding, clamp_min)
    dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if x.numel():
        log_sigmoid_decay_bwd_kernel[(triton.cdiv(x.numel(), 256),)](
            x, dy, dx, x.numel(), div, 256, storage_rounding, clamp_min,
            None if contiguous else _decay_metadata(x.shape),
            None if x_contiguous else _decay_metadata(x.stride()),
            None if dy_contiguous else _decay_metadata(dy.stride()),
            enable_fp_fusion=False, enable_reflect_ftz=False,
        )
    return dx


@torch.library.custom_op("fla::log_sigmoid_decay_backward", mutates_args=())
def _log_sigmoid_decay_backward_op(
    x: torch.Tensor, dy: torch.Tensor, div: float, storage_rounding: bool, clamp_min: float | None,
) -> torch.Tensor:
    return _log_sigmoid_decay_backward(x, dy, div, storage_rounding, clamp_min)


@_log_sigmoid_decay_backward_op.register_fake
def _log_sigmoid_decay_backward_op_fake(x, dy, div, storage_rounding, clamp_min):
    return x.new_empty(x.shape)


@triton.jit(do_not_specialize=["N", "SHAPE", "X_STRIDES", "DY_STRIDES"])
def log_sigmoid_decay_bwd_kernel(X, DY, DX, N, DIV: tl.constexpr, BLOCK: tl.constexpr,
                                 STORAGE_ROUNDING: tl.constexpr, CLAMP: tl.constexpr,
                                 SHAPE, X_STRIDES, DY_STRIDES):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + _decay_offset(i, SHAPE, X_STRIDES), i < N, other=0).to(tl.float32)
    dy = tl.load(DY + _decay_offset(i, SHAPE, DY_STRIDES), i < N, other=0).to(tl.float32)
    if CLAMP is not None:
        y = logsigmoid_triton(x)
        if STORAGE_ROUNDING:
            y = y.to(X.dtype.element_ty).to(tl.float32)
        y = tl.div_rn(y, DIV)
        if STORAGE_ROUNDING:
            y = y.to(X.dtype.element_ty).to(tl.float32)
            minimum = tl.full((), CLAMP, tl.float32).to(X.dtype.element_ty).to(tl.float32)
        else:
            minimum = tl.full((), CLAMP, tl.float32)
        dy = tl.where(y >= minimum, dy, 0.)
    dx = scaled_logsigmoid_grad_tile(x, dy, DIV, X.dtype.element_ty if STORAGE_ROUNDING else None)
    tl.store(DX + i, dx, i < N)


def scaled_log_sigmoid(
    x: torch.Tensor,
    div: float,
    *,
    is_decode: bool = False,
    storage_rounding: bool = False,
    clamp_min: float | None = None,
) -> torch.Tensor:
    """Compute scaled log-sigmoid with optional clamping.

    By default, compute and return FP32 decay with differentiable backward.
    ``storage_rounding`` preserves the input-dtype activation and division
    boundaries used by GLA, including their autograd behavior. ``is_decode``
    allows the existing Hopper BF16 inference kernel; it never disables grads.
    A one-token prefill must leave ``is_decode`` false.
    """
    if (
        is_decode
        and not torch.is_grad_enabled()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim >= 3
        and x.shape[1] == 1
        and div > 0
        and is_hopper_device(x.device)
    ):
        return _decode_logsigmoid(x, div, storage_rounding=storage_rounding, clamp_min=clamp_min)
    return _Decay.apply(x, div, storage_rounding, clamp_min, False, None, None)


def log_decay(
    logits: torch.Tensor,
    normalizer: float,
    *,
    decay_type: str = "default",
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    is_decode: bool = False,
) -> torch.Tensor:
    """Produce FP32 log decay from logits and explicit decay parameters.

    Mamba2 uses its learned time-step bias and log rate. Ordinary decay uses
    scaled log-sigmoid. Both preserve the input/parameter autograd graph.
    """
    if decay_type == "default":
        return scaled_log_sigmoid(logits, normalizer, is_decode=is_decode)
    if decay_type != "Mamba2":
        raise ValueError(f"unknown decay type: {decay_type!r}")
    if a_log is None or dt_bias is None:
        raise ValueError("Mamba2 decay requires a_log and dt_bias")
    return _Decay.apply(logits, normalizer, False, None, False, a_log, dt_bias)


class DecayPrefix(NamedTuple):
    log_decay: torch.Tensor
    prefix: torch.Tensor


def log_decay_prefix(logits, normalizer, *, decay_type="default", a_log=None, dt_bias=None):
    """Produce completed log decay and its time prefix with shared decay math."""
    if decay_type == "default":
        return DecayPrefix(*_Decay.apply(logits, normalizer, False, None, True, None, None))
    from fla.ops.utils.cumsum import chunk_global_cumsum_autograd
    decay = log_decay(logits, normalizer, decay_type=decay_type, a_log=a_log, dt_bias=dt_bias)
    return DecayPrefix(decay, chunk_global_cumsum_autograd(decay))
