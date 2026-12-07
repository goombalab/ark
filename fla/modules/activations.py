# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Tri Dao, Yu Zhang, Songlin Yang.

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from fla.ops.utils.op import exp, log, logsigmoid_triton
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard, is_amd

try:
    from torch.distributed.tensor import DTensor
except (ImportError, AttributeError):
    DTensor = None

NUM_WARPS_AUTOTUNE = [1, 2, 4, 8, 16] if is_amd else [1, 2, 4, 8, 16, 32]


def _get_stride(x: torch.Tensor) -> int:
    """Get row stride for a logical 2D view (num_rows, D)."""
    if x.ndim < 2:
        return 0
    return x.stride(-2)


def _is_inner_contiguous(x: torch.Tensor) -> bool:
    """Check if tensor can be indexed as (row, col) with last dim contiguous."""
    ndim = x.ndim
    if ndim < 2:
        return True
    if x.stride(-1) != 1:
        return False
    if ndim == 2:
        return True
    if ndim == 3:
        return x.stride(0) == x.stride(-2) * x.shape[-2]
    if ndim == 4:
        if x.stride(1) != x.stride(-2) * x.shape[-2]:
            return False
        return x.stride(0) == x.stride(1) * x.shape[1]
    expected = x.stride(-2) * x.shape[-2]
    for d in range(ndim - 3, -1, -1):
        if x.stride(d) != expected:
            return False
        expected *= x.shape[d]
    return True


def _ensure_inner_contiguous(x: torch.Tensor) -> torch.Tensor:
    if _is_inner_contiguous(x):
        return x
    return x.contiguous()


def _alloc_output(x: torch.Tensor, contiguous: bool = False) -> torch.Tensor:
    if contiguous:
        return x.new_empty(x.shape)
    return torch.empty_like(x)


@triton.autotune(
    configs=[
        triton.Config({'B': bs}, num_warps=num_warps)
        for bs in [512, 1024, 2048, 4096, 8192]
        for num_warps in NUM_WARPS_AUTOTUNE
    ],
    key=['D']
)
@triton.jit(do_not_specialize=['T'])
def sigmoid_fwd_kernel(
    x, y,
    T,
    B: tl.constexpr,
    D: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    mask = offs < T
    x_val = tl.load(x + offs, mask=mask, other=0.).to(tl.float32)
    y_val = 1.0 / (1.0 + exp(-x_val))
    tl.store(y + offs, y_val.to(y.dtype.element_ty), mask=mask)


@triton.autotune(
    configs=[
        triton.Config({'B': bs}, num_warps=num_warps)
        for bs in [512, 1024, 2048, 4096, 8192]
        for num_warps in NUM_WARPS_AUTOTUNE
    ],
    key=['D']
)
@triton.jit(do_not_specialize=['T'])
def sigmoid_bwd_kernel(
    x, dy, dx,
    T,
    B: tl.constexpr,
    D: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    mask = offs < T
    x_val = tl.load(x + offs, mask=mask, other=0.).to(tl.float32)
    g_val = tl.load(dy + offs, mask=mask, other=0.).to(tl.float32)
    s = 1.0 / (1.0 + exp(-x_val))
    dx_val = g_val * s * (1.0 - s)
    tl.store(dx + offs, dx_val.to(dx.dtype.element_ty), mask=mask)


def sigmoid_fwd(x: torch.Tensor) -> torch.Tensor:
    T, D = x.numel(), x.shape[-1]
    y = torch.empty_like(x)
    sigmoid_fwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](x, y, T=T, D=D)
    return y


def sigmoid_bwd(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    T, D = x.numel(), x.shape[-1]
    dx = torch.empty_like(x)
    sigmoid_bwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](x, dy, dx, T=T, D=D)
    return dx


class SigmoidFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return sigmoid_fwd(x)

    @staticmethod
    def backward(ctx, dout):
        x, = ctx.saved_tensors
        return sigmoid_bwd(x, dout)


sigmoid = SigmoidFunction.apply


# Keep Triton's guarded size-divisibility specialization so aligned inputs
# use vectorized memory accesses; partial tiles still use the explicit mask.
@triton.jit
def logsigmoid_fwd_kernel(
    x,
    y,
    temperature: tl.constexpr,
    T,
    B: tl.constexpr
):
    i = tl.program_id(0)
    o_i = i * B + tl.arange(0, B)
    m_i = o_i < T

    b_x = tl.load(x + o_i, mask=m_i, other=0.).to(tl.float32)
    b_y = logsigmoid_triton(b_x) / temperature
    tl.store(y + o_i, b_y.to(y.dtype.element_ty), mask=m_i)


@triton.jit
def logsigmoid_bwd_kernel(
    x,
    dx,
    dy,
    temperature: tl.constexpr,
    T,
    B: tl.constexpr
):
    i = tl.program_id(0)
    o_i = i * B + tl.arange(0, B)
    m_i = o_i < T

    b_x = tl.load(x + o_i, mask=m_i, other=0.).to(tl.float32)
    b_dy = tl.load(dy + o_i, mask=m_i, other=0.).to(tl.float32)
    # Avoid cancellation in 1 - sigmoid(x) for positive inputs.
    e = libdevice.exp(-tl.abs(b_x))
    # The denominator is in [1, 2]. Correct reciprocal rounding with the
    # multiplication residual instead of the general division slow path.
    denominator = 1.0 + e
    reciprocal = 1.0 / denominator
    small = e * reciprocal
    small = tl.fma(tl.fma(-small, denominator, e), reciprocal, small)
    slope = tl.where(b_x >= 0, small, 1.0 - small)
    b_dx = b_dy * (slope / temperature)
    tl.store(dx + o_i, b_dx.to(dx.dtype.element_ty), mask=m_i)


def logsigmoid_fwd(x: torch.Tensor, temperature: float = 1.) -> torch.Tensor:
    T = x.numel()
    block, warps = (512, 8) if T <= 1048576 else (1024, 4)
    y = torch.empty_like(x)
    logsigmoid_fwd_kernel[(triton.cdiv(T, block),)](
        x=x,
        y=y,
        temperature=temperature,
        T=T,
        B=block,
        num_warps=warps,
        enable_reflect_ftz=False,
    )
    return y


def logsigmoid_bwd(x: torch.Tensor, dy: torch.Tensor, temperature: float = 1.) -> torch.Tensor:
    T = x.numel()
    if T <= 262144:
        block, warps = 512, 8
    elif T <= 1048576:
        block, warps = 1024, 16
    else:
        block, warps = 512, 4
    dx = torch.empty_like(x)
    logsigmoid_bwd_kernel[(triton.cdiv(T, block),)](
        x=x,
        dx=dx,
        dy=dy,
        temperature=temperature,
        T=T,
        B=block,
        num_warps=warps,
        enable_reflect_ftz=False,
    )
    return dx


class LogSigmoidFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(ctx, x, temperature):
        ctx.save_for_backward(x,)
        ctx.temperature = temperature
        return logsigmoid_fwd(x, temperature)

    @staticmethod
    @input_guard
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        return logsigmoid_bwd(x, dy, ctx.temperature), None


def logsigmoid(x: torch.Tensor, temperature: float = 1.) -> torch.Tensor:
    return LogSigmoidFunction.apply(x, temperature)


@triton.autotune(
    configs=[
        triton.Config({'B': bs}, num_warps=num_warps)
        for bs in [512, 1024, 2048, 4096, 8192]
        for num_warps in NUM_WARPS_AUTOTUNE
    ],
    key=['D']
)
@triton.jit(do_not_specialize=['T'])
def swish_fwd_kernel(
    x, y,
    T,
    B: tl.constexpr,
    D: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    mask = offs < T
    x_val = tl.load(x + offs, mask=mask, other=0.).to(tl.float32)
    s = 1.0 / (1.0 + exp(-x_val))
    y_val = x_val * s
    tl.store(y + offs, y_val.to(y.dtype.element_ty), mask=mask)


@triton.autotune(
    configs=[
        triton.Config({'B': bs}, num_warps=num_warps)
        for bs in [512, 1024, 2048, 4096, 8192]
        for num_warps in NUM_WARPS_AUTOTUNE
    ],
    key=['D']
)
@triton.jit(do_not_specialize=['T'])
def swish_bwd_kernel(
    x, dy, dx,
    T,
    B: tl.constexpr,
    D: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    mask = offs < T
    x_val = tl.load(x + offs, mask=mask, other=0.).to(tl.float32)
    g_val = tl.load(dy + offs, mask=mask, other=0.).to(tl.float32)
    s = 1.0 / (1.0 + exp(-x_val))
    dx_val = g_val * s * (1.0 + x_val * (1.0 - s))
    tl.store(dx + offs, dx_val.to(dx.dtype.element_ty), mask=mask)


def swish_fwd(x: torch.Tensor) -> torch.Tensor:
    T, D = x.numel(), x.shape[-1]
    y = torch.empty_like(x)
    swish_fwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](x, y, T=T, D=D)
    return y


def swish_bwd(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    T, D = x.numel(), x.shape[-1]
    dx = torch.empty_like(x)
    swish_bwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](x, dy, dx, T=T, D=D)
    return dx


class SwishFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return swish_fwd(x)

    @staticmethod
    def backward(ctx, dout):
        x, = ctx.saved_tensors
        return swish_bwd(x, dout)


swish = SwishFunction.apply

# 1/sqrt(2*pi)-> 0.3989423
# 1/sqrt(2)   -> 0.70710678
# sqrt(2/pi)  -> 0.79788456


# this function is tanh approximation of gelu
# actual gelu is:
# x * 0.5 * (1.0 + torch.erf(x * 0.70710678))
@torch.compile
def bias_gelu(y, bias):
    x = bias + y
    return (x * 0.5 * (1.0 + torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x)))).to(dtype=y.dtype)


# gradient of tanh approximation of gelu
# gradient of actual gelu is:
# 0.5 * (1. + torch.erf(x * 0.70710678)) + 0.3989423 * x * torch.exp(-0.5 * x * x)
@torch.compile
def bias_gelu_bwd(g, y, bias):
    """Assume that y has shape (B, D=D) and bias has shape (D)"""
    x = bias + y
    tanh_out = torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x))
    # sqrt(2/pi) * 3 * 0.044715 -> 0.1070322243
    ff = 0.5 * x * ((1 - tanh_out * tanh_out) * (0.79788456 + 0.1070322243 * x * x)) + 0.5 * (
        1 + tanh_out
    )
    grad_y = ff * g
    return grad_y.to(dtype=y.dtype), grad_y.sum(dim=(0), dtype=bias.dtype)


class GeLUFunction(torch.autograd.Function):

    @staticmethod
    # bias is an optional argument
    def forward(ctx, input, bias):
        ctx.save_for_backward(input, bias)
        return bias_gelu(input, bias)

    @staticmethod
    def backward(ctx, grad_output):
        input, bias = ctx.saved_tensors
        tmp = bias_gelu_bwd(grad_output, input, bias)
        return tmp, tmp


bias_gelu_impl = GeLUFunction.apply


# this function is tanh approximation of gelu
# actual gelu is:
# x * 0.5 * (1.0 + torch.erf(x * 0.70710678))
@torch.compile
def gelu_fwd(x):
    return (x * 0.5 * (1.0 + torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x)))).to(dtype=x.dtype)


# gradient of tanh approximation of gelu
# gradient of actual gelu is:
# 0.5 * (1. + torch.erf(x * 0.70710678)) + 0.3989423 * x * torch.exp(-0.5 * x * x)
@torch.compile
def gelu_bwd(g, x):
    tanh_out = torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x))
    # sqrt(2/pi) * 3 * 0.044715 -> 0.1070322243
    ff = 0.5 * x * ((1 - tanh_out * tanh_out) * (0.79788456 + 0.1070322243 * x * x)) + 0.5 * (
        1 + tanh_out
    )
    return (ff * g).to(dtype=x.dtype)


class FastGeLUFunction(torch.autograd.Function):
    @staticmethod
    # bias is an optional argument
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return gelu_fwd(input)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        tmp = gelu_bwd(grad_output, input)
        return tmp


fast_gelu_impl = FastGeLUFunction.apply


@torch.compile
def relu_bwd(g, x):
    return torch.where(x >= 0, g, 0.0).to(dtype=x.dtype)


@torch.compile
def sqrelu_fwd(x):
    r = F.relu(x.float())
    return (r * r).to(dtype=x.dtype)


@torch.compile
def sqrelu_bwd(g, x):
    return (2.0 * g * F.relu(x.float())).to(dtype=x.dtype)


class SquaredReLUFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return sqrelu_fwd(input)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        return sqrelu_bwd(grad_output, input)


sqrelu = SquaredReLUFunction.apply



def one_plus_elu(x):
    """1 + ELU(x) where ELU(x) = x if x >= 0 else exp(x) - 1.

    This gives: 1 + x if x >= 0, else exp(x)
    """
    # The guarded expression has the same piecewise Jacobian without a
    # nested custom-autograd boundary. Keep working arithmetic in FP32.
    value = x.float()
    negative = torch.minimum(value, torch.zeros_like(value))
    return torch.where(value >= 0, 1.0 + value, torch.exp(negative)).to(x.dtype)


def _log_feature_work_dtype(value: torch.Tensor) -> torch.dtype:
    """Keep FP64 inputs exact and promote reduced-precision log features."""

    return torch.float64 if value.dtype == torch.float64 else torch.float32


@triton.jit(do_not_specialize=["N"])
def _one_plus_elu_log_fwd(X, Y, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    # No exponential is needed, even for the negative branch.
    positive = x >= 0
    y = tl.where(positive, libdevice.log1p(tl.where(positive, x, 0.0)), x)
    tl.store(Y + i, y, i < N)


@triton.jit(do_not_specialize=["N"])
def _one_plus_elu_log_bwd(X, DY, DX, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    dy = tl.load(DY + i, i < N, 0).to(tl.float32)
    denominator = tl.where(x >= 0, 1.0 + x, 1.0)
    jacobian = tl.where(x >= 0, tl.div_rn(1.0, denominator), 1.0)
    tl.store(DX + i, dy * jacobian, i < N)


class OnePlusELULogFeatureFunction(torch.autograd.Function):
    """Exact ``log(1 + ELU(x))`` without forming ``1 + ELU(x)``.

    The output stays in the promoted log-coordinate precision.  In particular,
    BF16/FP16 model projections are not narrowed again before the log-state
    operator consumes them.
    """

    @staticmethod
    def forward(ctx, preactivation: torch.Tensor) -> torch.Tensor:
        ctx.fused = (
            preactivation.device.type == "cuda"
            and not is_amd
            and preactivation.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not (DTensor is not None and isinstance(preactivation, DTensor))
        )
        if ctx.fused:
            # Save the original storage, not an FP32 copy plus a boolean mask.
            # Keep the original tensor connected for higher-order gradients.
            ctx.save_for_backward(preactivation)
            value = preactivation.contiguous()
            output = torch.empty_like(value, dtype=torch.float32)
            if value.numel():
                _one_plus_elu_log_fwd[(triton.cdiv(value.numel(), 1024),)](
                    value, output, value.numel(), 1024,
                )
            return output
        value = preactivation.to(_log_feature_work_dtype(preactivation))
        nonnegative = value >= 0.0
        # torch.where evaluates both value arguments.  Feed log1p only values
        # in its domain so an inactive negative branch cannot create NaN.
        log1p_input = torch.where(
            nonnegative,
            value,
            torch.zeros_like(value),
        )
        log_feature = torch.where(
            nonnegative,
            torch.log1p(log1p_input),
            value,
        )
        ctx.save_for_backward(value, nonnegative)
        return log_feature

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.fused:
            (preactivation,) = ctx.saved_tensors
            if not torch.is_grad_enabled():
                value = preactivation.contiguous()
                grad = grad_output.contiguous()
                result = torch.empty_like(value, dtype=torch.float32)
                if value.numel():
                    _one_plus_elu_log_bwd[(triton.cdiv(value.numel(), 1024),)](
                        value, grad, result, value.numel(), 1024,
                    )
                return result
            value = preactivation.float()
            nonnegative = value >= 0.0
        else:
            value, nonnegative = ctx.saved_tensors
        denominator = torch.where(
            nonnegative,
            1.0 + value,
            torch.ones_like(value),
        )
        jacobian = torch.where(
            nonnegative,
            denominator.reciprocal(),
            torch.ones_like(value),
        )
        # Return the promoted cotangent.  Autograd owns the eventual model
        # parameter storage boundary; the log-feature VJP does not narrow it.
        return grad_output.to(value.dtype) * jacobian


def one_plus_elu_log_feature(preactivation: torch.Tensor) -> torch.Tensor:
    """Return the exact log feature for ``1 + ELU`` in promoted precision."""

    return OnePlusELULogFeatureFunction.apply(preactivation)


def exp_log_feature(preactivation: torch.Tensor) -> torch.Tensor:
    """EXP's exact log feature is its preactivation."""

    return preactivation.to(_log_feature_work_dtype(preactivation))


def relu_log_feature(preactivation: torch.Tensor) -> torch.Tensor:
    """Return ``log(ReLU(x))`` with exact structural zeros."""

    value = preactivation.to(_log_feature_work_dtype(preactivation))
    positive = value > 0.0
    safe_value = torch.where(positive, value, torch.ones_like(value))
    log_feature = torch.where(
        positive,
        torch.log(safe_value),
        torch.full((), -torch.inf, device=value.device, dtype=value.dtype),
    )
    return torch.where(
        torch.isfinite(value),
        log_feature,
        torch.full((), torch.nan, device=value.device, dtype=value.dtype),
    )


@triton.autotune(
    configs=[
        triton.Config({'B': bs}, num_warps=num_warps)
        for bs in [512, 1024, 2048, 4096, 8192]
        for num_warps in NUM_WARPS_AUTOTUNE
    ],
    key=['D', 'SIZE_CLASS', 'USE_INT64']
)
@triton.jit(do_not_specialize=["T", "SIZE_CLASS"])
def swiglu_fwd_kernel(
    x, y, z,
    T,
    D: tl.constexpr,
    stride_x_row: tl.constexpr,
    stride_y_row: tl.constexpr,
    stride_z_row: tl.constexpr,
    B: tl.constexpr,
    SIZE_CLASS,
    USE_INT64: tl.constexpr = True,
):
    pid = tl.program_id(0).to(tl.int64 if USE_INT64 else tl.int32)
    offs = pid * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    x_off = row * stride_x_row + col
    y_off = row * stride_y_row + col
    z_off = row * stride_z_row + col
    x_val = tl.load(x + x_off, mask=mask, other=0.).to(tl.float32)
    y_val = tl.load(y + y_off, mask=mask, other=0.).to(tl.float32)
    s = 1.0 / (1.0 + exp(-x_val))
    z_val = x_val * s * y_val
    tl.store(z + z_off, z_val.to(z.dtype.element_ty), mask=mask)


@triton.heuristics({
    'HAS_WEIGHT': lambda args: args['z'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'B': bs}, num_warps=num_warps)
        for bs in [512, 1024, 2048, 4096, 8192]
        for num_warps in NUM_WARPS_AUTOTUNE
    ],
    key=['D', 'SIZE_CLASS', 'USE_INT64']
)
@triton.jit(do_not_specialize=["T", "SIZE_CLASS"])
def swiglu_fwdbwd_kernel(
    x, y, g, dx, dy, z,
    T,
    D: tl.constexpr,
    stride_x_row: tl.constexpr,
    stride_y_row: tl.constexpr,
    stride_g_row: tl.constexpr,
    stride_dx_row: tl.constexpr,
    stride_dy_row: tl.constexpr,
    stride_z_row: tl.constexpr,
    B: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    SIZE_CLASS,
    USE_INT64: tl.constexpr = True,
):
    pid = tl.program_id(0).to(tl.int64 if USE_INT64 else tl.int32)
    offs = pid * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    x_off = row * stride_x_row + col
    y_off = row * stride_y_row + col
    g_off = row * stride_g_row + col
    dx_off = row * stride_dx_row + col
    dy_off = row * stride_dy_row + col
    x_val = tl.load(x + x_off, mask=mask, other=0.).to(tl.float32)
    y_val = tl.load(y + y_off, mask=mask, other=0.).to(tl.float32)
    g_val = tl.load(g + g_off, mask=mask, other=0.).to(tl.float32)

    s = 1.0 / (1.0 + exp(-x_val))
    x_s = x_val * s
    dx_val = g_val * s * (1.0 + x_val * (1.0 - s)) * y_val
    dy_val = g_val * x_s

    tl.store(dx + dx_off, dx_val.to(dx.dtype.element_ty), mask=mask)
    tl.store(dy + dy_off, dy_val.to(dy.dtype.element_ty), mask=mask)
    if HAS_WEIGHT:
        z_off = row * stride_z_row + col
        z_val = x_s * y_val
        tl.store(z + z_off, z_val.to(z.dtype.element_ty), mask=mask)


def _needs_int64_offsets(*values: torch.Tensor) -> bool:
    """Select address width from the actual flattened row strides."""
    limit = (1 << 31) - 1
    for value in values:
        if value is None:
            continue
        width = value.shape[-1]
        rows = value.numel() // width
        if value.numel() > limit or (rows - 1) * _get_stride(value) + width > limit:
            return True
    return False


def swiglu_fwd(x: torch.Tensor, y: torch.Tensor, output_contiguous: bool = False) -> torch.Tensor:
    assert x.shape == y.shape, f"swiglu_fwd: shape mismatch x={x.shape} y={y.shape}"
    x = _ensure_inner_contiguous(x)
    y = _ensure_inner_contiguous(y)
    T, D = x.numel(), x.shape[-1]
    z = _alloc_output(x, output_contiguous)
    swiglu_fwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x, y, z, T=T, D=D,
        SIZE_CLASS=0 if T <= 16384 else 1 if T <= 1048576 else 2,
        stride_x_row=_get_stride(x),
        stride_y_row=_get_stride(y),
        stride_z_row=_get_stride(z),
        USE_INT64=_needs_int64_offsets(x, y, z),
    )
    return z


def swiglu_fwdbwd(
    x: torch.Tensor,
    y: torch.Tensor,
    g: torch.Tensor,
    use_weight: bool = False,
    output_contiguous: bool = False
):
    assert x.shape == y.shape == g.shape, f"swiglu_fwdbwd: shape mismatch x={x.shape} y={y.shape} g={g.shape}"
    x = _ensure_inner_contiguous(x)
    y = _ensure_inner_contiguous(y)
    g = _ensure_inner_contiguous(g)
    T, D = x.numel(), x.shape[-1]
    dx = _alloc_output(x, output_contiguous)
    dy = _alloc_output(y, output_contiguous)
    if use_weight:
        z = _alloc_output(x, output_contiguous)
    else:
        z = None
    swiglu_fwdbwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x, y, g, dx, dy, z, T=T, D=D,
        SIZE_CLASS=0 if T <= 16384 else 1 if T <= 1048576 else 2,
        stride_x_row=_get_stride(x),
        stride_y_row=_get_stride(y),
        stride_g_row=_get_stride(g),
        stride_dx_row=_get_stride(dx),
        stride_dy_row=_get_stride(dy),
        stride_z_row=_get_stride(z) if z is not None else 0,
        USE_INT64=_needs_int64_offsets(x, y, g, dx, dy, z),
    )
    if use_weight:
        return dx, dy, z
    return dx, dy


# PyTorch 2.11 / Triton 3.8 can assert inside Dynamo when tracing SwiGLU's
# autograd.Function, including before our autotuning/index-width changes.
# These boundaries avoid that tracing failure and run the same Triton kernels;
# eager execution calls the kernels directly.
@torch.library.custom_op("fla::swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(x: torch.Tensor, y: torch.Tensor, contiguous: bool) -> torch.Tensor:
    return swiglu_fwd(x, y, output_contiguous=contiguous)


@_swiglu_fwd_op.register_fake
def _swiglu_fwd_fake(x, y, contiguous):
    return _alloc_output(_ensure_inner_contiguous(x), contiguous)


@torch.library.custom_op(
    "fla::swiglu_bwd", mutates_args=(),
    schema="(Tensor x, Tensor y, Tensor g, bool use_weight, bool contiguous) -> (Tensor, Tensor, Tensor?)",
)
def _swiglu_bwd_op(x: torch.Tensor, y: torch.Tensor, g: torch.Tensor,
                   use_weight: bool, contiguous: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    result = swiglu_fwdbwd(x, y, g, use_weight=use_weight, output_contiguous=contiguous)
    return result if use_weight else (*result, None)


@_swiglu_bwd_op.register_fake
def _swiglu_bwd_fake(x, y, g, use_weight, contiguous):
    x, y = _ensure_inner_contiguous(x), _ensure_inner_contiguous(y)
    return (_alloc_output(x, contiguous), _alloc_output(y, contiguous),
            _alloc_output(x, contiguous) if use_weight else None)


class SwiGLUFunction(torch.autograd.Function):
    r"""
    Swish-Gated Linear Unit (SwiGLU) function.

    .. math::
        \text{SwiGLU}(x, y) = swish(x) * y = \frac{x}{1 + \exp(-x)} * y
    """

    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return _swiglu_fwd_op(x, y, False) if torch.compiler.is_compiling() else swiglu_fwd(x, y)

    @staticmethod
    def backward(ctx, dout):
        x, y = ctx.saved_tensors
        return (_swiglu_bwd_op(x, y, dout, False, False)[:2]
                if torch.compiler.is_compiling() else swiglu_fwdbwd(x, y, dout))


class SwiGLULinearFunction(torch.autograd.Function):
    r"""
    Swish-Gated Linear Unit (SwiGLU) function followed by a linear transformation.

    .. math::
        \text{SwiGLULinear}(x, y, W, b) = (swish(x) * y) W + b

    This simple wrap discards the intermediate results of SwiGLU(x, y) to save memory.
    """

    @staticmethod
    @autocast_custom_fwd
    def forward(ctx, x, y, weight, bias):
        z = (_swiglu_fwd_op(x, y, True) if torch.compiler.is_compiling()
             else swiglu_fwd(x, y, output_contiguous=True))
        rounded_weight = None
        if (
            not torch.compiler.is_compiling() and z.is_cuda
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and z.dtype == torch.bfloat16 and weight.dtype == torch.float32
            and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        ):
            rounded_weight = weight.to(torch.bfloat16)
        out = F.linear(z, weight if rounded_weight is None else rounded_weight, bias)
        # Recompute z in backward and keep the actual BF16 matmul operand.
        ctx.save_for_backward(x, y, weight, rounded_weight)
        ctx.linear_bias_is_none = bias is None
        return out

    @staticmethod
    @autocast_custom_bwd
    def backward(ctx, dout, *args):
        x, y, weight, rounded_weight = ctx.saved_tensors
        dout = dout.reshape(-1, dout.shape[-1])
        operand = weight if rounded_weight is None or torch.is_grad_enabled() else rounded_weight
        dz = F.linear(dout, operand.t()).view_as(x)
        dx, dy, z = (_swiglu_bwd_op(x, y, dz, True, True) if torch.compiler.is_compiling()
                     else swiglu_fwdbwd(x, y, dz, use_weight=True, output_contiguous=True))
        if dout.dtype == torch.bfloat16 and weight.dtype == torch.float32:
            # The parameter boundary is FP32: retain the tensor-core
            # accumulator instead of narrowing it to BF16 before returning it.
            dlinear_weight = torch.mm(
                dout.t(), z.reshape(-1, z.shape[-1]).to(dout.dtype),
                out_dtype=torch.float32,
            )
        else:
            dlinear_weight = torch.einsum("bo,bi->oi", dout, z.reshape(-1, z.shape[-1]))
        dlinear_bias = None if ctx.linear_bias_is_none else dout.sum(0)
        return dx, dy, dlinear_weight, dlinear_bias


def swiglu(x, y):
    # A Python entrypoint lets Dynamo trace direct torch.compile(swiglu)
    # calls without wrapping a bound autograd.Function.apply method.
    if torch.compiler.is_compiling():
        torch._dynamo.mark_static(x)
        torch._dynamo.mark_static(y)
    return SwiGLUFunction.apply(x, y)


def swiglu_linear(x, y, weight, bias=None):
    if torch.compiler.is_compiling():
        torch._dynamo.mark_static(x)
        torch._dynamo.mark_static(y)
        torch._dynamo.mark_static(weight)
    return SwiGLULinearFunction.apply(x, y, weight, bias)


ACT2FN = {
    'relu': F.relu,
    'sigmoid': sigmoid,
    'logsigmoid': logsigmoid,
    'silu': swish,
    'swish': swish,
    'sqrelu': sqrelu,
    'gelu': fast_gelu_impl,
    'bias_gelu': bias_gelu_impl,
    '1+elu': one_plus_elu,
    'exp': torch.exp,
}

NONNEG_ACT2FN = {
    'relu': F.relu,
    'sigmoid': sigmoid,
    'sqrelu': sqrelu,
    '1+elu': one_plus_elu,
    'exp': torch.exp,
}

# Feature logarithms constructed directly from their preactivations.
LOG_ACT2FN = {
    'relu': relu_log_feature,
    '1+elu': one_plus_elu_log_feature,
    'exp': exp_log_feature,
}
