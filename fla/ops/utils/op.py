# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import os

import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice
from triton.language.extra.libdevice import exp as accurate_exp, log1p

from fla.utils import is_gather_supported

if os.environ.get('FLA_USE_FAST_OPS', '0') == '1':
    exp = tldevice.fast_expf
    exp2 = tldevice.exp2
    log = tldevice.fast_logf
    log2 = tldevice.fast_log2f
else:
    exp = tl.exp
    exp2 = tl.math.exp2
    log = tl.log
    log2 = tl.log2


@triton.jit
def compensated_add(a, a_error, b, b_error):
    """Combine two FP32 sums and retain their rounding residual."""
    total = a + b
    recovered = total - a
    error = (a - (total - recovered)) + (b - recovered)
    return total, a_error + b_error + error


@triton.jit
def scaled_logsigmoid_grad_tile(x, dy, div: tl.constexpr, round_dtype: tl.constexpr = None):
    e = accurate_exp(-tl.abs(x))
    sigmoid = tl.div_rn(tl.where(x >= 0, e, 1.0), 1.0 + e)
    scaled_grad = tl.div_rn(dy, div)
    if round_dtype is not None:
        scaled_grad = scaled_grad.to(round_dtype).to(tl.float32)
    return scaled_grad * sigmoid


@triton.jit
def logsigmoid_triton(x, return_pair: tl.constexpr = False):
    """Stable log(sigmoid(x)); optionally also log(sigmoid(-x)).

    The pair shares its exponential and log1p correction. Callers retain their
    working/output precision and launch subnormal-handling contracts.
    """
    correction = log1p(accurate_exp(-tl.abs(x)))
    value = tl.minimum(x, 0.0) - correction
    if return_pair:
        return value, tl.minimum(-x, 0.0) - correction
    else:
        return value


@triton.jit
def safe_exp(x):
    return exp(tl.where(x <= 0, x, float('-inf')))


if not is_gather_supported:
    @triton.jit
    def gather(src, index, axis, _builder=None):
        """
        Gather operation that works when tl.gather is not supported.
        This is a fallback implementation that returns None.
        Just to make triton compiler happy.
        """
        return None
else:
    gather = tl.gather


if hasattr(triton.language, '_experimental_make_tensor_descriptor'):
    # For Triton 3.3.x
    make_tensor_descriptor = triton.language._experimental_make_tensor_descriptor
elif hasattr(triton.language, 'make_tensor_descriptor'):
    # For Triton 3.4.x and later
    make_tensor_descriptor = triton.language.make_tensor_descriptor
else:
    """
    Fallback implementation when TMA is not supported.
    Returns None to indicate TMA descriptors are unavailable.
    Just make triton compiler happy.
    """
    @triton.jit
    def make_tensor_descriptor(
        base,
        shape,
        strides,
        block_shape,
        _builder=None,
    ):
        return None
