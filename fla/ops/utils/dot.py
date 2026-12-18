"""Ordered multi-product contractions for use inside Triton kernels."""

import triton
import triton.language as tl


@triton.jit
def dot_n(lhs, rhs, n: tl.constexpr, acc=None,
          input_precision: tl.constexpr = None,
          transpose_lhs: tl.constexpr = False):
    """Accumulate exactly n explicitly supplied matrix products in order.

    lhs/rhs are tuples of compatible matrix tiles, one pair per product.
    For a three-term residual expansion use (a_hi, a_hi, a_lo) and
    (b_hi, b_lo, b_hi). Components may be precomputed or reused by callers.
    n is compile-time, must equal both tuple lengths, and is NOT an accuracy
    setting: callers own decomposition, overflow handling and term selection.
    Each dot accumulates in FP32. No reassociation or intermediate cast is
    introduced. Separate compensated partial sums must remain separate calls.
    transpose_lhs transposes each left tile immediately before its product,
    avoiding early staging of all transposed residuals.
    This helper is inlined; it allocates no buffers and launches no kernels.
    """
    precision: tl.constexpr = "tf32x3" if input_precision is None else input_precision
    tl.static_assert(n > 0, "dot_n needs at least one product")
    tl.static_assert(len(lhs) == n and len(rhs) == n,
                     "dot_n requires exactly n operand pairs")
    first = tl.trans(lhs[0]) if transpose_lhs else lhs[0]
    if acc is None:
        result = tl.dot(first, rhs[0], input_precision=precision)
    else:
        result = tl.dot(first, rhs[0], acc, input_precision=precision)
    for i in tl.static_range(1, n):
        left = tl.trans(lhs[i]) if transpose_lhs else lhs[i]
        result = tl.dot(left, rhs[i], result, input_precision=precision)
    return result


@triton.jit
def dot_residual(a, b, n: tl.constexpr, acc=None, b_low=None):
    """Low-precision products with a lazily formed left residual.

    b is the already-rounded primary right operand. With b_low supplied,
    n=2 adds a_hi @ b_low; n=3 also adds a_lo @ b. Without b_low,
    n=2 adds a_lo @ b. n=1 uses only a_hi @ b. The low/low term is
    deliberately excluded. Callers must validate their chosen expansion.
    Forming a_lo after earlier products preserves operand lifetimes in large
    fused kernels; passing all components in tuples can increase spilling.
    """
    tl.static_assert(n >= 1 and n <= 3, "residual expansion supports 1, 2 or 3 products")
    tl.static_assert(n != 3 or b_low is not None, "three products require b_low")
    high = a.to(b.dtype)
    result = dot_n((high,), (b,), n=1, acc=acc)
    if n >= 2 and b_low is not None:
        result = dot_n((high,), (b_low,), n=1, acc=result)
    if (n == 2 and b_low is None) or n == 3:
        low = (a - high.to(tl.float32)).to(b.dtype)
        result = dot_n((low,), (b,), n=1, acc=result)
    return result


@triton.jit
def split_fp32_to_bf16_parts(value):
    """Three BF16 components, clamping only the first to finite BF16 range."""
    high = tl.minimum(tl.maximum(value, -3.3895313892515355e38),
                      3.3895313892515355e38).to(tl.bfloat16)
    residual = value - high.to(tl.float32)
    low = residual.to(tl.bfloat16)
    tail = (residual - low.to(tl.float32)).to(tl.bfloat16)
    return high, low, tail


@triton.jit
def dot_fp32_fp32(a, b, bias=None, RETURN_PARTS: tl.constexpr = False):
    # Three BF16 components retain the FP32 operands. Accumulating all nine
    # cross-products avoids the gradient cancellation errors of the previous
    # TF32 decomposition; the shorter BF16 significands also leave more room
    # for accumulation in each FP32 partial. Sum smaller terms before larger.
    # Bound only the leading component so rounding a maximum-finite FP32
    # operand to BF16 cannot produce infinity; the residual retains the rest.
    a0, a1, a2 = split_fp32_to_bf16_parts(a)
    b0, b1, b2 = split_fp32_to_bf16_parts(b)
    low = dot_n((a2, a1, a2, a1, a0, a2),
                (b2, b2, b1, b1, b2, b0), n=6)
    mid = dot_n((a0, a1), (b1, b0), n=2)
    high = dot_n((a0,), (b0,), n=1)
    # Callers reducing feature tiles retain the low component until their
    # compensated sum is complete instead of rounding every tile separately.
    if RETURN_PARTS:
        return high, mid + low
    else:
        if bias is not None:
            # Center the score cotangent before rounding away its low components.
            # TwoSum retains the FP32 addition residual: simply adding bias to the
            # rounded dot, or to high alone, loses bits needed by softmax backward.
            total = high + bias
            z = total - high
            error = (high - (total - z)) + (bias - z)
            return total + ((mid + low) + error)
        return high + (mid + low)


@triton.jit
def dot_with_precision(a, b, precision: tl.constexpr):
    """Compute a tile contraction with the requested input precision."""
    if precision == "nine":
        return dot_fp32_fp32(a, b)
    if precision == "bf16":
        return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
    if precision == "bf16x6" or precision == "bf16x3":
        return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision=precision)
    if precision == "tf32":
        x = tl.inline_asm_elementwise("cvt.rn.tf32.f32 $0, $1;", "=f,f", [a.to(tl.float32)], tl.float32, True, 1)
        y = tl.inline_asm_elementwise("cvt.rn.tf32.f32 $0, $1;", "=f,f", [b.to(tl.float32)], tl.float32, True, 1)
        return tl.dot(x, y, input_precision="tf32")
    return tl.dot(a, b, input_precision="tf32x3")
