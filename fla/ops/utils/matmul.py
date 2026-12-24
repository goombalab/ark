# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

# code adapted from
# https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html

from typing import Optional

import torch
import triton
import triton.language as tl

from fla.ops.utils.dot import split_fp32_to_bf16_parts
from fla.ops.utils.op import exp
from fla.utils import input_guard


# Compensated FP32-left/BF16-right products keep high and low FP32
# accumulators separate. Tail is accumulated before low on every K tile;
# existing-output addition follows the final high + low combination.
@triton.jit(do_not_specialize=["M"])
def prepare_fp32_bf16_parts_kernel(A, Parts, M, K: tl.constexpr,
                                      S0: tl.constexpr, S1: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + (i // K) * S0 + (i % K) * S1, i < M * K, 0)
    high, low, tail = split_fp32_to_bf16_parts(a)
    tl.store(Parts + i, high, i < M * K)
    tl.store(Parts + M * K + i, low, i < M * K)
    tl.store(Parts + 2 * M * K + i, tail, i < M * K)


@triton.jit
def matmul_fp32_bf16_tile(
    Gradient, Parts, Operand, rows, cols, kk, left_mask, right_mask,
    PS, PM, PK, BK, BN: tl.constexpr, high_sum, low_sum,
):
    address = rows[:, None] * PM + kk[None, :] * PK
    operand = tl.load(Operand + kk[:, None] * BK + cols[None, :] * BN, right_mask, 0)
    if operand.dtype == tl.float32:
        gradient = tl.load(Gradient + address, left_mask, 0)
        # Round explicitly. A finite FP32 maximum would otherwise
        # round to infinity at the TF32 boundary.
        limit = 3.4011621342146535e38  # (2 - 2**-10) * 2**127
        bounded = tl.minimum(tl.maximum(gradient, -limit), limit)
        gradient = tl.where(tl.abs(gradient) < float("inf"), bounded, gradient)
        rounded = tl.inline_asm_elementwise(
            "cvt.rn.tf32.f32 $0, $1;", "=f,f", [gradient], tl.float32, True, 1,
        )
        return tl.dot(rounded, operand, high_sum, input_precision="tf32"), low_sum
    else:
        if Parts is None:
            gradient = tl.load(Gradient + address, left_mask, 0)
            high, low, tail = split_fp32_to_bf16_parts(gradient)
        else:
            high = tl.load(Parts + address, left_mask, 0)
        high_sum = tl.dot(high, operand, high_sum)
        if Parts is not None:
            tail = tl.load(Parts + 2 * PS + address, left_mask, 0)
        low_sum = tl.dot(tail, operand, low_sum)
        if Parts is not None:
            low = tl.load(Parts + PS + address, left_mask, 0)
        low_sum = tl.dot(low, operand, low_sum)
        return high_sum, low_sum


@triton.jit(do_not_specialize=["M", "K"])
def matmul_fp32_bf16_kernel(
    Gradient, Parts, Operand, Output, M, N: tl.constexpr, K,
    PS, PM, PK,
    BK, BN: tl.constexpr,
    TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
    Existing=None,
    FEATURE_ROWS: tl.constexpr = None, FEATURE_REDUCTION: tl.constexpr = None,
):
    rows_total = M if FEATURE_ROWS is None else FEATURE_ROWS
    reduction = K if FEATURE_REDUCTION is None else FEATURE_REDUCTION
    row_tile, col_tile = tl.program_id(0), tl.program_id(1)
    if Operand.dtype.element_ty == tl.float32:
        # Reuse each FP32 gradient tile across adjacent weight columns.
        row_tile, col_tile = row_tile // tl.cdiv(N, TN), row_tile % tl.cdiv(N, TN)
    rows = row_tile.to(tl.int64) * TM + tl.arange(0, TM)
    cols = col_tile.to(tl.int64) * TN + tl.arange(0, TN)
    offsets = tl.arange(0, TK).to(tl.int64)
    high_sum = tl.zeros((TM, TN), tl.float32)
    low_sum = tl.zeros((TM, TN), tl.float32)
    left_mask = rows[:, None] < rows_total
    right_mask = cols[None, :] < N
    full_tiles = reduction // TK
    for start in range(full_tiles):
        kk = start * TK + offsets
        high_sum, low_sum = matmul_fp32_bf16_tile(
            Gradient, Parts, Operand, rows, cols, kk, left_mask, right_mask,
            PS, PM, PK, BK, BN, high_sum, low_sum,
        )
    if reduction % TK:
        kk = full_tiles * TK + offsets
        valid = kk < reduction
        high_sum, low_sum = matmul_fp32_bf16_tile(
            Gradient, Parts, Operand, rows, cols, kk,
            left_mask & valid[None, :], right_mask & valid[:, None],
            PS, PM, PK, BK, BN, high_sum, low_sum,
        )
    result = high_sum + low_sum
    if Existing is not None:
        previous = tl.load(Existing + rows[:, None] * N + cols[None, :], (rows[:, None] < rows_total) & (cols[None, :] < N), 0)
        result = previous + result
    tl.store(
        Output + rows[:, None] * N + cols[None, :], result,
        (rows[:, None] < rows_total) & (cols[None, :] < N),
    )


def prepare_fp32_bf16_parts(gradient):
    """Allocate reusable (high, low, tail) planes for a strided FP32 matrix."""
    # Split once for both input and weight gradients. The finite clamp keeps
    # cotangents above BF16 maximum representable by the three components.
    parts = torch.empty((3, *gradient.shape), device=gradient.device, dtype=torch.bfloat16)
    if gradient.numel():
        prepare_fp32_bf16_parts_kernel[(triton.cdiv(gradient.numel(), 1024),)](
            gradient, parts, *gradient.shape, *gradient.stride(), 1024,
        )
    return parts


def matmul_fp32_bf16(gradient, operand, parts=None, existing=None, *, token_axis: int | None = None, use_tf32: bool = False):
    """Multiply strided FP32 and BF16 matrices into contiguous FP32 output.

    With use_tf32, round the FP32 operand once and accumulate in FP32.
    Optional precomputed BF16 parts have shape (3, M, K), including a
    transposed view when reusing one decomposition for the other product.
    Otherwise decomposition is local to each tile. Existing output is added
    after high + low. It must contain M * N contiguous FP32 elements;
    batched views of that flat buffer are supported. The projection's token
    axis identifies which left extent varies independently of feature width.
    """
    if gradient.ndim != 2 or operand.ndim != 2 or gradient.shape[1] != operand.shape[0]:
        raise ValueError("matmul_fp32_bf16 requires matrices with matching inner dimensions")
    if gradient.dtype != torch.float32 or operand.dtype != torch.bfloat16:
        raise ValueError("matmul_fp32_bf16 requires FP32 left and BF16 right operands")
    if not gradient.is_cuda or gradient.device != operand.device:
        raise ValueError("matmul_fp32_bf16 requires operands on the same CUDA device")
    if use_tf32 and parts is not None:
        raise ValueError("TF32 requires the original FP32 gradient")
    if parts is not None and (
        parts.shape != (3, *gradient.shape) or parts.dtype != torch.bfloat16
        or parts.device != gradient.device
    ):
        raise ValueError("matmul_fp32_bf16 parts must be BF16 (3, M, K) on the operand device")
    if existing is not None and (
        existing.numel() != gradient.shape[0] * operand.shape[1]
        or existing.dtype != torch.float32 or existing.device != gradient.device
        or not existing.is_contiguous()
    ):
        raise ValueError("matmul_fp32_bf16 existing output must contain M * N contiguous FP32 elements on the operand device")
    if torch.compiler.is_compiling():
        return matmul_fp32_bf16_op(gradient, operand, parts, existing, token_axis, use_tf32)
    m, k = gradient.shape
    n = operand.shape[1]
    output = torch.empty((m, n), device=operand.device, dtype=torch.float32)
    if output.numel():
        block_n = 64 if parts is not None and m <= 512 and n >= 1024 else 128
        stages = 3
        if parts is not None:
            stages = 4 if parts.stride(1) == 1 and k >= 2048 else 2
        strides = parts.stride() if parts is not None else (0, *gradient.stride())
        # Wider prepared products amortize each operand load across more
        # rows. Eight warps keep both compensated accumulators distributed.
        block_m, block_k, warps = 64, 64, 4
        if use_tf32:
            # TF32 tensor cores consume the right operand in column-major
            # order. Convert the BF16 weights once, outside the token tiles.
            operand = operand.t().to(torch.float32, memory_format=torch.contiguous_format).t()
            block_m, block_n, block_k, warps = 128, 256, 32, 8
        elif parts is not None and min(m, n, k) >= 2048:
            block_m, block_n, warps, stages = 128, 128, 8, 3
            if parts.stride(1) == 1:
                # Smaller transposed tiles let more blocks share an SM.
                block_m, block_k, warps = 64, 32, 4
        grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
        if use_tf32:
            grid = (grid[0] * grid[1],)
        matmul_fp32_bf16_kernel[grid](
            gradient, parts, operand, output, m, n, k, *strides, *operand.stride(),
            block_m, block_n, block_k, Existing=existing,
            FEATURE_ROWS=m if token_axis == 1 else None,
            FEATURE_REDUCTION=k if token_axis == 0 else None,
            num_warps=warps, num_stages=stages,
        )
    return output


@torch.library.custom_op("ark::matmul_fp32_bf16", mutates_args=())
def matmul_fp32_bf16_op(
    gradient: torch.Tensor, operand: torch.Tensor,
    parts: torch.Tensor | None, existing: torch.Tensor | None, token_axis: int | None, use_tf32: bool = False,
) -> torch.Tensor:
    # Runtime strides belong to the kernel launch, not Dynamo's speculative
    # backward trace. Eager execution continues to call the same core directly.
    return matmul_fp32_bf16(gradient, operand, parts, existing, token_axis=token_axis, use_tf32=use_tf32)


@matmul_fp32_bf16_op.register_fake
def matmul_fp32_bf16_op_fake(gradient, operand, parts, existing, token_axis, use_tf32=False):
    return torch.empty((gradient.shape[0], operand.shape[1]),
                       device=operand.device, dtype=torch.float32)


@triton.jit
def matmul_tile(A, B, C, M, N: tl.constexpr, K, AM: tl.constexpr, AK: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr, PID, SPLIT, NS, TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr):
    row = PID // tl.cdiv(N, TN) * TM + tl.arange(0, TM)
    col = PID % tl.cdiv(N, TN) * TN + tl.arange(0, TN)
    kk = tl.arange(0, TK)
    acc = tl.zeros((TM, TN), tl.float32)
    steps = tl.cdiv(K, TK * NS)
    for j in range(steps):
        k = (SPLIT * steps + j) * TK + kk
        a = tl.load(A + row[:, None].to(tl.int64) * AM + k[None, :] * AK, (row[:, None] < M) & (k[None, :] < K), 0)
        b = tl.load(B + k[:, None].to(tl.int64) * BK + col[None, :] * BN, (k[:, None] < K) & (col[None, :] < N), 0).to(a.dtype)
        acc = tl.dot(a, b, acc)
    tl.store(C + SPLIT.to(tl.int64) * M * N + row[:, None].to(tl.int64) * N + col[None, :], acc, (row[:, None] < M) & (col[None, :] < N))



# `triton.jit`'ed functions can be auto-tuned by using the `triton.autotune` decorator, which consumes:
#   - A list of `triton.Config` objects that define different configurations of
#       meta-parameters (e.g., `BM`) and compilation options (e.g., `num_warps`) to try
#   - An auto-tuning *key* whose change in values will trigger evaluation of all the
#       provided configs
@triton.heuristics({
    'HAS_ALPHA': lambda args: args['alpha'] is not None,
    'HAS_BETA': lambda args: args['beta'] is not None
})
@triton.autotune(
    configs=[
        triton.Config({'BM': 128, 'BK': 64, 'BN': 256, 'G': 4}, num_stages=3, num_warps=8),
        triton.Config({'BM': 64, 'BK': 32, 'BN': 256, 'G': 4}, num_stages=4, num_warps=4),
        triton.Config({'BM': 128, 'BK': 32, 'BN': 128, 'G': 4}, num_stages=4, num_warps=4),
        triton.Config({'BM': 128, 'BK': 32, 'BN': 64, 'G': 4}, num_stages=4, num_warps=4),
        triton.Config({'BM': 64, 'BK': 32, 'BN': 128, 'G': 4}, num_stages=4, num_warps=4),
        triton.Config({'BM': 128, 'BK': 32, 'BN': 32, 'G': 4}, num_stages=4, num_warps=4),
        triton.Config({'BM': 64, 'BK': 32, 'BN': 32, 'G': 4}, num_stages=5, num_warps=2),
        triton.Config({'BM': 32, 'BK': 32, 'BN': 64, 'G': 4}, num_stages=5, num_warps=2),
        # Good config for fp8 inputs.
        # triton.Config({'BM': 128, 'BK': 128, 'BN': 256, 'G': 4}, num_stages=3, num_warps=8),
        # triton.Config({'BM': 256, 'BK': 128, 'BN': 128, 'G': 4}, num_stages=3, num_warps=8),
        # triton.Config({'BM': 256, 'BK': 128, 'BN': 64, 'G': 4}, num_stages=4, num_warps=4),
        # triton.Config({'BM': 64, 'BK': 128, 'BN': 256, 'G': 4}, num_stages=4, num_warps=4),
        # triton.Config({'BM': 128, 'BK': 128, 'BN': 128, 'G': 4}, num_stages=4, num_warps=4),
        # triton.Config({'BM': 128, 'BK': 64, 'BN': 64, 'G': 4}, num_stages=4, num_warps=4),
        # triton.Config({'BM': 64, 'BK': 64, 'BN': 128, 'G': 4}, num_stages=4, num_warps=4),
        # triton.Config({'BM': 128, 'BK': 64, 'BN': 32, 'G': 4}, num_stages=4, num_warps=4)
    ],
    key=['M', 'N', 'K']
)
@triton.jit
def matmul_kernel(
    # Pointers to matrices
    a,
    b,
    c,
    input,
    alpha,
    beta,
    # Matrix dimensions
    M,
    N,
    K,
    # The stride variables represent how much to increase the ptr by when moving by 1
    # element in a particular dimension. E.g. `s_am` is how much to increase `a`
    # by to get the element one row down (A has M rows).
    stride_ab, stride_am, stride_ak,  # a: batch, M, K
    stride_bk, stride_bn,             # b: K, N
    stride_cb, stride_cm, stride_cn,  # c: batch, M, N
    # Meta-parameters
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    G: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_INPUT: tl.constexpr,
    HAS_ALPHA: tl.constexpr,
    HAS_BETA: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    X_DIM: tl.constexpr = 1,
):
    """Kernel for computing the matmul C = A x B.
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)
    """
    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    # See above `L2 Cache Optimizations` section for details.
    i_b, i_m, i_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)

    NM, NN = tl.num_programs(1), tl.num_programs(2)
    i_m, i_n = tl.swizzle2d(i_m, i_n, NM, NN, G)

    # ----------------------------------------------------------
    # Create pointers for the first blocks of A and B.
    # We will advance this pointer as we move in the K direction
    # and accumulate
    # `p_a` is a block of [BM, BK] pointers
    # `p_b` is a block of [BK, BN] pointers
    # See above `Pointer Arithmetic` section for details
    a_batch_ptr = a + i_b * stride_ab
    o_am = (i_m * BM + tl.arange(0, BM)) % M
    o_bn = (i_n * BN + tl.arange(0, BN)) % N
    o_k = tl.arange(0, BK)

    p_a = a_batch_ptr + (o_am[:, None] * stride_am + o_k[None, :] * stride_ak)
    p_b = b + (o_k[:, None] * stride_bk + o_bn[None, :] * stride_bn)

    b_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        # Load the next block of A and B, generate a mask by checking the K dimension.
        # If it is out of bounds, set it to 0.
        b_a = tl.load(p_a, mask=o_k[None, :] < K - k * BK, other=0.0)
        b_b = tl.load(p_b, mask=o_k[:, None] < K - k * BK, other=0.0)
        # We accumulate along the K dimension.
        b_acc = tl.dot(b_a, b_b, acc=b_acc, allow_tf32=ALLOW_TF32)
        # Advance the ptrs to the next K block.
        p_a += BK * stride_ak
        p_b += BK * stride_bk

    o_cm = i_m * BM + tl.arange(0, BM)
    o_cn = i_n * BN + tl.arange(0, BN)
    mask = (o_cm[:, None] < M) & (o_cn[None, :] < N)

    b_c = b_acc
    # You can fuse arbitrary activation functions here
    # while the b_acc is still in FP32!
    if ACTIVATION == "leaky_relu":
        b_c = leaky_relu(b_c)
    elif ACTIVATION == "relu":
        b_c = relu(b_c)
    elif ACTIVATION == "sigmoid":
        b_c = sigmoid(b_c)
    elif ACTIVATION == "tanh":
        b_c = tanh(b_c)

    if HAS_ALPHA:
        b_c *= tl.load(alpha)

    if HAS_INPUT:
        p_i = input + (stride_cm * o_cm[:, None] if X_DIM == 2 else 0) + stride_cn * o_cn[None, :]
        mask_p = (o_cn[None, :] < N) if X_DIM == 1 else mask
        b_i = tl.load(p_i, mask=mask_p, other=0.0).to(tl.float32)
        if HAS_BETA:
            b_i *= tl.load(beta)
        b_c += b_i

    # -----------------------------------------------------------
    # Write back the block of the output matrix C with masks.
    c_batch_ptr = c + i_b * stride_cb
    p_c = c_batch_ptr + stride_cm * o_cm[:, None] + stride_cn * o_cn[None, :]
    tl.store(p_c, b_c.to(c.dtype.element_ty), mask=mask)


# We can fuse `leaky_relu` by providing it as an `ACTIVATION` meta-parameter in `matmul_kernel`.
@triton.jit
def leaky_relu(x):
    return tl.where(x >= 0, x, 0.01 * x)


@triton.jit
def sigmoid(x):
    # σ(x) = 1 / (1 + exp(-x))
    return 1.0 / (1.0 + exp(-x))


@triton.jit
def tanh(x):
    # tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
    # 2 * sigmoid(2x) - 1
    return (exp(x) - exp(-x)) / (exp(x) + exp(-x))


@triton.jit
def relu(x):
    # ReLU(x) = max(0, x)
    return tl.maximum(x, 0.0)


@input_guard
def matmul(a, b, activation=''):
    assert a.dim() in [2, 3], "a must be 2D or 3D"
    assert b.dim() == 2, "b must be 2D"
    assert a.shape[-1] == b.shape[0], f"Incompatible dimensions: A {a.shape}, B {b.shape}"

    if a.dim() == 2:
        a_dim = 2
        a = a.unsqueeze(0).contiguous()  # (1, M, K)
    else:
        a_dim = 3
    allow_tf32 = False if a.dtype == torch.float32 else True

    B, M, K = a.shape[0], a.shape[1], a.shape[2]
    K_b, N = b.shape
    assert K == K_b, f"Incompatible K dimension: A {K} vs B {K_b}"
    c = a.new_empty(B, M, N)

    def grid(meta): return (B, triton.cdiv(M, meta['BM']), triton.cdiv(N, meta['BN']))
    matmul_kernel[grid](
        a, b, c, None, None, None,
        M, N, K,
        a.stride(0), a.stride(1), a.stride(2),  # stride_ab, stride_am, stride_ak
        b.stride(0), b.stride(1),               # stride_bk, stride_bn (b.dim() == 2)
        c.stride(0), c.stride(1), c.stride(2),  # stride_cb, stride_cm, stride_cn
        ACTIVATION=activation,
        ALLOW_TF32=allow_tf32,
        HAS_INPUT=False,
    )
    return c.squeeze(0) if a_dim == 2 else c


@input_guard
def addmm(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
) -> torch.Tensor:
    assert a.dim() in [2, 3], "a must be 2D or 3D"
    assert b.dim() == 2, "b must be 2D"
    assert a.shape[-1] == b.shape[0], f"Incompatible dimensions: A {a.shape}, B {b.shape}"

    if a.dim() == 2:
        a_dim = 2
        a = a.unsqueeze(0).contiguous()  # (1, M, K)
    else:
        a_dim = 3
    allow_tf32 = False if a.dtype == torch.float32 else True

    B, M, K = a.shape[0], a.shape[1], a.shape[2]
    K_b, N = b.shape
    assert K == K_b, f"Incompatible K dimension: A {K} vs B {K_b}"
    c = a.new_empty(B, M, N)

    def grid(meta): return (B, triton.cdiv(M, meta['BM']), triton.cdiv(N, meta['BN']))
    matmul_kernel[grid](
        a, b, c, x, alpha, beta,
        M, N, K,
        a.stride(0), a.stride(1), a.stride(2),  # stride_ab, stride_am, stride_ak
        b.stride(0), b.stride(1),               # stride_bk, stride_bn (b.dim() == 2)
        c.stride(0), c.stride(1), c.stride(2),  # stride_cb, stride_cm, stride_cn
        ACTIVATION=None,
        ALLOW_TF32=allow_tf32,
        HAS_INPUT=True,
        X_DIM=x.dim(),
    )
    return c.squeeze(0) if a_dim == 2 else c
