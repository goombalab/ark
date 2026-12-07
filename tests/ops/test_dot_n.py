"""Exact refactoring invariants supplement the selected numerical policy."""
import pytest
import torch
import triton
import triton.language as tl

from fla.ops.utils.dot import dot_n, dot_residual

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@triton.jit
def _products(A, B, C, O, N: tl.constexpr, SEEDED: tl.constexpr, HELPER: tl.constexpr, TRANSPOSE: tl.constexpr = False):
    i = tl.arange(0, 32)
    offsets = i[:, None] * 32 + i[None, :]
    lhs = ()
    rhs = ()
    for k in tl.static_range(N):
        lhs += (tl.load(A + k * 1024 + offsets),)
        rhs += (tl.load(B + k * 1024 + offsets),)
    seed = tl.load(C + offsets) if SEEDED else None
    if HELPER:
        result = dot_n(lhs, rhs, n=N, acc=seed, transpose_lhs=TRANSPOSE)
    else:
        if SEEDED:
            result = tl.dot(tl.trans(lhs[0]) if TRANSPOSE else lhs[0], rhs[0], seed, input_precision="tf32x3")
        else:
            result = tl.dot(tl.trans(lhs[0]) if TRANSPOSE else lhs[0], rhs[0], input_precision="tf32x3")
        for k in tl.static_range(1, N):
            result = tl.dot(tl.trans(lhs[k]) if TRANSPOSE else lhs[k], rhs[k], result, input_precision="tf32x3")
    tl.store(O + offsets, result)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("n", [1, 2, 3, 6])
@pytest.mark.parametrize("seeded", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_dot_n_preserves_order(n, seeded, dtype, transpose, precision_policy):
    torch.manual_seed(730)
    a = torch.randn(n, 32, 32, device="cuda", dtype=dtype)
    b = torch.randn_like(a)
    c = torch.randn(32, 32, device="cuda", dtype=torch.float32)
    actual, original = torch.empty_like(c), torch.empty_like(c)
    _products[(1,)](a, b, c, actual, n, seeded, True, transpose)
    _products[(1,)](a, b, c, original, n, seeded, False, transpose)
    # This helper promises identical ordered arithmetic, not a new tolerance.
    assert torch.equal(actual, original)
    reference = sum((a[k].T if transpose else a[k]).double() @ b[k].double() for k in range(n))
    if seeded:
        reference += c.double()
    precision_policy.assert_close(actual, reference, baseline=original, kind="backward")


@triton.jit
def _residual(A, B, BL, C, O, N: tl.constexpr, RIGHT_LOW: tl.constexpr, HELPER: tl.constexpr):
    i = tl.arange(0, 32)
    off = i[:, None] * 32 + i[None, :]
    a, b, c = tl.load(A + off), tl.load(B + off), tl.load(C + off)
    bl = tl.load(BL + off) if RIGHT_LOW else None
    if HELPER:
        result = dot_residual(a, b, n=N, acc=c, b_low=bl)
    else:
        ah = a.to(b.dtype)
        result = tl.dot(ah, b, c, input_precision="tf32x3")
        if N >= 2 and RIGHT_LOW:
            result = tl.dot(ah, bl, result, input_precision="tf32x3")
        if (N == 2 and not RIGHT_LOW) or N == 3:
            al = (a - ah.to(tl.float32)).to(b.dtype)
            result = tl.dot(al, b, result, input_precision="tf32x3")
    tl.store(O + off, result)


@pytest.mark.parametrize("n,right_low", [(1, False), (2, False), (1, True), (2, True), (3, True)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dot_residual_preserves_expansion(n, right_low, dtype, precision_policy):
    torch.manual_seed(731)
    a = torch.randn(32, 32, device="cuda")
    b = torch.randn_like(a).to(dtype)
    bl = (torch.randn_like(a) * 1.e-3).to(dtype)
    c = torch.randn_like(a)
    actual, original = torch.empty_like(a), torch.empty_like(a)
    _residual[(1,)](a, b, bl, c, actual, n, right_low, True)
    _residual[(1,)](a, b, bl, c, original, n, right_low, False)
    assert torch.equal(actual, original)
    ah = a.to(dtype)
    reference = c.double() + ah.double() @ b.double()
    if n >= 2 and right_low:
        reference += ah.double() @ bl.double()
    if (n == 2 and not right_low) or n == 3:
        al = (a - ah.float()).to(dtype)
        reference += al.double() @ b.double()
    precision_policy.assert_close(actual, reference, baseline=original, kind="backward")
