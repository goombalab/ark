"""Packed-attention arithmetic, dtype contracts and gradient cancellation."""

import ast
from pathlib import Path
import pytest
import torch
from tests.ops.packed_attention_reference import scaled_attention_reference as _packed_attention_reference
from fla.ops.ark.packed_forgetting_attention.packed_causal import _prepare_backward_rows
from fla.ops.ark.packed_forgetting_attention.packed_causal import packed_causal_attention
from tests.ops.packed_attention_reference import packed_attention_reference

# Packed attention precision

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKED_CAUSAL = (
    REPO_ROOT
    / "fla"
    / "ops"
    / "ark"
    / "packed_forgetting_attention"
    / "packed_causal.py"
)
PACKED_CAUSAL_DECODE = (
    REPO_ROOT
    / "tests"
    / "ops"
    / "ark_packed_causal_decode.py"
)
DOT_KERNELS = {
    "dot_n",
    "_packed_attention_fwd_kernel",
    "_ark_bwd_dq_dk_dv",
}


def _module_tree():
    source = PACKED_CAUSAL.read_text(encoding="utf-8")
    return source, ast.parse(source)


def test_all_dots_pin_precision_and_module_has_no_precision_knob():
    source, _ = _module_tree()
    # Include the shared helper after its extraction from packed attention;
    # every dot and its fixed multiplication precision remain checked.
    source += "\n" + (REPO_ROOT / "fla" / "ops" / "utils" / "dot.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    decode_source = PACKED_CAUSAL_DECODE.read_text(encoding="utf-8")
    for production_source in (source, decode_source):
        assert "USE_BF16_MMA" not in production_source
        assert "use_bf16_mma" not in production_source
        assert "mma_dtype" not in production_source

    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    dot_count = 0
    for name in DOT_KERNELS:
        fn = functions[name]
        fn_source = ast.get_source_segment(source, fn)
        assert "USE_BF16_MMA" not in fn_source
        assert "mma_dtype" not in fn_source

        for node in ast.walk(fn):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "dot"
            ):
                continue
            dot_count += 1
            precision = next(
                (kw.value for kw in node.keywords if kw.arg == "input_precision"),
                None,
            )
            if name == "dot_n":
                assert isinstance(precision, ast.Name) and precision.id == "input_precision"
                defaults = dict(zip([arg.arg for arg in fn.args.args][-len(fn.args.defaults):], fn.args.defaults))
                assert isinstance(defaults["input_precision"], ast.Constant)
                assert defaults["input_precision"].value == "tf32x3"
                continue
            assert isinstance(precision, ast.Constant)
            # Fixed BF16 partials in the FP32 helper do not need a separate
            # user-selectable multiplication mode.
            assert precision.value == "tf32x3"

    # Ark callers must retain the pinned default, even though the utility is reusable.
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"dot_n", "dot_residual"}:
            for kw in node.keywords:
                if kw.arg == "input_precision":
                    assert isinstance(kw.value, ast.Constant) and kw.value.value == "tf32x3"

    # Include every dot-bearing helper, including residual contractions.
    dot_functions = {
        name for name, fn in functions.items()
        # This shared-file helper belongs to recurrent backward.
        if name != "dot_with_precision"
        and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "dot" for n in ast.walk(fn))
    }
    assert dot_functions == DOT_KERNELS
    assert dot_count > 0


def test_public_api_has_no_precision_knob_or_kwargs_sink():
    _, tree = _module_tree()
    public_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "packed_causal_attention"
    )
    argument_names = {
        arg.arg
        for arg in (
            public_fn.args.posonlyargs
            + public_fn.args.args
            + public_fn.args.kwonlyargs
        )
    }
    assert "use_bf16_mma" not in argument_names
    assert public_fn.args.kwarg is None
    assert [arg.arg for arg in public_fn.args.kwonlyargs] == [
        "n_valid",
        "logf_cumsum",
        "causal_counts",
        "packed_log_cum",
    ]

    from fla.ops.ark.packed_forgetting_attention.packed_causal import (
        packed_causal_attention,
    )

    q = torch.empty(1, 1, 1, 16, dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        packed_causal_attention(q, q, q, use_bf16_mma=True)


def test_qkv_dtype_and_device_contract():
    from fla.ops.ark.packed_forgetting_attention.packed_causal import (
        _validate_packed_attention_qkv_dtypes,
    )

    q = torch.empty(1, 1, 1, 16, dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    _validate_packed_attention_qkv_dtypes(q, k, v)

    with pytest.raises(TypeError, match="same dtype"):
        _validate_packed_attention_qkv_dtypes(q, k.float(), v)

    with pytest.raises(TypeError, match="must use"):
        _validate_packed_attention_qkv_dtypes(q.int(), k.int(), v.int())

    with pytest.raises(ValueError, match="same device"):
        _validate_packed_attention_qkv_dtypes(q, k.to(device="meta"), v)


def test_decode_launcher_runs_without_precision_knob():
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")

    from tests.ops.ark_packed_causal_decode import (
        _launch_packed_causal_attn_decode_one_step_triton,
    )

    q = torch.randn((1, 1, 2, 16), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 3, 1, 16), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((1, 3, 1, 16), device="cuda", dtype=torch.bfloat16)
    key_idx = torch.tensor([[[0], [1], [-1]]], device="cuda", dtype=torch.long)
    q_pos_start = torch.full((1, 2), 2, device="cuda", dtype=torch.int32)
    logf_cumsum = torch.zeros((1, 3, 2), device="cuda", dtype=torch.float32)
    n_valid = torch.full((1, 1), 2, device="cuda", dtype=torch.int32)

    out, log_norm = _launch_packed_causal_attn_decode_one_step_triton(
        q,
        k,
        v,
        key_idx,
        q_pos_start,
        logf_cumsum,
        16**-0.5,
        n_valid=n_valid,
    )
    assert out.shape == (1, 1, 2, 16)
    assert log_norm.shape == (1, 1, 2)
    assert torch.isfinite(out).all()
    assert torch.isfinite(log_norm).all()


def test_custom_op_fake_schemas_match_new_arity():
    from torch._subclasses.fake_tensor import FakeTensorMode

    from fla.ops.ark.packed_forgetting_attention import packed_causal  # noqa: F401

    with FakeTensorMode():
        q = torch.empty(2, 17, 4, 32, device="cuda", dtype=torch.bfloat16)
        k = torch.empty(2, 23, 2, 32, device="cuda", dtype=torch.bfloat16)
        v = torch.empty(2, 23, 2, 48, device="cuda", dtype=torch.bfloat16)
        key_idx = torch.empty(2, 23, 2, device="cuda", dtype=torch.int64)
        q_pos_start = torch.empty(2, 4, device="cuda", dtype=torch.int32)
        n_valid = torch.empty(2, 2, device="cuda", dtype=torch.int32)

        out, log_norm, saved_max, inv_sum, saved_mean = torch.ops.ark.packed_attn_fwd(
            q, k, v, key_idx, q_pos_start, None, n_valid, 0.125
        )
        assert out.shape == (2, 17, 4, 48)
        assert log_norm.shape == (2, 17, 4)
        assert saved_max.shape == inv_sum.shape == log_norm.shape
        assert out.dtype == q.dtype == torch.bfloat16
        assert saved_mean.shape == out.shape and saved_mean.dtype == torch.float32
        assert log_norm.dtype == saved_max.dtype == inv_sum.dtype == torch.float32

        grad_out = torch.empty_like(out)
        dQ, dK, dV, d_log_cum = torch.ops.ark.packed_attn_bwd(
            q,
            k,
            v,
            key_idx,
            q_pos_start,
            saved_mean,
            saved_max,
            inv_sum,
            grad_out,
            None,
            None,
            n_valid,
            0.125,
        )
        assert dQ.shape == q.shape
        assert dK.shape == k.shape
        assert dV.shape == v.shape
        assert d_log_cum.numel() == 0
        assert (dQ.dtype, dK.dtype, dV.dtype) == (q.dtype, k.dtype, v.dtype)


@pytest.mark.parametrize(
    ("dtype", "output_tol", "grad_tol", "logf_grad_tol"),
    [
        (torch.float16, 5e-3, 5e-3, 1e-2),
        (torch.float32, 2e-4, 5e-4, 1e-3),
    ],
)
def test_fp16_fp32_v2_against_float64_reference(
    dtype, output_tol, grad_tol, logf_grad_tol, precision_policy
):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device_name = torch.cuda.get_device_name().upper()
    if "H100" not in device_name and "B300" not in device_name:
        pytest.skip(f"packed causal launch profiles do not support {device_name}")

    from fla.ops.ark.packed_forgetting_attention.packed_causal import (
        packed_causal_attention,
    )

    torch.manual_seed(20260706)

    bsz, t_q, t_k, h_q, h_k, dim = 1, 17, 23, 4, 2, 32
    q = torch.randn(bsz, t_q, h_q, dim, device="cuda", dtype=dtype).requires_grad_()
    k = torch.randn(bsz, t_k, h_k, dim, device="cuda", dtype=dtype).requires_grad_()
    v = torch.randn(bsz, t_k, h_k, dim, device="cuda", dtype=dtype).requires_grad_()
    n_valid = torch.tensor([[19, 13]], device="cuda", dtype=torch.int32)
    key_idx = torch.full((bsz, t_k, h_k), -1, device="cuda", dtype=torch.int64)
    for head, count in enumerate(n_valid[0].tolist()):
        key_idx[0, :count, head] = torch.arange(count, device="cuda")
    q_pos_start = torch.tensor([[5, 6, 5, 6]], device="cuda", dtype=torch.int32)
    logf_steps = -0.05 * torch.rand(bsz, 32, h_q, device="cuda", dtype=torch.float32)
    logf_cumsum = torch.cumsum(logf_steps, dim=1).requires_grad_()
    scale = dim ** -0.5

    out, log_norm = packed_causal_attention(
        q,
        k,
        v,
        key_idx=key_idx,
        q_pos_start=q_pos_start,
        scaling=scale,
        n_valid=n_valid,
        logf_cumsum=logf_cumsum,
    )
    grad_out = torch.randn_like(out)
    grad_log_norm = torch.randn_like(log_norm)
    grads = torch.autograd.grad(
        (out, log_norm),
        (q, k, v, logf_cumsum),
        (grad_out, grad_log_norm),
    )

    q_ref = q.detach().double().requires_grad_()
    k_ref = k.detach().double().requires_grad_()
    v_ref = v.detach().double().requires_grad_()
    logf_ref = logf_cumsum.detach().double().requires_grad_()
    out_ref, log_norm_ref = _packed_attention_reference(
        q_ref,
        k_ref,
        v_ref,
        key_idx,
        q_pos_start,
        logf_ref,
        scale,
    )
    ref_grads = torch.autograd.grad(
        (out_ref, log_norm_ref),
        (q_ref, k_ref, v_ref, logf_ref),
        (grad_out.double(), grad_log_norm.double()),
    )

    from tests.ops.packed_attention_reference import packed_attention_reference
    low = packed_attention_reference(q, k, v, q_pos_start, logf_cumsum, scale, key_idx,
                                     n_valid=n_valid, compute_dtype=dtype)
    low_grads = torch.autograd.grad(low, (q, k, v, logf_cumsum), (grad_out, grad_log_norm))
    precision_policy.assert_close(out.double(), out_ref, baseline=low[0], kind="forward")
    precision_policy.assert_close(log_norm.double(), log_norm_ref, kind="log")
    for actual, ref, base in zip(grads, ref_grads, low_grads):
        precision_policy.assert_close(actual.double(), ref, baseline=base, kind="backward")
    torch.testing.assert_close(
        out.float(), out_ref.float(), atol=output_tol, rtol=output_tol
    )
    torch.testing.assert_close(
        log_norm.float(), log_norm_ref.float(), atol=output_tol, rtol=output_tol
    )
    for got, expected in zip(grads[:3], ref_grads[:3]):
        torch.testing.assert_close(
            got.float(), expected.float(), atol=grad_tol, rtol=grad_tol
        )
    torch.testing.assert_close(
        grads[3].float(),
        ref_grads[3].float(),
        atol=logf_grad_tol,
        rtol=logf_grad_tol,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp32_contraction_maximum_finite_components(precision_policy):
    import triton
    import triton.language as tl
    from fla.ops.utils.dot import dot_fp32_fp32

    @triton.jit
    def contract(A, B, C):
        i = tl.arange(0, 16)
        offsets = i[:, None] * 16 + i[None, :]
        a = tl.load(A + offsets)
        b = tl.load(B + offsets)
        tl.store(C + offsets, dot_fp32_fp32(a, b))

    # The mathematical product is finite. BF16 rounding of the leading
    # component must not turn either sign of maximum-finite FP32 into infinity.
    signs = torch.ones(16, device="cuda")
    signs[8:] = -1
    a = torch.diag(signs * torch.finfo(torch.float32).max)
    b = torch.eye(16, device="cuda") * 2.0**-120
    actual = torch.empty_like(a)
    contract[(1,)](a, b, actual)
    precision_policy.assert_close(
        actual.double(), a.double() @ b.double(),
        baseline=a @ b, kind="forward",
    )


# Packed backward row precision

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_row_centering_preserves_cancellation_residual(dtype, precision_policy):
    # All numerical checks, including future cases, must honor --precision.
    out = torch.ones((3, 64), device="cuda", dtype=dtype)
    grad = torch.ones_like(out)
    out[:, 0] = 2 ** 20
    out[:, 32] = -(2 ** 20)
    grad[:, 0] = 2 ** 20
    grad[:, 32] = 2 ** 20
    row_max = torch.tensor([0.0, -float("inf"), 1.0], device="cuda")
    masked = torch.empty_like(grad)
    delta = torch.empty(3, device="cuda", dtype=torch.float32)
    _prepare_backward_rows[(1,)](
        out, grad, row_max, masked, delta, 3, 64, 64, 4, num_warps=4,
    )
    active = torch.isfinite(row_max)
    expected = (out.double() * grad.double()).sum(-1) * active
    baseline = (out.float() * grad.float()).sum(-1) * active
    precision_policy.assert_close(delta.double(), expected, baseline=baseline, kind="backward")
    assert torch.equal(masked, torch.where(active[:, None], grad, 0.0))


# Packed value probability precision

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("length", [65, 8192])
@pytest.mark.parametrize("query_heads", [1, 5])
@pytest.mark.parametrize("with_decay", [False, True])
def test_value_gradient_unequal_probability_cancellation(
    head_dim, length, query_heads, with_decay, precision_policy,
):
    # Numerical assertions, including future regressions, must honor --precision.
    q = torch.zeros((1, length, query_heads, head_dim), device="cuda", dtype=torch.bfloat16)
    q[0, :3, :, 0] = torch.tensor([-.7, .2, 1.3], device="cuda")[:, None]
    k = torch.zeros((1, 2, 1, head_dim), device="cuda", dtype=torch.bfloat16)
    k[:, 1, :, 0] = 1
    v = torch.zeros_like(k)
    for x in (q, k, v):
        x.requires_grad_()
    idx = torch.arange(2, device="cuda").view(1, 2, 1)
    pos = torch.full((1, 1), 2, device="cuda", dtype=torch.int32)
    valid = torch.full_like(pos, 2)
    log_cum = (-torch.arange(length + 2, device="cuda", dtype=torch.float32) / 32).view(1, -1, 1) if with_decay else None
    out, *_ = packed_causal_attention(q, k, v, key_idx=idx, q_pos_start=pos,
                                      n_valid=valid, scaling=1., logf_cumsum=log_cum)
    # FP64 is used only for the independent fixture/oracle. Choose three row
    # weights that nearly cancel for BOTH keys, avoiding a large dV component
    # that would conceal the error under an aggregate precision policy.
    logits = torch.stack((torch.zeros(3, device="cuda", dtype=torch.float64),
                          q[0, :3, 0, 0].detach().double()), dim=1)
    if log_cum is not None:
        # The common query-side decay cancels in normalization; use the
        # supplied key decay values rather than recomputing a different input.
        logits = logits - log_cum[0, :2, 0].double()[None, :]
    probabilities = logits.softmax(-1)
    direction = torch.linalg.cross(probabilities[:, 0], probabilities[:, 1])
    direction = direction / direction.abs().max()
    direction[0] += .003
    assert out.dtype == torch.bfloat16
    grad = torch.zeros_like(out, dtype=torch.bfloat16)
    grad[0, :3, :, 0] = direction.to(grad.dtype)[:, None]
    actual = torch.autograd.grad(out, v, grad)[0]
    refs = []
    for dtype in (torch.float64, torch.bfloat16):
        inputs = tuple(x.detach().to(dtype).requires_grad_() for x in (q, k, v))
        reference, *_ = packed_attention_reference(*inputs, pos, log_cum, 1., idx,
                                                   n_valid=valid, compute_dtype=dtype)
        refs.append(torch.autograd.grad(reference, inputs[2], grad.to(reference.dtype))[0])
    precision_policy.assert_close(actual, refs[0], baseline=refs[1], kind="backward")
