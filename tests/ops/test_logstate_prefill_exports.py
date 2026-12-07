"""Logstate prefill exports."""

import pytest
import torch
from fla.ops.ark.log_state_recurrence.chunk import chunk_log_state_fwd_blend
from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill
from fla.ops.ark.log_state_recurrence import chunk as chunk_module


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    "tokens,dimension", [(64, 16), (128, 64), (64, 128), (256, 31)]
)
@pytest.mark.parametrize("mode", ["normal", "empty", "reset", "extreme"])
@torch.inference_mode()
def test_optional_exports(tokens, dimension, mode, monkeypatch):
    monkeypatch.setenv("DEBUG_MODE", "0")
    torch.manual_seed(181)
    q = torch.randn(2, tokens, 4, dimension, device="cuda").bfloat16()
    k = torch.randn(2, tokens, 2, dimension, device="cuda").bfloat16()
    v = torch.randn_like(k).bfloat16()
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Qualified matrix GPU required")
    g = -torch.rand(2, tokens, 2, device="cuda")
    r = torch.rand_like(g) > 0.3
    attention = torch.randn_like(q, dtype=torch.float32)
    mass = torch.randn(2, tokens, 4, device="cuda")
    if mode == "empty":
        r.zero_()
        mass.fill_(-torch.inf)
    if mode == "reset":
        g[:, ::17] = -torch.inf
    if mode == "extreme":
        mass[:, ::2] = 1200
        mass[:, 1::2] = -1200
    args = (q, k, v, g, r, attention, mass)
    ref = chunk_log_state_fwd_blend(
        *args, scale=dimension**-0.5, retain_auxiliaries=False
    )
    for _ in range(2):
        got = chunk_log_state_fwd_blend(
            *args, scale=dimension**-0.5, retain_auxiliaries=False, return_linear=False
        )
        assert got[1] is None and got[2] is None
        torch.testing.assert_close(got[0], ref[0], atol=0, rtol=0)
        for a, b in zip(got[4], ref[4]):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("context", [torch.inference_mode, torch.no_grad])
def test_inference_exports_follow_debug_mode(monkeypatch, debug, context):
    import importlib

    chunk = importlib.import_module("fla.ops.ark.log_state_recurrence.chunk")
    original = chunk.chunk_log_state_fwd_blend
    observed = []

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        observed.append(result[1] is not None and result[2] is not None)
        return result

    monkeypatch.setenv("DEBUG_MODE", "1" if debug else "0")
    monkeypatch.setattr(chunk, "chunk_log_state_fwd_blend", record)
    q = torch.zeros(1, 64, 4, 16, device="cuda")
    k = torch.zeros(1, 64, 2, 16, device="cuda")
    v = torch.ones_like(k, dtype=torch.bfloat16)
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Qualified matrix GPU required")
    gate = torch.zeros(1, 64, 2, device="cuda")
    route = torch.ones_like(gate, dtype=torch.bool)
    with context():
        output, state = chunk.normalized_ark_log_feature_prefill(
            q, k, v, gate, route, torch.ones_like(q), torch.zeros_like(q[..., 0]),
            scale=0.25, layer_idx=0, strict_positive=True, output_final_state=True,
        )
    assert observed == [debug]
    assert torch.isfinite(output).all() and torch.isfinite(state.mean).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("value_dtype", [torch.bfloat16, pytest.param(torch.float32, marks=pytest.mark.xfail(reason="FP32 values are outside the production mixed-precision regime"))])
def test_training_omits_unused_mean_and_preserves_backward(monkeypatch, debug, value_dtype):
    import importlib
    chunk = importlib.import_module("fla.ops.ark.log_state_recurrence.chunk")
    monkeypatch.setenv("DEBUG_MODE", "1" if debug else "0")
    original = chunk.chunk_log_state_fwd_blend
    observed = []
    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        observed.append(result)
        return result
    monkeypatch.setattr(chunk, "chunk_log_state_fwd_blend", record)
    q = torch.zeros(1, 64, 2, 16, device="cuda", requires_grad=True)
    k = torch.zeros_like(q, requires_grad=True)
    v = torch.ones_like(q, dtype=value_dtype, requires_grad=True)
    gate = torch.zeros_like(q[..., 0], requires_grad=True)
    route = torch.ones_like(gate, dtype=torch.int32)
    attention = torch.ones_like(q, requires_grad=True)
    mass = torch.zeros_like(gate, requires_grad=True)
    output = chunk.normalized_ark_log_feature_prefill(
        q, k, v, gate, route, attention, mass, scale=0.25, layer_idx=0,
    )
    assert (observed[0].linear_mean is not None) == debug
    assert observed[0].linear_log is not None
    assert observed[0].route.dtype == torch.bool
    output.sum().backward()
    for x in (q, k, v, gate, attention, mass):
        assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("value_dtype", [torch.bfloat16, pytest.param(torch.float32, marks=pytest.mark.xfail(reason="FP32 values are outside the production mixed-precision regime"))])
def test_prefill_compiled_autograd_contract(compiled, value_dtype):
    from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill
    fn = normalized_ark_log_feature_prefill
    if compiled:
        fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
    q = torch.zeros(1, 65, 2, 16, device="cuda", requires_grad=True)
    k = torch.zeros_like(q, requires_grad=True)
    v = torch.ones_like(q, dtype=value_dtype, requires_grad=True)
    gate = torch.zeros_like(q[..., 0], requires_grad=True)
    route = torch.ones_like(gate, dtype=torch.bool)
    out = fn(q, k, v, gate, route, torch.ones_like(q), torch.zeros_like(gate),
             scale=0.25, layer_idx=0)
    out.sum().backward()
    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q,k,v,gate))


def inputs(t):
    return [torch.randn(1, t, 2, 16, device='cuda', requires_grad=True),
            torch.randn(1, t, 1, 16, device='cuda', requires_grad=True),
            torch.randn(1, t, 1, 16, device='cuda', dtype=torch.bfloat16, requires_grad=True),
            (-torch.rand(1, t, 1, device='cuda')).requires_grad_(),
            torch.ones(1, t, 1, device='cuda', dtype=torch.bool),
            torch.randn(1, t, 2, 16, device='cuda', dtype=torch.bfloat16, requires_grad=True),
            torch.randn(1, t, 2, device='cuda', requires_grad=True)]


@pytest.mark.parametrize('t', [64, 128])
@pytest.mark.parametrize('compiled', [False, True])
def test_optional_final_state_matches_cached_backward(t, compiled):
    args = inputs(t)
    fn = normalized_ark_log_feature_prefill
    if compiled:
        fn = torch.compile(fn, fullgraph=True)
    expected, state = fn(*args, scale=.25, layer_idx=0, output_final_state=True)
    actual = fn(*args, scale=.25, layer_idx=0, output_final_state=False)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    g = torch.randn_like(actual)
    leaves = [x for x in args if x.requires_grad]
    want = torch.autograd.grad(expected, leaves, g)
    got = torch.autograd.grad(actual, leaves, g)
    for a,b in zip(got,want):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    assert all(torch.isfinite(x).all() for x in state)


@pytest.mark.parametrize('t', [64, 128])
def test_training_workspace_retention(t, monkeypatch):
    seen = []
    def check_grad_outputs(grad_outputs):
        unused = grad_outputs[1:]
        seen.append(unused)
        assert all(g is None for g in unused)
    args = inputs(t)
    saved = []
    def pack(x):
        saved.append(x)
        return x
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x:x):
        out = torch.ops.ark.log_feature_matrix_prefill_fwd(*args,.25,0,True,False)
    assert out[1:3] == (None,None)
    if t > 64:
        assert out[4:8] == (None,None,None,None)
        assert not any(x.ndim == 5 for x in saved)
    else:
        assert all(x is not None for x in out[4:8])
    out[0].grad_fn.register_prehook(check_grad_outputs)
    out[0].sum().backward()
    assert len(seen) == 1

@pytest.mark.parametrize('context', [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize('batch_budget', [64, 131072])
def test_inference_without_final_state(context, batch_budget, monkeypatch):
    monkeypatch.setattr(chunk_module, '_MAX_BATCH_TOKENS', batch_budget)
    args = [x.detach().repeat(3,*([1]*(x.ndim-1))) for x in inputs(128)]
    with context():
        expected, _ = normalized_ark_log_feature_prefill(*args,scale=.25,layer_idx=0,output_final_state=True)
        actual = normalized_ark_log_feature_prefill(*args,scale=.25,layer_idx=0)
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("context", [torch.inference_mode, torch.no_grad])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("length", [1, 64, 65, 256])
@pytest.mark.parametrize("batch_budget", [128, 131072])
def test_inference_matches_custom_op_and_owns_outputs(
    monkeypatch, dtype, length, batch_budget, context
):
    monkeypatch.setattr(chunk_module, "_MAX_BATCH_TOKENS", batch_budget)
    with context():
        batch = 3
        args = [
            torch.randn(batch, length, 4, 16, device="cuda"),
            torch.randn(batch, length, 2, 16, device="cuda"),
            torch.randn(batch, length, 2, 16, device="cuda", dtype=dtype),
            -torch.rand(batch, length, 2, device="cuda"),
            torch.randint(0, 2, (batch, length, 2), device="cuda"),
            torch.randn(batch, length, 4, 16, device="cuda", dtype=dtype),
            torch.zeros(batch, length, 4, device="cuda"),
        ]
        args[3][:, length // 2] = -float("inf")
        kw = dict(
            scale=0.25, layer_idx=0, output_final_state=True, strict_positive=False
        )
        held = []
        for _ in range(2):
            args[0].normal_()
            args[2].normal_()
            with torch.inference_mode(False), torch.enable_grad():
                expected, expected_state = normalized_ark_log_feature_prefill(
                    *args, **kw
                )
            actual, actual_state = normalized_ark_log_feature_prefill(*args, **kw)
            for a, b in zip((actual, *actual_state), (expected, *expected_state)):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
                held.append((a, a.clone()))
        for actual, saved in held:
            torch.testing.assert_close(actual, saved, atol=0, rtol=0)


def test_matrix_double_backward_remains_unsupported():
    args = inputs(64)
    out = normalized_ark_log_feature_prefill(*args, scale=.25)
    (gradient,) = torch.autograd.grad(out.sum(), args[2], create_graph=True)
    with pytest.raises(RuntimeError, match="no autograd formula"):
        torch.autograd.grad(gradient.sum(), args[2], allow_unused=True)
