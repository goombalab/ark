"""Packed Q views retain storage and the contiguous GLA numerical contract."""
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from fla.ops.gla import chunk_gla, fused_recurrent_gla
from tests.ark_execution import ArkExecution


OPERATORS = {"chunk": chunk_gla, "recurrent": fused_recurrent_gla}


def _inputs(batch=2, tokens=17, key=17, *, varlen=False, dtype=torch.bfloat16):
    torch.manual_seed(913)
    batch = 1 if varlen else batch
    heads, value = 2, 19
    # Nonzero storage offset, row padding, and independent batch padding.
    backing = torch.randn(batch, tokens + 1, heads * key + 19, device="cuda", dtype=dtype)
    q = backing[:, :tokens, 7:7 + heads * key].view(batch, tokens, heads, key).detach().requires_grad_()
    k = (torch.randn_like(q, memory_format=torch.contiguous_format) * .1).requires_grad_()
    v = (torch.randn(batch, tokens, heads, value, device="cuda", dtype=dtype) * .1).requires_grad_()
    g = (-torch.rand(batch, tokens, heads, key, device="cuda") * .1 - .01).requires_grad_()
    cu = torch.tensor([0, 1, tokens // 2, tokens], device="cuda", dtype=torch.int32) if varlen else None
    state = (torch.randn(3 if varlen else batch, heads, key, value, device="cuda") * .1).requires_grad_()
    return (q, k, v, g, state), cu


def _call(name, inputs, cu=None, *, reverse=False):
    q, k, v, g, state = inputs
    kwargs = dict(initial_state=state, output_final_state=True, cu_seqlens=cu)
    if name == "recurrent":
        kwargs["reverse"] = reverse
    return OPERATORS[name](q, k, v, g, **kwargs)


def _reference(inputs, cu=None, *, reverse=False):
    q, k, v, g, initial = inputs
    ends = [0, q.shape[1]] if cu is None else cu.cpu().tolist()
    outputs, states = [], []
    for batch in range(q.shape[0]):
        sequences = range(len(ends) - 1)
        for seq in sequences:
            start, end = ends[seq:seq + 2]
            state = initial[batch if cu is None else seq]
            pieces = []
            indices = range(end - 1, start - 1, -1) if reverse else range(start, end)
            for t in indices:
                state = state * g[batch, t].exp()[..., None] + k[batch, t, ..., None] * v[batch, t, :, None, :]
                pieces.append((state * (q[batch, t] * q.shape[-1] ** -.5)[..., None]).sum(-2))
            outputs.append(torch.stack(pieces[::-1] if reverse else pieces))
            states.append(state)
    output = torch.cat(outputs).unsqueeze(0) if cu is not None else torch.stack(outputs)
    return output, torch.stack(states)


class _RecordQCopies(TorchDispatchMode):
    def __init__(self, q):
        self.pointer = q.data_ptr()
        self.copies = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.clone.default and args[0].data_ptr() == self.pointer:
            self.copies.append(func)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("name", OPERATORS)
@pytest.mark.parametrize("varlen", [False, True])
def test_packed_q_is_saved_without_copy(name, varlen):
    inputs, cu = _inputs(varlen=varlen)
    q = inputs[0]
    assert not q.is_contiguous()
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda tensor: saved.append(tensor) or tensor, lambda tensor: tensor):
        _call(name, inputs, cu)
    assert any(tensor is q for tensor in saved), "GLA saved a materialized Q instead of its packed view"
    trace = _RecordQCopies(q)
    with torch.no_grad(), trace:
        _call(name, inputs, cu)
    assert not trace.copies, "GLA inference silently materialized packed Q"


@pytest.mark.parametrize("name", OPERATORS)
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("tokens,key", [(17, 17), (65, 64), (17, 257)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_packed_q_matches_contiguous_forward_and_backward(name, varlen, tokens, key, dtype, precision_policy):
    inputs, cu = _inputs(tokens=tokens, key=key, varlen=varlen, dtype=dtype)
    contiguous = tuple(tensor.detach().contiguous().requires_grad_() for tensor in inputs)
    expected = _call(name, contiguous, cu)
    actual = _call(name, inputs, cu)
    cotangents = tuple(torch.randn_like(tensor) for tensor in expected)
    expected_grads = torch.autograd.grad(expected, contiguous, cotangents)
    actual_grads = torch.autograd.grad(actual, inputs, cotangents)
    # Addressing must not change any arithmetic or reduction order.
    for reference, result in zip((*expected, *expected_grads), (*actual, *actual_grads)):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)
    oracle_inputs = tuple(tensor.detach().double().requires_grad_() for tensor in inputs)
    oracle = _reference(oracle_inputs, cu)
    oracle_grads = torch.autograd.grad(oracle, oracle_inputs, tuple(tensor.double() for tensor in cotangents))
    # Final-state representation is pinned bitwise above. The existing chunk
    # state algorithm is not an FP64-state implementation; its independent
    # forward/backward criteria are checked without changing that contract.
    for index, (reference, baseline, result) in enumerate(zip((oracle[0], *oracle_grads), (expected[0], *expected_grads), (actual[0], *actual_grads))):
        kind = "forward" if index == 0 else "backward"
        precision_policy.assert_close(result.double(), reference, kind=kind, baseline=baseline.double())


@pytest.mark.parametrize("varlen", [False, True])
def test_packed_q_recurrent_reverse(varlen):
    inputs, cu = _inputs(varlen=varlen)
    contiguous = tuple(tensor.detach().contiguous().requires_grad_() for tensor in inputs)
    expected = _call("recurrent", contiguous, cu, reverse=True)
    actual = _call("recurrent", inputs, cu, reverse=True)
    cotangents = tuple(torch.randn_like(tensor) for tensor in expected)
    expected_grads = torch.autograd.grad(expected, contiguous, cotangents)
    actual_grads = torch.autograd.grad(actual, inputs, cotangents)
    for reference, result in zip((*expected, *expected_grads), (*actual, *actual_grads)):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)


# chunk_gla deliberately disables Dynamo; its partial compilation covers the
# surrounding graph. Fullgraph coverage applies to the traceable recurrent op.
MODE_CASES = [(name, mode) for name in OPERATORS for mode in ("eager", "compiled", "cuda_graph", "compiled_cuda_graph")]
MODE_CASES += [("recurrent", mode) for mode in ("fullgraph", "fullgraph_cuda_graph")]


@pytest.mark.parametrize("name,mode", MODE_CASES)
def test_packed_q_execution_modes(name, mode):
    import torch._functorch.config
    # Each case owns a distinct recording backend, as in ark_execution fixture.
    torch._dynamo.reset()
    torch._functorch.config.backward_pass_autocast = "off"
    inputs, _ = _inputs(tokens=17, key=17)
    execution = ArkExecution(mode)
    # The surrounding multiply makes chunk's documented graph break explicit.
    def operation(*args):
        output, state = _call(name, args)
        return output * 1, state * 1
    for _ in range(3):
        torch.autograd.grad(operation(*inputs), inputs, tuple(torch.ones_like(t) for t in operation(*inputs)))
    run = execution.operator(operation, inputs)
    for _ in range(2):
        reference_inputs = tuple(tensor.detach().contiguous().requires_grad_() for tensor in inputs)
        expected = operation(*reference_inputs)
        actual = run(*inputs)
        cotangents = tuple(torch.ones_like(tensor) for tensor in expected)
        expected_grads = torch.autograd.grad(expected, reference_inputs, cotangents)
        actual_grads = torch.autograd.grad(actual, inputs, cotangents)
        for reference, result in zip((*expected, *expected_grads), (*actual, *actual_grads)):
            torch.testing.assert_close(result, reference, atol=0, rtol=0)
        with torch.no_grad():
            for tensor in inputs:
                tensor.mul_(.75)
    if execution.compiled:
        assert execution.compilations > 0
    if execution.captured:
        assert execution.calls == 2


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_packed_q_inplace_decode_preserves_view(dtype):
    inputs, _ = _inputs(tokens=1, dtype=dtype)
    q, k, v, g, initial = inputs
    state = initial.clone()
    expected, expected_state = fused_recurrent_gla(q.contiguous(), k, v, g, initial_state=initial, output_final_state=True)
    trace = _RecordQCopies(q)
    with trace:
        actual, final = fused_recurrent_gla(q, k, v, g, initial_state=state, output_final_state=True, inplace_state=True)
    assert not trace.copies, "In-place decode silently materialized packed Q"
    assert final is state
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(state, expected_state, atol=0, rtol=0)


@pytest.mark.parametrize("name", OPERATORS)
@pytest.mark.parametrize("layout", ["head_padding", "transposed_head_time", "feature_stride"])
def test_q_layout_and_other_input_guards(name, layout):
    inputs, _ = _inputs(tokens=17, key=17)
    q, *others = inputs
    batch, tokens, heads, key = q.shape
    if layout == "head_padding":
        q = torch.randn(batch, tokens, heads, key + 3, device=q.device, dtype=q.dtype)[..., :key]
    elif layout == "transposed_head_time":
        q = torch.randn(batch, heads, tokens, key, device=q.device, dtype=q.dtype).transpose(1, 2)
    else:
        q = torch.randn(batch, tokens, heads, key * 2, device=q.device, dtype=q.dtype)[..., ::2]
    # The relaxed Q guard must retain the old copy contract for other tensors.
    others = [torch.stack((tensor, tensor), -1)[..., 0].detach().requires_grad_() for tensor in others]
    inputs = (q.detach().requires_grad_(), *others)
    contiguous = tuple(tensor.detach().contiguous().requires_grad_() for tensor in inputs)
    expected = _call(name, contiguous)
    actual = _call(name, inputs)
    cotangents = tuple(torch.randn_like(tensor) for tensor in expected)
    expected_grads = torch.autograd.grad(expected, contiguous, cotangents)
    actual_grads = torch.autograd.grad(actual, inputs, cotangents)
    for index, (reference, result) in enumerate(zip((*expected, *expected_grads), (*actual, *actual_grads))):
        torch.testing.assert_close(result, reference, atol=0, rtol=0, msg=lambda message: f"output/state/gradient index {index}: {message}")


@pytest.mark.parametrize("name", OPERATORS)
def test_packed_q_without_recurrent_state(name):
    inputs, _ = _inputs()
    packed = inputs[:4]
    contiguous = tuple(tensor.detach().contiguous().requires_grad_() for tensor in packed)
    expected, expected_state = OPERATORS[name](*contiguous)
    actual, actual_state = OPERATORS[name](*packed)
    assert expected_state is actual_state is None
    cotangent = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, contiguous, cotangent)
    actual_grads = torch.autograd.grad(actual, packed, cotangent)
    for reference, result in zip((expected, *expected_grads), (actual, *actual_grads)):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["compiled", "cuda_graph", "compiled_cuda_graph", "fullgraph", "fullgraph_cuda_graph"])
def test_packed_q_variable_length_replay(mode):
    import torch._functorch.config
    # Each case owns a distinct recording backend, as in ark_execution fixture.
    torch._dynamo.reset()
    torch._functorch.config.backward_pass_autocast = "off"
    inputs, cu = _inputs(varlen=True)
    execution = ArkExecution(mode)
    def operation(q, k, v, g, state, offsets):
        return _call("recurrent", (q, k, v, g, state), offsets)
    for _ in range(3):
        result = operation(*inputs, cu)
        torch.autograd.grad(result, inputs, tuple(torch.ones_like(tensor) for tensor in result))
    run = execution.operator(operation, (*inputs, cu))
    for iteration in range(2):
        reference_inputs = tuple(tensor.detach().contiguous().requires_grad_() for tensor in inputs)
        expected = operation(*reference_inputs, cu)
        actual = run(*inputs, cu)
        cotangents = tuple(torch.ones_like(tensor) for tensor in expected)
        expected_grads = torch.autograd.grad(expected, reference_inputs, cotangents)
        actual_grads = torch.autograd.grad(actual, inputs, cotangents)
        for reference, result in zip((*expected, *expected_grads), (*actual, *actual_grads)):
            torch.testing.assert_close(result, reference, atol=0, rtol=0)
        if iteration == 0:
            with torch.no_grad():
                for tensor in inputs:
                    tensor.mul_(.75)
                cu.copy_(torch.tensor([0, 2, 10, 17], device=cu.device, dtype=cu.dtype))
