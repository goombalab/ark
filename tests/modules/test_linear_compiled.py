"""Compiled Linear outputs, gradients and storage ownership."""

import copy
import pytest
import torch
from torch import nn
from fla.modules.linear import Linear
from fla.modules.linear import Projection
from tests.ark_execution_modes import MODES
from tests.ark_execution_modes import TrainingExecution
import torch.nn.functional as F
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd

# Packed linear compiler gradients

@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch,tokens", [(1, 1), (2, 17)])
@pytest.mark.parametrize("padded_bias", [False, True])
@pytest.mark.parametrize("case", ["all", "unused", "frozen", "detached", "detached_only", "contiguous"])
def test_compiled_projection_gradients(mode, input_dtype, batch, tokens, padded_bias, case, precision_policy):
    torch.manual_seed(827)
    widths = {"q": 64, "k": 32 if padded_bias else 64}
    module = Linear({name: Projection(64, width, bias=padded_bias)
                     for name, width in widths.items()}, device="cuda")
    if case == "frozen":
        module.q.weight.requires_grad_(False)
    native = nn.ModuleDict({name: nn.Linear(64, width, bias=padded_bias, device="cuda")
                            for name, width in widths.items()})
    native.load_state_dict(module.state_dict())
    native.q.weight.requires_grad_(case != "frozen")
    reference = copy.deepcopy(native).double()
    selected = ("k",) if case == "unused" else ("q",) if case == "detached_only" else ("q", "k")
    detach = "k" if case == "detached" else "q" if case == "detached_only" else None
    contiguous = ("q",) if case == "contiguous" else ()
    x = torch.randn(batch, tokens, 128, device="cuda", dtype=input_dtype)[..., ::2].requires_grad_()
    parameters = tuple(p for p in module.parameters() if p.requires_grad)

    def forward(value):
        outputs = module(value, detach_input=detach, contiguous_outputs=contiguous)
        return tuple(outputs[name] for name in selected)

    run = TrainingExecution(forward, (x,), parameters, mode)
    pointers = tuple(p.data_ptr() for p in module.parameters())
    for change in (.01, -.02):
        with torch.no_grad():
            x.add_(change)
            for parameter in module.parameters():
                parameter.add_(change)
        native.load_state_dict(module.state_dict())
        reference.load_state_dict(module.state_dict())
        xb = x.detach().clone().requires_grad_()
        xr = x.detach().double().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            low = tuple(native[name](xb.detach() if name == detach else xb) for name in selected)
        target = tuple(reference[name](xr.detach() if name == detach else xr) for name in selected)
        baseline_gradients = torch.autograd.grad(
            low, (xb, *(p for p in native.parameters() if p.requires_grad)),
            tuple(torch.ones_like(y) for y in low), allow_unused=True,
        )
        reference_gradients = torch.autograd.grad(
            target, (xr, *(p for p in reference.parameters() if p.requires_grad)),
            tuple(torch.ones_like(y) for y in target), allow_unused=True,
        )
        for category, actual, expected, baseline in zip(
            ("forward", "backward"), run.run(), (target, reference_gradients), (low, baseline_gradients),
        ):
            for value, wanted, rounded in zip(actual, expected, baseline):
                assert (value is None) == (wanted is None)
                if value is not None:
                    precision_policy.assert_close(value.double(), wanted.double(),
                                                  baseline=rounded.double(), kind=category)
        assert pointers == tuple(p.data_ptr() for p in module.parameters())


@pytest.mark.parametrize("tokens", [1, 17])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
def test_compiled_eager_backend_keeps_outputs_independent(tokens, input_dtype):
    module = Linear({"q": Projection(64, 64), "k": Projection(64, 64)}, device="cuda")
    x = torch.randn(1, tokens, 64, device="cuda", dtype=input_dtype, requires_grad=True)
    def forward(value):
        return tuple(module(value).values())
    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = forward(x)
        actual = compiled(x)
    for value, target in zip(actual, expected):
        torch.testing.assert_close(value, target, rtol=0, atol=0)
    gradients = torch.autograd.grad(actual, (x, *module.parameters()),
                                    tuple(torch.ones_like(value) for value in actual))
    assert all(torch.isfinite(value).all() for value in gradients)


# Packed linear compiler outputs

def _capture_aot_forward(forward):
    graphs = []

    def compiler(graph, example_inputs):
        graphs.append(graph)
        return make_boxed_func(graph.forward)

    return torch.compile(forward, backend=aot_autograd(fw_compiler=compiler), fullgraph=True), graphs


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason='packed AMP projection execution requires Hopper')
@pytest.mark.parametrize("arity", [1, 2, 3, 5, 9])
@pytest.mark.parametrize("tokens", [1, 17, 1023, 1024, 1025])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("aligned", [False, True])
def test_packed_outputs_capture_one_launch_and_own_storage(arity, tokens, bias, aligned, precision_policy):
    torch.compiler.reset()
    torch.manual_seed(1103)
    widths = [(1024 if aligned else 1024 + i) if tokens >= 1023
              else (64 if aligned else i + 1) for i in range(arity)]
    module = Linear({f"p{i}": Projection(64, width, bias=bias)
                     for i, width in enumerate(widths)}, device="cuda")
    x = torch.randn(1, tokens, 128, device="cuda")[..., ::2].requires_grad_()
    if bias:
        with torch.no_grad():
            x.zero_()
            x[..., :2] = 1
            for child in module.children():
                child.weight.zero_()
                child.weight[:, 0] = 1000
                child.weight[:, 1] = 1
                child.bias.fill_(-1000)
    addresses = tuple(p.data_ptr() for p in module.parameters())

    def forward(value):
        return tuple(module(value).values())

    compiled, graphs = _capture_aot_forward(forward)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = forward(x)
        actual = compiled(x)
        baseline = tuple(F.linear(x, child.weight, child.bias) for child in module.children())
    if precision_policy.name == "fixed-budget":
        # Match FLA's BF16 operands, but use FP64 arithmetic so native BF16
        # bias-cancellation errors cannot weaken the independent oracle.
        reference = tuple(F.linear(x.bfloat16().double(), child.weight.bfloat16().double(),
                                   None if child.bias is None else child.bias.bfloat16().double())
                          for child in module.children())
    else:
        reference = tuple(F.linear(x.double(), child.weight.double(),
                                   None if child.bias is None else child.bias.double())
                          for child in module.children())
    for value, eager, oracle, low in zip(actual, expected, reference, baseline):
        torch.testing.assert_close(value, eager, atol=0, rtol=0)
        precision_policy.assert_close(value.double(), oracle.double(), baseline=low.double(), kind="forward")
        assert value.is_contiguous() and value.dtype == torch.bfloat16
        if bias:
            # Exact dot 1001 and bias -1000 must cancel before BF16 rounding.
            assert torch.equal(value, torch.ones_like(value))
    launches = [node for graph in graphs for node in graph.graph.nodes
                if "triton_kernel_wrapper" in str(node.target)]
    assert len(launches) == 1
    assert len({value.untyped_storage().data_ptr() for value in actual}) == arity
    forbidden = {x.untyped_storage().data_ptr(), *(p.untyped_storage().data_ptr() for p in module.parameters())}
    assert not forbidden.intersection(value.untyped_storage().data_ptr() for value in actual)
    assert addresses == tuple(p.data_ptr() for p in module.parameters())
    assert all(p.dtype == torch.float32 for p in module.parameters())
    if arity > 1:
        before = actual[0].clone()
        with torch.no_grad():
            actual[-1].zero_()
        torch.testing.assert_close(actual[0], before, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason='packed AMP projection execution requires Hopper')
@pytest.mark.parametrize("tokens", [1, 17])
def test_fp32_last_preserves_compiled_output_precision(tokens, precision_policy):
    torch.compiler.reset()
    module = Linear({"first": Projection(64, 3, bias=True),
                     "last": Projection(64, 5, bias=True, amp_output_dtype=torch.float32)}, device="cuda")
    x = torch.randn(1, tokens, 64, device="cuda", requires_grad=True)

    def forward(value):
        return tuple(module(value).values())

    compiled = torch.compile(forward, fullgraph=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = forward(x)
        actual = compiled(x)
        baseline = tuple(F.linear(x, child.weight, child.bias) for child in module.children())
    if precision_policy.name == "fixed-budget":
        # FP32 output retains the result of arithmetic on BF16-rounded operands.
        reference = tuple(F.linear(x.bfloat16().double(), child.weight.bfloat16().double(), child.bias.bfloat16().double())
                          for child in module.children())
    else:
        reference = tuple(F.linear(x.double(), child.weight.double(), child.bias.double())
                          for child in module.children())
    assert [value.dtype for value in actual] == [torch.bfloat16, torch.float32]
    for value, eager, oracle, low in zip(actual, expected, reference, baseline):
        torch.testing.assert_close(value, eager, atol=0, rtol=0)
        precision_policy.assert_close(value.double(), oracle.double(), baseline=low.double(), kind="forward")
