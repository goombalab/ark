"""Native Linear projections with strided inputs: arithmetic, hooks, overrides and replay."""

import pytest
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch._subclasses.fake_tensor import FakeTensorMode
from fla.modules.linear import Linear
from fla.modules.linear import Projection
from tests.ark_execution_modes import MODES
from tests.ark_execution_modes import TrainingExecution
from tests.models.test_ark_inference_execution_modes import InferenceExecution
from contextlib import nullcontext
from torch.utils._python_dispatch import TorchDispatchMode

# Linear native overrides

class _CudaMetadataTensor(torch.Tensor):
    # Exercise the CUDA eligibility branch with CPU storage; F.linear is
    # intercepted before any numerical operation in these protocol tests.
    @property
    def is_cuda(self):
        return True

    __torch_function__ = torch._C._disabled_torch_function_impl


class _InputOverride(_CudaMetadataTensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is F.linear:
            return {"replacement": args[0]}
        return torch.Tensor.__torch_function__.__func__(cls, func, types, args, kwargs or {})


class _ParameterOverride(torch.nn.Parameter):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is F.linear:
            return {"replacement": args[0]}
        return super().__torch_function__(func, types, args, kwargs or {})


class _LinearMode(TorchFunctionMode):
    def __init__(self, cpu_metadata=False):
        self.cpu_metadata = cpu_metadata

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if self.cpu_metadata and getattr(func, "__self__", None) is torch.Tensor.is_cuda:
            return True
        if func is F.linear:
            return {"replacement": args[0]}
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("override", ["mode", "input", "weight", "bias"])
@torch.inference_mode()
def test_native_gate_overrides_keep_original_operand_and_replacement(override):
    gate = Linear({"output": Projection(16, 64, bias=True)}, pack=False,
                  device="cpu", dtype=torch.bfloat16).eval()
    x = torch.empty(2, 17, 113, dtype=torch.bfloat16)[..., 13:29]
    if override == "mode":
        assert not gate.requires_contiguous_input
        with _LinearMode(cpu_metadata=True):
            expected = gate.output(x)
            actual = gate(x)["output"]
            assert gate.requires_contiguous_input
        assert not gate.requires_contiguous_input
    else:
        x = x.as_subclass(_InputOverride if override == "input" else _CudaMetadataTensor)
        if override in ("weight", "bias"):
            setattr(gate.output, override, _ParameterOverride(getattr(gate.output, override).detach()))
            assert gate.requires_contiguous_input
        expected = gate.output(x)
        actual = gate(x)["output"]
    assert set(actual) == set(expected) == {"replacement"}
    assert actual["replacement"] is expected["replacement"] is x


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FakeTensor metadata requires CUDA")
def test_native_gate_mode_keeps_cuda_fake_operand():
    with FakeTensorMode(), torch.inference_mode():
        gate = Linear({"output": Projection(16, 64, bias=True)}, pack=False,
                      device="cuda", dtype=torch.bfloat16).eval()
        x = torch.empty(2, 17, 113, device="cuda", dtype=torch.bfloat16)[..., 13:29]
        with _LinearMode():
            expected = gate.output(x)
            actual = gate(x)["output"]
            assert gate.requires_contiguous_input
        assert actual["replacement"] is expected["replacement"] is x
        assert not gate.requires_contiguous_input


# Linear strided gate

def gate_and_packed_input(batch, tokens):
    gate = Linear({"output": Projection(16, 64, bias=True)}, pack=False,
                  device="cuda", dtype=torch.bfloat16).eval()
    backing = torch.zeros(batch, tokens, 113, device="cuda", dtype=torch.bfloat16)
    x = backing[..., 13:29]
    x[..., :2] = 1
    with torch.no_grad():
        gate.output.weight.zero_()
        gate.output.weight[:, 0] = 1000
        gate.output.weight[:, 1] = 1
        gate.output.bias.fill_(-1000)
    return gate, x


@pytest.mark.parametrize("batch,tokens", [(1, 1), (2, 17), (2, 128)])
@torch.inference_mode()
def test_strided_gate_keeps_native_bias_before_rounding(batch, tokens):
    gate, x = gate_and_packed_input(batch, tokens)
    view = x.view(-1, x.shape[-1])
    assert view.data_ptr() == x.data_ptr()
    assert view.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    expected = gate.output(x.contiguous())
    assert torch.equal(expected, torch.ones_like(expected))
    actual = gate(x)["output"]
    assert torch.equal(actual, expected)


@torch.inference_mode()
def test_strided_gate_native_projection_has_no_input_copy():
    gate, x = gate_and_packed_input(2, 128)
    for _ in range(3):
        gate(x)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = gate(x)["output"]
    operations = {event.key: event.count for event in profile.key_averages()}
    assert operations.get("aten::addmm", 0) == 1
    assert not any(operations.get(name, 0) for name in
                   ("aten::clone", "aten::contiguous", "aten::_to_copy", "aten::copy_"))
    assert torch.equal(result, torch.ones_like(result))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("batch,tokens", [(1, 1), (2, 17)])
@torch.inference_mode()
def test_strided_gate_inference_across_execution_modes(mode, batch, tokens):
    gate, x = gate_and_packed_input(batch, tokens)
    run = InferenceExecution(lambda: gate(x)["output"], mode)
    pointers = tuple(p.data_ptr() for p in gate.parameters())
    for change in (.01, -.02):
        x.add_(change)
        gate.output.bias.add_(change)
        expected = gate.output(x.contiguous())
        torch.testing.assert_close(run.run(), expected, rtol=0, atol=0)
        assert pointers == tuple(p.data_ptr() for p in gate.parameters())


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
def test_strided_gate_autocast_gradients(mode, input_dtype, precision_policy):
    gate = Linear({"output": Projection(16, 64, bias=True)}, pack=False,
                  device="cuda").train()
    with torch.no_grad():
        gate.output.weight.zero_()
        gate.output.weight[:, 0] = 1000
        gate.output.weight[:, 1] = 1
        gate.output.bias.fill_(-1000)
    backing = torch.zeros(2, 17, 113, device="cuda", dtype=input_dtype)
    x = backing[..., 13:29]
    x[..., :2] = 1
    x.requires_grad_()
    # Both policies use FP64 arithmetic. FLA rounds operands to BF16 first;
    # FA retains the original values and measures the total AMP error.
    reference = torch.nn.Linear(16, 64, bias=True, device="cuda", dtype=torch.float64)
    reference.load_state_dict(gate.output.state_dict())
    run = TrainingExecution(lambda value: (gate(value)["output"],), (x,),
                            tuple(gate.parameters()), mode)
    for change in (.01, -.02):
        with torch.no_grad():
            x.add_(change)
        xr = x.detach().double().requires_grad_()
        xb = x.detach().contiguous().requires_grad_()
        if precision_policy.name == "fixed-budget":
            target = F.linear(xr.bfloat16().double(), reference.weight.bfloat16().double(),
                              reference.bias.bfloat16().double())
        else:
            target = reference(xr)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            baseline = gate.output(xb)
        targets = torch.autograd.grad(target, (xr, *reference.parameters()), torch.ones_like(target))
        baselines = torch.autograd.grad(baseline, (xb, *gate.parameters()), torch.ones_like(baseline))
        outputs, gradients = run.run()
        precision_policy.assert_close(outputs[0].double(), target.double(),
                                      baseline=baseline.double(), kind="forward")
        for actual, expected, rounded in zip(gradients, targets, baselines):
            precision_policy.assert_close(actual.double(), expected.double(),
                                          baseline=rounded.double(), kind="backward")


@torch.inference_mode()
def test_strided_gate_preserves_native_child_hooks():
    gate, x = gate_and_packed_input(2, 17)
    calls = []
    expected = gate.output(x) + 1

    def before(module, args):
        assert args[0] is x
        calls.append(("before", args[0].shape))

    def after(module, args, result):
        calls.append(("after", result.shape))
        return result + 1

    handles = [gate.output.register_forward_pre_hook(before),
               gate.output.register_forward_hook(after)]
    try:
        actual = gate(x)["output"]
    finally:
        for handle in handles:
            handle.remove()
    assert calls == [("before", x.shape), ("after", torch.Size((2, 17, 64)))]
    assert torch.equal(actual, expected)


@torch.inference_mode()
def test_strided_gate_preserves_hook_replacement_result():
    gate, x = gate_and_packed_input(2, 17)
    expected = gate.output(x)[..., :3]
    handle = gate.output.register_forward_hook(
        lambda module, args, result: {"gate": result[..., :3]},
    )
    try:
        result = gate(x)["output"]
    finally:
        handle.remove()
    assert set(result) == {"gate"}
    assert result["gate"].shape == (2, 17, 3)
    assert torch.equal(result["gate"], expected)


@torch.inference_mode()
def test_strided_gate_hook_keeps_input_alias_and_mutation():
    gate, x = gate_and_packed_input(2, 17)
    original = x.clone()

    def before(module, args):
        assert args[0] is x
        assert args[0].stride() == x.stride()
        args[0].add_(1)

    handle = gate.output.register_forward_pre_hook(before)
    try:
        assert gate.requires_contiguous_input
        actual = gate(x)["output"]
    finally:
        handle.remove()
    assert not gate.requires_contiguous_input
    torch.testing.assert_close(x, original + 1, rtol=0, atol=0)
    torch.testing.assert_close(actual, gate.output(x), rtol=0, atol=0)


@torch.inference_mode()
def test_strided_gate_uses_live_parameter_output_width():
    gate, x = gate_and_packed_input(2, 17)
    gate.output.weight = torch.nn.Parameter(gate.output.weight[:7].clone())
    gate.output.bias = torch.nn.Parameter(gate.output.bias[:7].clone())
    expected = gate.output(x.contiguous())
    actual = gate(x)["output"]
    assert actual.shape == (2, 17, 7)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("owner", [False, True])
def test_strided_gate_layout_requirement_tracks_live_hooks(owner):
    gate, _ = gate_and_packed_input(2, 17)
    assert not gate.requires_contiguous_input
    module = gate if owner else gate.output
    handle = module.register_forward_pre_hook(lambda module, args: None)
    try:
        assert gate.requires_contiguous_input
    finally:
        handle.remove()
    assert not gate.requires_contiguous_input


@pytest.mark.parametrize("observable", ["override", "parametrization", "global_hook"])
@torch.inference_mode()
def test_strided_gate_observable_native_calls_keep_original_input(observable):
    gate, x = gate_and_packed_input(2, 17)
    expected = gate.output(x)
    calls = []

    def record(module, args, result):
        if module is gate.output:
            assert args[0] is x
            calls.append(args[0].stride())

    handle = None
    if observable == "override":
        original = gate.output.forward

        def forward(value):
            assert value is x
            calls.append(value.stride())
            return original(value)

        gate.output.forward = forward
    elif observable == "parametrization":
        torch.nn.utils.parametrize.register_parametrization(
            gate.output, "weight", torch.nn.Identity(),
        )
    else:
        handle = torch.nn.modules.module.register_module_forward_hook(record)
    try:
        assert gate.requires_contiguous_input
        torch.testing.assert_close(gate(x)["output"], expected, rtol=0, atol=0)
    finally:
        if handle is not None:
            handle.remove()
    if observable != "parametrization":
        assert calls == [x.stride()]


@torch.inference_mode()
def test_strided_gate_nonflattenable_batch_keeps_native_projection():
    gate, _ = gate_and_packed_input(2, 17)
    backing = torch.randn(4, 17, 113, device="cuda", dtype=torch.bfloat16)
    x = backing[::2, :, 13:29]
    assert x.stride(0) != x.shape[1] * x.stride(1)
    torch.testing.assert_close(gate(x)["output"], gate.output(x), rtol=0, atol=0)


# Linear dispatch modes

@pytest.mark.parametrize("training", [False, True])
def test_strided_gate_dispatch_mode_observes_addmm_and_replacement(training):
    owner = Linear({"output": Projection(in_features=8, out_features=13, bias=True)}, pack=False).cuda()
    owner = owner.float().train() if training else owner.bfloat16().eval()
    backing = torch.randn(2, 3, 24, device="cuda", dtype=torch.bfloat16)
    operand = backing[..., :8]
    observed = []

    class ReplaceGate(TorchDispatchMode):
        def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
            if operation is torch.ops.aten.addmm.default:
                observed.append(args[1])
                return args[1].new_full((args[1].shape[0], args[2].shape[1]), 3.)
            return operation(*args, **(kwargs or {}))

    context = torch.autocast("cuda", dtype=torch.bfloat16) if training else nullcontext()
    with context, ReplaceGate():
        result = owner(operand)["output"]
    assert len(observed) == 1
    assert observed[0].shape == (6, 8)
    assert observed[0].data_ptr() == operand.data_ptr()
    assert observed[0].stride() == (24, 1)
    assert result.shape == (2, 3, 13)
    assert result.dtype == torch.bfloat16
    torch.testing.assert_close(result, torch.full_like(result, 3.), atol=0, rtol=0)


# Linear gate attributes

@pytest.mark.parametrize("name", ["weight", "bias"])
@torch.inference_mode()
def test_shadow_parameter_override_preserves_native_operand(name):
    gate = Linear({"output": Projection(16, 64, bias=True)}, pack=False,
                  device="cpu", dtype=torch.bfloat16).eval()
    parameter = getattr(gate.output, name)
    gate.output.__dict__[name] = _ParameterOverride(parameter.detach())
    assert gate.requires_contiguous_input
    assert gate.output._parameters[name] is parameter
    x = torch.empty(2, 17, 113, dtype=torch.bfloat16)[..., 13:29].as_subclass(_CudaMetadataTensor)
    expected = gate.output(x)
    actual = gate(x)["output"]
    assert set(actual) == set(expected) == {"replacement"}
    assert actual["replacement"] is expected["replacement"] is x


# Linear gate production shapes

@pytest.mark.parametrize("width,packed_width", [(128, 1936), (256, 4624)])
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("mode", MODES)
@torch.inference_mode()
def test_native_gate_decode_cancellation_and_replay(width, packed_width, batch, mode):
    gate = Linear({"output": Projection(16, width, bias=True)}, pack=False,
                  device="cuda", dtype=torch.bfloat16).eval()
    backing = torch.zeros(batch, 1, packed_width, device="cuda", dtype=torch.bfloat16)
    x = backing[..., 13:29]
    x[..., :2] = 1
    gate.output.weight.zero_()
    gate.output.weight[:, 0] = 1000
    gate.output.weight[:, 1] = 1
    gate.output.bias.fill_(-1000)
    expected = gate.output(x.contiguous())
    assert torch.equal(expected, torch.ones_like(expected))
    run = InferenceExecution(lambda: gate(x)["output"], mode)
    pointers = tuple(p.data_ptr() for p in gate.parameters())
    for change in (0, .015625, -.03125):
        x[..., 1].add_(change)
        before_weight = gate.output.weight[:, 1].clone()
        before_bias = gate.output.bias.clone()
        gate.output.weight[:, 1].add_(change)
        gate.output.bias.add_(change * 256)
        if change:
            assert not torch.equal(gate.output.weight[:, 1], before_weight)
            assert not torch.equal(gate.output.bias, before_bias)
        expected = gate.output(x.contiguous())
        torch.testing.assert_close(run.run(), expected, rtol=0, atol=0)
        assert pointers == tuple(p.data_ptr() for p in gate.parameters())
        assert all(p.dtype == torch.bfloat16 for p in gate.parameters())
