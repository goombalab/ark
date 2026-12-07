"""Linear projection-group execution and storage guarantees."""

import copy
import pytest
import torch
import torch.nn.functional as F
from fla.modules import linear
from fla.modules.linear import Linear
from fla.modules.linear import Projection

# Packed linear modules

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("training", [False, True])
def test_named_group_owns_layout_and_storage(training, precision_policy):
    torch.manual_seed(723)
    owner = linear.Linear({
        "left": linear.Projection(32, 17, bias=True),
        "score": linear.Projection(32, 3, bias=True),
        "tail": linear.Projection(32, 9, bias=True, amp_output_dtype=torch.float32),
    }).cuda().to(torch.float32 if training else torch.bfloat16).train(training)
    names = owner.output_names
    reference = copy.deepcopy(owner).double()
    pointers = [p.data_ptr() for p in owner.parameters()]
    x = torch.randn(2, 19, 32, device="cuda", dtype=next(owner.parameters()).dtype,
                    requires_grad=training)
    with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
        result = owner(
            x, detach_input="score" if training else None,
            contiguous_outputs=("score",),
        )
    assert result is not None and tuple(result) == names
    for name in names:
        expected = reference.get_submodule(name)(x.detach().double())
        baseline = F.linear(x.detach().bfloat16(), owner.get_submodule(name).weight.detach().bfloat16(),
                            owner.get_submodule(name).bias.detach().bfloat16()).double()
        precision_policy.assert_close(result[name].double(), expected, baseline=baseline, kind="forward")
    if training:
        assert result["tail"].dtype == torch.float32
        assert pointers == [p.data_ptr() for p in owner.parameters()]
        dx, dw, db = torch.autograd.grad(result["score"].sum(), (x, owner.get_submodule("score").weight, owner.get_submodule("score").bias), allow_unused=True)
        assert dx is None
        assert dw is not None and db is not None
        assert dw.dtype == db.dtype == torch.float32
        assert "_decode_linear_bundles" not in owner.__dict__
    else:
        assert result["score"].is_contiguous()
        pointers = [p.data_ptr() for p in owner.parameters()]
        with torch.no_grad():
            owner.get_submodule("left").weight.add_(.125)
            updated = owner(x, contiguous_outputs=("score",))
        assert pointers == [p.data_ptr() for p in owner.parameters()]
        assert not torch.equal(result["left"], updated["left"])
        torch.testing.assert_close(updated["left"], owner.get_submodule("left")(x), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("training", [False, True])
def test_named_group_preserves_hook_fallback(training):
    owner = linear.Linear({"a": linear.Projection(32, 16, bias=True), "b": linear.Projection(32, 8, bias=True)})
    owner = owner.cuda().to(torch.float32 if training else torch.bfloat16).train(training)
    x = torch.randn(2, 17, 32, device="cuda", dtype=next(owner.parameters()).dtype)
    calls = []
    handle = owner.get_submodule("a").register_forward_hook(lambda *args: calls.append(True))
    pointers = [p.data_ptr() for p in owner.parameters()]
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
            result = owner(x)
            assert set(result) == {"a", "b"}
        assert calls == [True]
        assert pointers == [p.data_ptr() for p in owner.parameters()]
        assert "_decode_linear_bundles" not in owner.__dict__
    finally:
        handle.remove()


# Linear packing contract

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_unpacked_narrow_projections_use_native_linears():
    model = Linear({"first": Projection(127, 4, bias=True),
                    "second": Projection(127, 4, bias=True)}, pack=False,
                   device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn(2, 17, 127, device="cuda", dtype=torch.bfloat16)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual = model(x)
    operations = {event.key: event.count for event in profile.key_averages()}
    assert operations.get("aten::linear", 0) == 2
    for name, module in model.named_children():
        assert torch.equal(actual[name], module(x))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason="packed BF16 inference requires Hopper")
@pytest.mark.parametrize("tokens", [1, 17])
@torch.inference_mode()
def test_packed_outputs_share_row_major_backing_storage(tokens):
    model = Linear({"first": Projection(127, 3, bias=True),
                    "second": Projection(127, 4)},
                   device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn(2, tokens, 127, device="cuda", dtype=torch.bfloat16)
    actual = model(x)
    first, second = actual.values()
    assert first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()
    # Inference tensors omit autograd view metadata; inspect storage/strides.
    assert first.stride() == second.stride()
    assert first.stride(0) == tokens * first.stride(1)
    assert first.stride(2) == 1
    assert first.untyped_storage().nbytes() == 2 * tokens * first.stride(1) * first.element_size()
    assert second.storage_offset() - first.storage_offset() == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["eager", "compile", "fullgraph_compile", "cudagraph",
                                  "compile_cudagraph", "fullgraph_compile_cudagraph"])
@pytest.mark.parametrize("fp32_output", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
def test_unpacked_projections_preserve_outputs_and_gradients_across_execution_modes(mode, fp32_output, input_dtype):
    import copy
    from tests.ark_execution_modes import TrainingExecution

    torch.manual_seed(1013)
    model = Linear({
        "first": Projection(127, 4, bias=True),
        "second": Projection(127, 8, amp_output_dtype=torch.float32 if fp32_output else None),
    }, pack=False, device="cuda")
    reference = copy.deepcopy(torch.nn.ModuleDict(dict(model.named_children())))
    x = torch.randn(2, 17, 127, device="cuda", dtype=input_dtype, requires_grad=True)
    xr = x.detach().clone().requires_grad_()

    def forward(x):
        outputs = model(x)
        return outputs["first"], outputs["second"]

    def native(x):
        first = reference["first"](x)
        with torch.autocast("cuda", enabled=not fp32_output, dtype=torch.bfloat16):
            second = reference["second"](x.float() if fp32_output else x)
        return first, second

    actual = TrainingExecution(forward, (x,), tuple(model.parameters()), mode)
    expected = TrainingExecution(native, (xr,), tuple(reference.parameters()), mode)
    for change in (None, .01, -.02):
        if change is not None:
            with torch.no_grad():
                x.add_(change)
                xr.copy_(x)
                for parameter, target in zip(model.parameters(), reference.parameters()):
                    parameter.add_(change)
                    target.copy_(parameter)
        for values, targets in zip(actual.run(), expected.run()):
            for value, target in zip(values, targets):
                assert torch.equal(value, target)
