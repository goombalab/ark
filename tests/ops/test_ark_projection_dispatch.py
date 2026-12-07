"""One projection API: sequence shape selects inference kernels, never autograd."""
import copy
import pytest
import torch
from fla.modules import linear
from fla.modules.linear import project_linear
import fla.ops.ark.projections as p


@pytest.mark.parametrize("length", [1, 17])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("grad_enabled", [False, True])
def test_dispatch_owns_regime_selection(length, training, grad_enabled, monkeypatch):
    from tests.models.ark_test_helpers import _tiny_layer
    layer = _tiny_layer(packed_projections=True).train(training)
    x = torch.randn(2, length, 8, requires_grad=True)
    calls = []
    handle = layer.input_proj.register_forward_hook(lambda *args: calls.append("packed"))
    pointers = [parameter.data_ptr() for parameter in layer.parameters()]
    try:
        with torch.set_grad_enabled(grad_enabled):
            result = p.project_ark(layer, x)
        assert isinstance(result, p.ArkProjectionOutputs)
        assert calls == ["packed"]
        assert pointers == [parameter.data_ptr() for parameter in layer.parameters()]
        assert "_decode_linear_bundles" not in layer.__dict__
        assert "_decode_lora_up" not in layer.__dict__
    finally:
        handle.remove()


PROJECTION_CASES = [
    pytest.param(case, length, mode, id=f"{case}-{mode}")
    for case, length in (("interface-unpacked", 17), ("interface-packed", 17),
                         ("interface-decode", 1))
    for mode in ("eager", "compiled", "fullgraph", "cuda_graph",
                 "compiled_cuda_graph", "fullgraph_cuda_graph")
] + [
    pytest.param(regime, length, "eager", id=f"{regime}-length{length}")
    for regime in ("training", "eval_grad", "no_grad", "inference")
    for length in (1, 17)
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("case,length,ark_execution", PROJECTION_CASES, indirect=["ark_execution"])
def test_projection_oracle_and_interface(case, length, ark_execution, precision_policy):
    from contextlib import nullcontext
    from tests.ops.test_ark_layer_interfaces import _layer, _ordinary

    interface = case.startswith("interface-")
    regime = "inference" if interface else case
    training = regime == "training"
    needs_grad = regime in ("training", "eval_grad")
    # Interface cases originally created inference tensors; ordinary no_grad
    # and BF16 eval-with-grad remain distinct regimes in the same case table.
    with torch.inference_mode() if interface else nullcontext():
        if interface:
            layer = _layer(packed_projections=False).eval()
            baseline_layer = layer
            reference = copy.deepcopy(layer).double()
            x = torch.randn(2, length, 64, device="cuda", dtype=torch.bfloat16)
            xb, xr = x, x.double()
            if case != "interface-unpacked":
                packed_layer = _layer(packed_projections=True).eval()
                packed_layer.load_state_dict(layer.state_dict())
                layer = packed_layer
        else:
            torch.manual_seed(910)
            layer = _layer(packed_projections=True).to(
                torch.float32 if training else torch.bfloat16).train(training)
            layer.detach_inputs_for_aux_loss = False
            baseline_layer = copy.deepcopy(layer)
            reference = copy.deepcopy(layer).double()
            x = torch.randn(2, length, 64, device="cuda",
                            dtype=torch.float32 if training else torch.bfloat16,
                            requires_grad=needs_grad)
            xb = x.detach().clone().requires_grad_(needs_grad)
            xr = x.detach().double().requires_grad_(needs_grad)

        context = torch.inference_mode() if regime == "inference" else torch.set_grad_enabled(needs_grad)
        with context:
            expected = _ordinary(reference, xr)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
                baseline = _ordinary(baseline_layer, xb)
                actual = (ark_execution.inference_operator(
                    p.project_ark, dict(layer=layer, hidden_states=x))
                    if interface else p.project_ark(layer, x))
            assert isinstance(actual, p.ArkProjectionOutputs)
            for a, b, e in zip(actual, baseline, expected):
                precision_policy.assert_close(a.double(), e, baseline=b.double(), kind="forward")
            if needs_grad:
                weights = [torch.randn_like(a) for a in actual]
                leaves, refs = (x, *layer.parameters()), (xr, *reference.parameters())
                ag = torch.autograd.grad(actual, leaves, weights, allow_unused=True)
                bg = torch.autograd.grad(baseline, (xb, *baseline_layer.parameters()),
                                        [g.to(b.dtype) for g, b in zip(weights, baseline)], allow_unused=True)
                eg = torch.autograd.grad(expected, refs, [g.double() for g in weights], allow_unused=True)
                for a, b, e in zip(ag, bg, eg):
                    assert (a is None) == (e is None)
                    if a is not None:
                        precision_policy.assert_close(a.double(), e, baseline=b.double(), kind="backward")
            else:
                assert all(not a.requires_grad for a in actual)


@pytest.mark.parametrize("count", [0, 1, 3])
def test_linear_tuple_fallback_and_hooks(count):
    modules = tuple(torch.nn.Linear(8, 4) for _ in range(count))
    calls = []
    handles = [module.register_forward_hook(lambda *args: calls.append(1)) for module in modules]
    x = torch.randn(2, 8)
    try:
        outputs = project_linear(modules, x)
        assert isinstance(outputs, tuple) and len(outputs) == count
        assert len(calls) == count
        for module, output in zip(modules, outputs):
            # Exact identity is appropriate: this is the same ordinary call.
            assert torch.equal(output, module(x))
        if count:
            assert isinstance(project_linear(modules[0], x), torch.Tensor)
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("hooked", [False, True])
def test_lora_projection_ownership(hooked, monkeypatch):
    from tests.models.ark_test_helpers import _tiny_layer
    from tests.ops.test_ark_layer_interfaces import _ordinary_qkv
    layer = _tiny_layer(lora_rank_q=2, lora_rank_k=2).eval()
    x = torch.randn(2, 3, 8)
    calls = []
    handle = layer.input_proj.q_feature_preactivation.register_forward_hook(
        lambda module, args, output: (calls.append(1), output + 1)[1]
    ) if hooked else None
    expected = _ordinary_qkv(layer, x)
    calls.clear()
    original = p._prepare_qkv_features
    def prepare(layer, projected):
        assert "q_feature_preactivation" in projected
        assert not any(name.endswith((".down", ".0")) for name in projected)
        # Preparation receives completed results and must not run projections.
        def forbidden(*args):
            raise AssertionError("projection repeated during feature preparation")
        with monkeypatch.context() as patch:
            for module in (layer.input_proj.q_proj, layer.input_proj.k_proj, layer.input_proj.v_proj,
                           layer.input_proj.q_feature_preactivation[0], layer.input_proj.k_feature_preactivation[0],
                           layer.input_proj.q_feature_preactivation[1], layer.input_proj.k_feature_preactivation[1]):
                patch.setattr(module, "forward", forbidden)
            return original(layer, projected)
    monkeypatch.setattr(p, "_prepare_qkv_features", prepare)
    try:
        actual = p.project_ark(layer, x)
        for got, reference in zip(actual[:5], expected):
            assert torch.equal(got, reference)
        assert len(calls) == int(hooked)
    finally:
        if handle is not None:
            handle.remove()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("output_fp32", [False, True])
def test_linear_tuple_precision_option(output_fp32, precision_policy):
    modules = tuple(torch.nn.Linear(32, 16, bias=False).cuda() for _ in range(2))
    x = torch.randn(2, 17, 32, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = project_linear(modules, x, output_fp32=output_fp32)
        singles = tuple(project_linear(module, x, output_fp32=output_fp32) for module in modules)
    for got, expected in zip(outputs, singles):
        assert got.dtype == (torch.float32 if output_fp32 else torch.bfloat16)
        assert torch.equal(got, expected)
    incoming = tuple(torch.randn_like(y) for y in outputs)
    leaves = (x, *(module.weight for module in modules))
    actual = torch.autograd.grad(outputs, leaves, incoming)
    baseline = torch.autograd.grad(singles, leaves, incoming)
    for got, expected in zip(actual, baseline):
        precision_policy.assert_close(got, expected, baseline=expected, kind="backward")


@pytest.mark.parametrize("hook_name", ["q_feature_preactivation", "q_feature_preactivation.0", "q_feature_preactivation.1"])
def test_owned_lora_hooks_run_once(hook_name):
    from tests.models.ark_test_helpers import _tiny_layer
    from tests.ops.test_ark_layer_interfaces import _ordinary_qkv
    layer = _tiny_layer(packed_projections=True, lora_rank_q=2, lora_rank_k=2).eval()
    reference = _tiny_layer(packed_projections=False, lora_rank_q=2, lora_rank_k=2).eval()
    reference.load_state_dict(layer.state_dict())
    calls = []
    def hook(module, args, output):
        calls.append(module)
        return output + 1
    handle = layer.input_proj.get_submodule(hook_name).register_forward_hook(hook)
    ref_handle = reference.input_proj.get_submodule(hook_name).register_forward_hook(hook)
    try:
        x = torch.randn(2, 3, 8)
        actual = p.project_ark(layer, x)
        expected = _ordinary_qkv(reference, x)
        assert len(calls) == 2
        for a, b in zip(actual[:5], expected):
            torch.testing.assert_close(a, b)
    finally:
        handle.remove()
        ref_handle.remove()


@pytest.mark.parametrize("packed_projections", [False, True])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("storage", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("amp", [False, True])
def test_attention_precision_policy(packed_projections, training, storage, amp):
    from tests.models.ark_test_helpers import _tiny_layer
    layer = _tiny_layer(packed_projections=packed_projections).cuda().to(storage).train(training)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        assert layer.attention_output_fp32 == (training and storage == torch.float32 and amp)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_owned_projection_respects_class_forward_override():
    class OffsetLinear(torch.nn.Linear):
        def forward(self, value):
            return super().forward(value) + 1

    assert not linear._can_bypass_module_calls((OffsetLinear(8, 8),))
    group = linear.Linear({"value": linear.Projection(8, 8)},
                          device="cuda", dtype=torch.bfloat16).eval()
    group.value.__class__ = OffsetLinear
    x = torch.randn(1, 3, 8, device="cuda", dtype=torch.bfloat16)
    expected = group.value(x)
    torch.testing.assert_close(group(x)["value"], expected, atol=0, rtol=0)
