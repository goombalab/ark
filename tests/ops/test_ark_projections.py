"""Ark projections coverage."""

import inspect
import json
from pathlib import Path

import pytest
import torch
from fla.modules import linear

from fla.layers.ark import Ark
from fla.models.ark.configuration_ark import ArkConfig
from fla.modules.linear import Linear, Projection
from tests.models.ark_test_helpers import restore_projection_samples

# Independent projection accuracy and integration contracts.
#
# Numerical checks must use precision_policy, including future test cases;
# shape, dispatch, parameter identity and replay invariants are exact checks.

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('scale', ['400M', '2B'])
@pytest.mark.parametrize('M', [17, 256])
@pytest.mark.parametrize('active', ['all', 'q_only', 'router_only'])
@pytest.mark.parametrize('detach', [False, True])
@pytest.mark.parametrize('stage', ['module_outputs', 'completed_owner'])
def test_prefill_projections_forward_and_gradients_match_oracle(scale, M, active, detach, precision_policy, stage):
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('H100 projection path')
    path = 'configs/ark_400M_lora0.json' if scale == '400M' else 'configs/ark_2B_lora64.json'
    cfg = ArkConfig(**json.loads(Path(path).read_text()))
    kw = {k: getattr(cfg, k) for k in inspect.signature(Ark).parameters if hasattr(cfg, k)}
    kw['layer_idx'] = 0
    kw['packed_projections'] = True
    torch.manual_seed(982)
    rng_state = torch.random.get_rng_state()
    layer = Ark(**kw).cuda().bfloat16().train()
    restore_projection_samples(layer, rng_state)
    layer.detach_inputs_for_aux_loss = detach
    names = ('q_proj', 'k_proj', 'v_proj', 'f_proj', 'router_proj', 'g_proj')
    # Keep the original warmup draw in the seeded sample sequence even though
    # owned storage no longer needs lazy decode packing.
    torch.randn(1, 1, cfg.hidden_size, device='cuda', dtype=torch.bfloat16)
    x = torch.randn(1, M, cfg.hidden_size * 2, device='cuda', dtype=torch.bfloat16)[..., ::2].requires_grad_()
    if stage == 'module_outputs':
        # Raw LoRA-down streams are private to the completed owner. Exercise
        # the same shared projection operation through a group whose declared
        # outputs are those original module-level numerical contracts.
        modules = {name: layer.input_proj.get_submodule(name) for name in names}
        for label in ('q', 'k'):
            feature = label + '_feature_preactivation'
            if feature in layer.input_proj._modules:
                modules[label + '_down'] = layer.input_proj.get_submodule(feature)[0]
        projection = Linear({name: Projection(child.in_features, child.out_features,
                                              bias=child.bias is not None)
                             for name, child in modules.items()}).cuda().bfloat16().train()
        projection.load_state_dict({name + '.' + key: value for name, child in modules.items()
                                    for key, value in child.state_dict().items()})
    else:
        projection = layer.input_proj
    params = tuple(projection.parameters())
    xr = x.detach().double().requires_grad_()
    # Native children and explicit equations form the independent reference.
    import copy
    reference_modules = copy.deepcopy(projection).double()
    def ordinary(group, value):
        outputs = {}
        for name, child in group.named_children():
            operand = value.detach() if detach and name == 'router_proj' else value
            result = child(operand)
            if stage == 'completed_owner' and name.endswith('_feature_preactivation'):
                result = outputs[name[0] + '_proj'] + result
            outputs[name] = result
        return outputs
    actual = projection(x, detach_input='router_proj' if detach else None)
    baseline = ordinary(projection, x)
    reference = ordinary(reference_modules, xr)
    fullnames = tuple(actual)
    selected = [name for name in fullnames if active == 'all' or
                (active == 'q_only' and name == 'q_proj') or
                (active == 'router_only' and name == 'router_proj')]
    incoming = tuple(torch.randn_like(baseline[name]) for name in selected)
    ag = torch.autograd.grad(tuple(actual[name] for name in selected), (x, *params), incoming, allow_unused=True)
    bg = torch.autograd.grad(tuple(baseline[name] for name in selected), (x, *params), incoming, allow_unused=True)
    rg = torch.autograd.grad(tuple(reference[name] for name in selected),
                             (xr, *reference_modules.parameters()),
                             tuple(value.double() for value in incoming), allow_unused=True)
    for name in fullnames:
        precision_policy.assert_close(actual[name].double(), reference[name],
                                      baseline=baseline[name].double(), kind='forward')
    for i, (a, r, b) in enumerate(zip(ag, rg, bg)):
        if r is None:
            if i == 0 and a is not None:
                assert torch.count_nonzero(a) == 0
            else:
                assert a is None
        else:
            precision_policy.assert_close(a.double(), r, kind='backward', baseline=b.double())
    y = projection(x, detach_input='router_proj' if detach else None)['q_proj']
    with torch.no_grad():
        projection.q_proj.weight.add_(0.001)
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        torch.autograd.grad(y.sum(), x)



@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_prefill_preserves_captured_decode_weights():
    from tests.models.ark_test_helpers import _tiny_layer
    torch.manual_seed(97)
    layer = _tiny_layer(packed_projections=True).cuda().bfloat16().eval()
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("H100 projection path")
    names = ("q_proj", "k_proj", "v_proj", "f_proj", "router_proj")
    if layer.use_output_gate:
        names += ("g_proj",)
    token = torch.randn(1, 1, layer.hidden_size, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        layer.input_proj(token)
        pointers = [p.data_ptr() for p in layer.parameters()]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            layer.input_proj(token)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            saved = layer.input_proj(token)["q_proj"]
        layer.input_proj(token.expand(1, 17, -1))
        assert pointers == [p.data_ptr() for p in layer.parameters()]
        layer.input_proj.q_proj.weight.add_(0.01)
        graph.replay()
        torch.cuda.synchronize()
        eager = layer.input_proj(token)["q_proj"]
        torch.testing.assert_close(saved, eager, atol=0, rtol=0)


@pytest.mark.parametrize("context_name", ["no_grad", "inference_mode"])
def test_prefill_no_grad_skips_backward_bookkeeping(context_name, monkeypatch, precision_policy):
    from tests.models.test_ark_router import _tiny_layer

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("H100 projection path")
    torch.manual_seed(104)
    owner = _tiny_layer(packed_projections=True).cuda().bfloat16().eval()
    names = ("q_proj", "k_proj", "v_proj", "f_proj", "router_proj")
    if owner.use_output_gate:
        names += ("g_proj",)
    x = torch.randn(2, 17, owner.hidden_size, device="cuda", dtype=torch.bfloat16,
                    requires_grad=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("No-grad prefill must not build an autograd context")

    monkeypatch.setattr(linear._LinearProjection, "apply", forbidden)
    with getattr(torch, context_name)():
        actual = owner.input_proj(x, detach_input="router_proj" if owner.training and owner.detach_inputs_for_aux_loss else None)
        assert actual is not None
        for name in names:
            module = owner.input_proj.get_submodule(name)
            baseline = module(x)
            reference = torch.nn.functional.linear(
                x.double(), module.weight.double(),
                None if module.bias is None else module.bias.double(),
            )
            precision_policy.assert_close(actual[name].double(), reference,
                                          baseline=baseline.double(), kind="forward")
            assert not actual[name].requires_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("mode,bias", [
    (mode, bias) for mode in ("all", "input", "weights", "bias", "router", "frozen_input")
    for bias in (False, True) if mode != "bias" or bias
])
@pytest.mark.parametrize("detach", [False, True])
def test_prefill_projection_requested_gradients(mode, detach, bias):
    names = ("q_proj", "k_proj", "v_proj", "f_proj", "router_proj")
    owner = Linear({name: Projection(16, 8, bias=bias) for name in names},
                   device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 17, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    params = list(owner.named_parameters())
    output = owner(x, detach_input="router_proj" if detach else None)
    upstream = [torch.randn_like(output[name]) for name in names]
    ref = torch.autograd.grad(tuple(output[name] for name in names), (x, *(p for _, p in params)), upstream)
    x.requires_grad_(mode not in ("weights", "bias", "router", "frozen_input"))
    for name, param in params:
        param.requires_grad_(mode in ("all", "frozen_input") or
                             mode == "weights" and name.endswith("weight") or
                             mode == "bias" and name.endswith("bias") or
                             mode == "router" and name.startswith("router_proj"))
    output = owner(x, detach_input="router_proj" if detach else None)
    leaves = (x, *(p for _, p in params))
    requested = tuple(p for p in leaves if p.requires_grad)
    # Frozen projections have no autograd graph. They contribute no derivative
    # and must not be passed as outputs to autograd.grad (allow_unused only
    # applies to inputs).
    differentiable = [(output[name], grad) for name, grad in zip(names, upstream)
                      if output[name].requires_grad]
    actual = torch.autograd.grad(tuple(value for value, _ in differentiable), requested,
                                 tuple(grad for _, grad in differentiable))
    expected = [g for p, g in zip(leaves, ref) if p.requires_grad]
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
