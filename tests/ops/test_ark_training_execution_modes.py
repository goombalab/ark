"""Mode integration complements eager exhaustive numerical and index tests."""
import pytest
import torch
from fla.modules import linear
import fla.ops.ark.projections as projections
from fla.ops.ark.packed_forgetting_attention.pack_kv import fused_pack_kv
from tests.ark_execution_modes import MODES, TrainingExecution, check_result
from tests.ops.test_ark_layer_interfaces import _layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("tokens", [1, 65])
def test_kv_packing_training_outputs_and_gradients_across_execution_modes(mode, tokens, precision_policy):
    torch.manual_seed(321)
    k = torch.randn(2, tokens, 2, 17, device="cuda", requires_grad=True)
    v = torch.randn(2, tokens, 2, 9, device="cuda", requires_grad=True)
    mask = torch.zeros(2, tokens, 2, device="cuda", dtype=torch.bool)

    def forward(k, v, mask):
        pk, pv, _, _, _ = fused_pack_kv(
            k, v, mask, capacity=tokens + 3, return_causal_counts=True)
        return pk.square(), pv.square()

    run = TrainingExecution(forward, (k, v, mask), (), mode)
    eager = TrainingExecution(forward, (k, v, mask), (), "eager")
    for retention in (0., .5, 1.):
        with torch.no_grad():
            k.add_(.125)
            v.mul_(-.75)
            mask.copy_(torch.rand_like(mask, dtype=torch.float32) < retention)
        actual = run.run()
        expected = (eager.run()[0],
                    (2 * k * mask[..., None], 2 * v * mask[..., None]))
        check_result(actual, expected, precision_policy)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("used", ["all", "router"])
def test_training_projections_match_eager_across_execution_modes(mode, detach, used, precision_policy):
    torch.manual_seed(322)
    layer = _layer(packed_projections=True).float().train()
    layer.detach_inputs_for_aux_loss = detach
    x = torch.randn(2, 17, 64, device="cuda", requires_grad=True)

    def forward(x):
        out = projections.project_ark(layer, x)
        values = out if used == "all" else (out.router_logits,)
        return tuple(values)

    run = TrainingExecution(forward, (x,), tuple(layer.parameters()), mode)
    eager = TrainingExecution(forward, (x,), tuple(layer.parameters()), "eager")
    for change in (.001, -.002):
        with torch.no_grad():
            x.add_(change)
            for weight in layer.parameters():
                weight.add_(change)
        check_result(run.run(), eager.run(), precision_policy)


@pytest.mark.parametrize("mode", MODES)
def test_projection_packing_executes(mode, monkeypatch):
    # A numerically correct fallback is not evidence that the optimized
    # interface works in a mode. Keep this active if compilation opts out.
    layer = _layer(packed_projections=True).float().train()
    x = torch.randn(2, 17, 64, device="cuda", requires_grad=True)
    names = ("q_proj", "k_proj", "v_proj", "f_proj", "router_proj", "g_proj")

    def forward(x):
        packed = layer.input_proj(x)
        assert packed is not None, "packed training projections bypassed"
        return tuple(packed[name].float().sum() for name in names)

    calls = [False]
    original = linear.project_packed_linear
    def observed(*args, **kwargs):
        calls[0] = True
        return original(*args, **kwargs)
    monkeypatch.setattr(linear, "project_packed_linear", observed)
    run = TrainingExecution(forward, (x,), tuple(layer.parameters()), mode)
    run.run()
    assert calls[0]



@pytest.mark.parametrize("mode", MODES)
def test_unpacked_qkv_training_matches_native_modules_across_execution_modes(mode, precision_policy):
    # Keep the supported non-packed projection fallback compilable as well.
    torch.manual_seed(325)
    x = torch.randn(2, 17, 64, device="cuda", requires_grad=True)
    owner = linear.Linear({name: linear.Projection(64, width)
                           for name, width in zip(("q", "k", "v"), (32, 16, 16))},
                          pack=False).cuda().train()
    weights = tuple(owner.parameters())
    # Pin the original N(0, 1) operands independently of constructor RNG use.
    torch.manual_seed(325)
    torch.randn(2, 17, 64, device="cuda")
    with torch.no_grad():
        for weight in weights:
            weight.copy_(torch.randn_like(weight))
    def forward(x):
        outputs = owner(x)
        return outputs["q"], outputs["k"], outputs["v"]
    # Native AMP is compared in the same execution mode: compilation may
    # legitimately change native backward accumulation relative to eager.
    def native(x):
        return tuple(owner._modules[name](x) for name in ("q", "k", "v"))
    actual = TrainingExecution(forward, (x,), weights, mode).run()
    expected = TrainingExecution(native, (x,), weights, mode).run()
    check_result(actual, expected, precision_policy)

@pytest.mark.parametrize("mode", ["fullgraph_compile", "fullgraph_compile_cudagraph"])
@pytest.mark.parametrize("alias", ["tied", "overlap"])
@pytest.mark.parametrize("used", ["all", "router"])
def test_projection_shared_parameters_fullgraph(mode, alias, used, precision_policy):
    torch.manual_seed(326)
    layer = _layer(packed_projections=True).float().train()
    if alias == "tied":
        layer.input_proj.v_proj.weight = layer.input_proj.k_proj.weight
    else:
        layer.input_proj.v_proj.weight = torch.nn.Parameter(
            layer.input_proj.q_proj.weight[:layer.input_proj.v_proj.out_features])
    x = torch.randn(2, 17, 64, device="cuda", requires_grad=True)

    def forward(x):
        output = projections.project_ark(layer, x)
        return tuple(output) if used == "all" else (output.router_logits,)

    compiled = TrainingExecution(forward, (x,), tuple(layer.parameters()), mode)
    eager = TrainingExecution(forward, (x,), tuple(layer.parameters()), "eager")
    for change in (.001, -.002):
        with torch.no_grad():
            x.add_(change)
            layer.input_proj.v_proj.weight.add_(change)
        check_result(compiled.run(), eager.run(), precision_policy)

@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_projection_fullgraph_optional_inputs(gate, frozen, dtype, precision_policy):
    from tests.models.test_ark_router import _tiny_layer
    torch.manual_seed(327)
    layer = _tiny_layer(
        hidden_size=64, num_heads=4, num_kv_heads=2, num_state_heads=2,
        head_qk_dim=16, head_v_dim=16, lora_rank_q=0, lora_rank_k=0,
        use_output_gate=gate, packed_projections=True,
    ).cuda().float().train()
    if frozen:
        layer.input_proj.k_proj.weight.requires_grad_(False)
        layer.input_proj.router_proj.weight.requires_grad_(False)
    x = torch.randn(2, 19, 64, device="cuda", dtype=dtype, requires_grad=True)
    parameters = tuple(p for p in layer.parameters() if p.requires_grad)

    def forward(x):
        output = projections.project_ark(layer, x)
        return tuple(v for v in output if v is not None and v.requires_grad)

    actual = TrainingExecution(forward, (x,), parameters, "fullgraph_compile").run()
    expected = TrainingExecution(forward, (x,), parameters, "eager").run()
    check_result(actual, expected, precision_policy)
    # Independent FP64 contractions supplement compiled/eager parity. AOT may reorder
    # additions of BF16 input gradients from separate, unpacked projections;
    # eager rounding is not an exact mathematical reference for those sums.
    import copy
    reference_layer = copy.deepcopy(layer).double()
    reference_x = x.detach().double().requires_grad_()
    projected = {}
    for name, module in reference_layer.input_proj.named_children():
        operand = reference_x.detach() if name == "router_proj" and layer.detach_inputs_for_aux_loss else reference_x
        projected[name] = torch.nn.functional.linear(operand, module.weight, module.bias)
    order = ("q_proj", "k_proj", "v_proj", "q_proj", "k_proj", "f_proj", "router_proj")
    if gate:
        order += ("g_proj",)
    values = tuple(projected[name] for name in order if projected[name].requires_grad)
    gradients = torch.autograd.grad(values, (reference_x, *[p for p in reference_layer.parameters() if p.requires_grad]),
                                    tuple(torch.ones_like(value) for value in values), allow_unused=True)
    for kind, aa, ee, rr in zip(("forward", "backward"), actual, expected, (values, gradients)):
        assert len(aa) == len(ee) == len(rr)
        for a, e, reference in zip(aa, ee, rr):
            assert (a is None) == (e is None) == (reference is None)
            if a is not None:
                assert a.dtype == e.dtype
                precision_policy.assert_close(a.double().reshape(-1), reference.reshape(-1),
                                              baseline=e.double().reshape(-1), kind=kind)
