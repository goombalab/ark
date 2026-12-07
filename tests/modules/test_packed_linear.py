import copy

import pytest
import torch
from torch import nn

from fla.modules.linear import Linear, Projection
from tests.ark_execution_modes import MODES, TrainingExecution, check_result


def test_packed_storage_keeps_main_projection_order():
    q = Projection(16, 17)
    module = Linear({
        "q": q,
        "gate": Projection(16, 7, amp_output_dtype=torch.float32),
        "q_features": Projection(base_proj=q, lora_dim=4),
    })
    # Main's inference bundle appends LoRA down projections after all bases.
    assert module.names == ("q", "gate", "q_features.0")
    assert module.widths == (17, 7, 4)
    assert module.gate.weight.data_ptr() == module._packed_weight[17:].data_ptr()
    assert module.q_features[0].weight.data_ptr() == module._packed_weight[24:].data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [2, 16, 17, 128, 129, 512])
@torch.no_grad()
def test_packed_inference_uses_main_biased_gemm(rows, monkeypatch):
    module = Linear({"q": Projection(64, 17), "decay": Projection(64, 4, bias=True)},
                    device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn(1, rows, 64, device="cuda", dtype=torch.bfloat16)
    original = torch.nn.functional.linear
    expected = original(x, module._packed_weight, module._packed_bias)[..., :21].split((17, 4), -1)
    calls = []
    def record(value, weight, bias=None):
        calls.append((weight, bias))
        return original(value, weight, bias)
    monkeypatch.setattr(torch.nn.functional, "linear", record)
    actual = module(x, contiguous_outputs=("decay",))
    assert len(calls) == 1
    assert calls[0][0] is module._packed_weight and calls[0][1] is module._packed_bias
    for value, reference in zip(actual.values(), expected):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
    assert actual["decay"].is_contiguous()


def owner(packed=True, device="cpu", dtype=torch.float32, *, pack=True):
    root = nn.Module()
    if packed:
        root.proj = Linear({"q": Projection(16, 17), "k": Projection(16, 9, bias=True), "gate": Projection(16, 7, amp_output_dtype=torch.float32)}, pack=pack, device=device, dtype=dtype)
    else:
        root.q = nn.Linear(16, 17, bias=False, device=device, dtype=dtype)
        root.k = nn.Linear(16, 9, bias=True, device=device, dtype=dtype)
        root.gate = nn.Linear(16, 7, bias=False, device=device, dtype=dtype)
    return root


@pytest.mark.parametrize("assign", [False, True])
def test_native_checkpoint_roundtrip(assign):
    old = owner(pack=False)
    new = owner()
    pointer = new.proj._packed_weight.data_ptr()
    new.load_state_dict(old.state_dict(), strict=True, assign=assign)
    if not assign:
        assert new.proj._packed_weight.data_ptr() == pointer
    state = new.state_dict()
    assert state.keys() == old.state_dict().keys()
    for name, value in old.state_dict().items():
        assert torch.equal(state[name], value)
    clone = owner(pack=False)
    clone.load_state_dict(state, strict=True)
    deep = copy.deepcopy(new)
    deep.load_state_dict(state, strict=True)
    for key, value in deep.state_dict().items():
        assert torch.equal(value, state[key])
    x = torch.randn(2, 3, 16)
    actual = new.proj(x)
    for name in actual:
        torch.testing.assert_close(actual[name], old.proj.get_submodule(name)(x), rtol=0, atol=0)
    assert new.proj._packed_weight.data_ptr() == pointer or assign


def test_linear_checkpoint_rejects_missing_keys_and_invalid_shapes():
    state = owner().state_dict()
    del state["proj.q.weight"]
    with pytest.raises(RuntimeError, match="Missing key"):
        owner().load_state_dict(state)
    state = owner().state_dict()
    state["proj.q.weight"] = torch.zeros(1, 16)
    with pytest.raises(RuntimeError, match="size mismatch"):
        owner().load_state_dict(state)


def test_standalone_checkpoint_and_dtype_move():
    module = owner().proj
    state = module.state_dict()
    module.load_state_dict(state)
    module.double()
    pointers = [p.data_ptr() for p in module.parameters()]
    for _ in range(2):
        module(torch.randn(2, 3, 16, dtype=torch.float64))
    assert pointers == [p.data_ptr() for p in module.parameters()]
    assert len(list(module.parameters())) == 4
    assert not list(module.buffers())


@pytest.mark.parametrize("mode", MODES)
def test_aligned_training_storage(mode, precision_policy, monkeypatch):
    """Already aligned native storage needs conversion, not another packing pass."""
    torch.manual_seed(816)
    module = Linear({"q": Projection(64, 128), "k": Projection(64, 64)},
                    device="cuda").train()
    x = torch.randn(2, 17, 64, device="cuda", requires_grad=True)
    from fla.modules import linear
    if mode == "eager":
        def unexpected_repack(*args, **kwargs):
            raise AssertionError("aligned owned weights were repacked")
        monkeypatch.setattr(linear, "pack_linear_weights", unexpected_repack)
    def forward(value):
        return tuple(module(value).values())
    run = TrainingExecution(forward, (x,), tuple(module.parameters()), mode)
    for change in (.01, -.02):
        with torch.no_grad():
            x.add_(change)
            for parameter in module.parameters():
                parameter.add_(change)
        actual = run.run()
        reference_x = x.detach().double().requires_grad_()
        reference_weights = tuple(p.detach().double().requires_grad_() for p in module.parameters())
        reference_outputs = tuple(torch.nn.functional.linear(reference_x, w) for w in reference_weights)
        reference_grads = torch.autograd.grad(reference_outputs, (reference_x, *reference_weights),
                                              tuple(torch.ones_like(y) for y in reference_outputs))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            native_outputs = tuple(child(x) for child in module.children())
        native_grads = torch.autograd.grad(native_outputs, (x, *module.parameters()),
                                          tuple(torch.ones_like(y) for y in native_outputs))
        for kind, values, expected, baseline in zip(
            ("forward", "backward"), actual, (reference_outputs, reference_grads),
            (native_outputs, native_grads),
        ):
            for value, target, low in zip(values, expected, baseline):
                precision_policy.assert_close(value.double(), target, baseline=low.double(), kind=kind)


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("freeze_first", [False, True])
def test_aligned_training_storage_load_and_gradients(assign, freeze_first):
    torch.manual_seed(817)
    module = Linear({"q": Projection(17, 64), "k": Projection(17, 64)}, device="cuda")
    # Exercise restored views after storage conversion and leaf replacement.
    module.bfloat16().float()
    module.load_state_dict({name: torch.randn_like(value) for name, value in module.state_dict().items()},
                           assign=assign)
    module.q.weight.requires_grad_(not freeze_first)
    x = torch.randn(2, 3, 34, device="cuda")[:, :, ::2].requires_grad_()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        inference = module(x)
        for name, child in module.named_children():
            torch.testing.assert_close(inference[name], child(x), rtol=0, atol=0)
    # Packed and separate operands must retain the same first/higher derivative
    # contract. Use BF16-exact inputs here to isolate ownership from rounding.
    with torch.no_grad():
        x.copy_(x.bfloat16())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = module(x)
    parameters = tuple(p for p in module.parameters() if p.requires_grad)
    gradients = torch.autograd.grad(tuple(outputs.values()), (x, *parameters),
                                    tuple(torch.ones_like(y) for y in outputs.values()), create_graph=True)
    assert all(torch.isfinite(g).all() for g in gradients)
    # d(sum(dx))/dW is the number of rows for every unfrozen coefficient.
    mixed = torch.autograd.grad(gradients[0].sum(), parameters, allow_unused=True)
    for gradient, parameter in zip(mixed, parameters):
        torch.testing.assert_close(gradient, torch.full_like(parameter, x.shape[0] * x.shape[1]),
                                   rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("pack", [False, True])
def test_linear_training_outputs_and_gradients_across_execution_modes(mode, pack, precision_policy):
    torch.manual_seed(811)
    module = owner(device="cuda", pack=pack).proj.train()
    x = torch.randn(2, 17, 16, device="cuda", requires_grad=True)
    def forward(x):
        return tuple(module(x).values())
    pointers = [p.data_ptr() for p in module.parameters()]
    run = TrainingExecution(forward, (x,), tuple(module.parameters()), mode)
    reference = copy.deepcopy(nn.ModuleDict(dict(module.named_children()))) if not pack else None
    def native(x):
        q, k = reference["q"](x), reference["k"](x)
        with torch.autocast("cuda", enabled=False):
            gate = reference["gate"](x.float())
        return q, k, gate
    eager = TrainingExecution(native if not pack else forward, (x,),
                              tuple(reference.parameters()) if not pack else tuple(module.parameters()),
                              mode if not pack else "eager")
    for change in (.01, -.02):
        with torch.no_grad():
            x.add_(change)
            for parameter in module.parameters():
                parameter.add_(change)
            if reference is not None:
                for target, parameter in zip(reference.parameters(), module.parameters()):
                    target.copy_(parameter)
        check_result(run.run(), eager.run(), precision_policy)
    assert pointers == [p.data_ptr() for p in module.parameters()]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("pack", [False, True])
@pytest.mark.parametrize("tokens", [1, 17])
def test_linear_inference_outputs_across_execution_modes(mode, pack, tokens, precision_policy):
    from tests.models.test_ark_inference_execution_modes import InferenceExecution
    torch.manual_seed(812)
    module = owner(device="cuda", dtype=torch.bfloat16, pack=pack).proj.eval()
    x = torch.randn(2, tokens, 16, device="cuda", dtype=torch.bfloat16)
    pointers = [p.data_ptr() for p in module.parameters()]
    def forward():
        return torch.cat(tuple(module(x, contiguous_outputs=("k",)).values()), -1)
    with torch.no_grad():
        run = InferenceExecution(forward, mode)
        for change in (.1, -.2):
            x.add_(change)
            for parameter in module.parameters():
                parameter.add_(change)
            actual = run.run()
            expected = forward()
            precision_policy.assert_close(actual, expected, baseline=expected, kind="forward")
    assert pointers == [p.data_ptr() for p in module.parameters()]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("tokens", [1, 65])
@pytest.mark.parametrize("strided", [False, True])
def test_linear_projection_outputs_match_independent_oracle(training, tokens, strided, precision_policy):
    torch.manual_seed(813)
    dtype = torch.float32 if training else torch.bfloat16
    old = owner(False, "cuda", dtype).train(training)
    module = owner(True, "cuda", dtype).proj.train(training)
    module.load_state_dict(old.state_dict())
    reference = copy.deepcopy(old).double()
    x = torch.randn(2, tokens, 32 if strided else 16, device="cuda", dtype=dtype)
    if strided:
        x = x[..., ::2]
    x.requires_grad_(True)
    xb = x.detach().clone().requires_grad_()
    xr = x.detach().double().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
        actual = module(x, contiguous_outputs=("k",))
        baseline = {name: getattr(old, name)(xb) for name in module.names}
    expected = {name: getattr(reference, name)(xr) for name in module.names}
    incoming = {name: torch.randn_like(value) for name, value in actual.items()}
    for name in module.names:
        precision_policy.assert_close(actual[name].double(), expected[name], baseline=baseline[name].double(), kind="forward")
    ag = torch.autograd.grad(tuple(actual.values()), (x, *module.parameters()), tuple(incoming.values()))
    bg = torch.autograd.grad(tuple(baseline.values()), (xb, *old.parameters()), tuple(incoming[n].to(baseline[n].dtype) for n in module.names))
    rg = torch.autograd.grad(tuple(expected.values()), (xr, *reference.parameters()), tuple(incoming[n].double() for n in module.names))
    for got, base, ref in zip(ag, bg, rg):
        precision_policy.assert_close(got.double(), ref, baseline=base.double(), kind="backward")



def test_optimizer_updates_preserve_storage_and_padding():
    module = owner().proj
    pointers = [p.data_ptr() for p in module.parameters()]
    optimizer = torch.optim.AdamW(module.parameters(), lr=.01, weight_decay=.1)
    for _ in range(2):
        optimizer.zero_grad()
        sum(v.square().sum() for v in module(torch.randn(2, 3, 16)).values()).backward()
        optimizer.step()
    assert pointers == [p.data_ptr() for p in module.parameters()]
    assert torch.count_nonzero(module._packed_weight[module.output_width:]) == 0
    assert torch.count_nonzero(module._packed_bias[:17]) == 0
    assert torch.count_nonzero(module._packed_bias[26:]) == 0
    assert module.get_submodule("k").bias.data_ptr() == module._packed_bias[17:].data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 17])
def test_bf16_bias_cancellation(tokens):
    module = Linear({"plain": Projection(16, 8), "biased": Projection(16, 8, bias=True)},
                          device="cuda", dtype=torch.bfloat16).eval()
    module._packed_weight.zero_()
    module._packed_weight[:16, 0] = 1000
    module._packed_weight[:16, 1] = 1
    module.get_submodule("biased").bias.fill_(-1000)
    x = torch.ones(2, tokens, 16, device="cuda", dtype=torch.bfloat16)
    values = module(x, contiguous_outputs=("biased",))
    # BF16(1001) is 1000: bias must be added before the output conversion.
    assert torch.equal(values["biased"], torch.ones_like(values["biased"]))
    assert torch.equal(values["plain"], torch.full_like(values["plain"], 1000))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compile_uses_packed_operation():
    module = owner(device="cuda").proj
    x = torch.randn(2, 17, 16, device="cuda", requires_grad=True)
    def forward(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return tuple(module(x).values())
    explanation = torch._dynamo.explain(forward)(x)
    assert explanation.graph_break_count == 0
    assert any("packed_projection_forward" in str(node.target)
               for graph in explanation.graphs for node in graph.graph.nodes)


def test_deepcopy_has_independent_current_operands():
    module = owner().proj
    cloned = copy.deepcopy(module)
    assert cloned._packed_weight.data_ptr() != module._packed_weight.data_ptr()
    x = torch.randn(2, 3, 16)
    with torch.no_grad():
        cloned.get_submodule("q").weight.add_(1)
    assert torch.equal(cloned._packed_weight[:17], cloned.get_submodule("q").weight)
    assert not torch.equal(cloned(x)["q"], module(x)["q"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_frozen_and_detached_projection_gradients(precision_policy):
    module = owner(device="cuda").proj
    module.get_submodule("q").weight.requires_grad_(False)
    reference = copy.deepcopy(module).double()
    x = torch.randn(2, 17, 16, device="cuda", requires_grad=True)
    xr = x.detach().double().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = module(x, detach_input="k")
    expected = reference(xr, detach_input="k")
    incoming = tuple(torch.randn_like(v) for v in actual.values())
    leaves = (x, *(p for p in module.parameters() if p.requires_grad))
    refs = (xr, *(p for p in reference.parameters() if p.requires_grad))
    got = torch.autograd.grad(tuple(actual.values()), leaves, incoming)
    want = torch.autograd.grad(tuple(expected.values()), refs, tuple(g.double() for g in incoming))
    # Native AMP is the independent rounding baseline for this projection group.
    baseline = copy.deepcopy(module)
    xb = x.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        values = tuple(m(xb.detach() if name == "k" else xb) for name, m in baseline.named_children())
    base = torch.autograd.grad(values, (xb, *(p for p in baseline.parameters() if p.requires_grad)),
                               tuple(g.to(v.dtype) for g, v in zip(incoming, values)))
    for a, b, r in zip(got, base, want):
        precision_policy.assert_close(a.double(), r, baseline=b.double(), kind="backward")


@pytest.mark.parametrize("pack", [False, True])
def test_leaf_assignment_and_initialization_contract(pack):
    module = Linear({"output": Projection(3, 2, bias=True)}, pack=pack)
    assert module.weight is module.output.weight
    assert module.bias is module.output.bias
    module.weight._no_weight_decay = True
    module.output.load_state_dict({"weight": torch.ones(2, 3), "bias": torch.ones(2)}, assign=True)
    assert module.weight._no_weight_decay
    torch.nn.init.zeros_(module.weight)
    assert torch.count_nonzero(module.output.weight) == 0
    if pack:
        assert module.weight.data_ptr() == module._packed_weight.data_ptr()
    clone = copy.deepcopy(module)
    clone.output.load_state_dict({"weight": torch.ones(2, 3)}, strict=False, assign=True)
    assert torch.count_nonzero(module.weight) == 0
    assert torch.equal(clone.weight, torch.ones(2, 3))
    if pack:
        assert clone.weight.data_ptr() == clone._packed_weight.data_ptr()


@pytest.mark.parametrize("pack", [False, True])
def test_projection_object_association(pack):
    base = Projection(7, 5)
    # The LoRA name deliberately has no relationship to the base name.
    adapter = Projection(base_proj=base, lora_dim=3)
    module = Linear({"adapted": adapter, "base": base}, pack=pack).double()
    x = torch.randn(2, 4, 7, dtype=torch.float64, requires_grad=True)
    pointers = [p.data_ptr() for p in module.parameters()]
    actual = module(x)
    expected_base = module.base(x)
    expected = expected_base + module.adapted(x)
    assert tuple(actual) == ("adapted", "base")
    assert torch.equal(actual["base"], expected_base)
    assert torch.equal(actual["adapted"], expected)
    leaves = (x, *module.parameters())
    got = torch.autograd.grad(actual["adapted"].sum(), leaves, retain_graph=True)
    ref = torch.autograd.grad(expected.sum(), leaves)
    for a, b in zip(got, ref):
        assert torch.equal(a, b)
    assert pointers == [p.data_ptr() for p in module.parameters()]
    if not pack:
        assert module._packed_weight is None
        assert len({p.untyped_storage().data_ptr() for p in module.parameters()}) == len(list(module.parameters()))
    clone = copy.deepcopy(module)
    assert clone.specifications["adapted"].base_proj is clone.specifications["base"]


def test_projection_object_validation():
    base = Projection(7, 5)
    same_dimensions = Projection(7, 5)
    with pytest.raises(ValueError, match="must reference"):
        Linear({"base": base, "lora": Projection(base_proj=same_dimensions, lora_dim=3)})
    with pytest.raises(ValueError, match="exactly one"):
        Linear({"first": base, "second": base})
    with pytest.raises(ValueError, match="same in_features"):
        Linear({"first": base, "second": Projection(8, 5)})
    for kwargs in ({"in_features": 0, "out_features": 5},
                   {"base_proj": base, "lora_dim": 0},
                   {"base_proj": base, "lora_dim": 3, "out_features": 5},
                   {"base_proj": Projection(base_proj=base, lora_dim=3), "lora_dim": 2}):
        with pytest.raises(ValueError):
            Projection(**kwargs)


@pytest.mark.parametrize("name", ["weight", "bias", "forward", "training", "pack", "in_features", "storage_dtype", "", "a.b"])
def test_direct_projection_names_cannot_shadow_owner(name):
    with pytest.raises(ValueError, match="conflicts with the Linear interface"):
        Linear({name: Projection(4, 3)})


@pytest.mark.parametrize("pack", [False, True])
def test_direct_registered_projection_hierarchy(pack):
    base = Projection(4, 3)
    module = Linear({"base": base, "adapted": Projection(base_proj=base, lora_dim=2)}, pack=pack)
    assert tuple(dict(module.named_children())) == ("base", "adapted")
    assert tuple(module.state_dict()) == ("base.weight", "adapted.0.weight", "adapted.1.weight")
    assert module.base is module.get_submodule("base")
    assert not hasattr(module, "projections")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
def test_single_projection_gradient_precision(input_dtype, precision_policy):
    torch.manual_seed(1827)
    module = Linear({"output": Projection(64, 96)}, pack=False, device="cuda").train()
    x = torch.randn(2, 17, 64, device="cuda", dtype=input_dtype, requires_grad=True)
    weight = module.output.weight
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = module(x)["output"]
        baseline = module.output(x)
    oracle = torch.nn.functional.linear(x.double(), weight.double())
    upstream = torch.randn_like(actual)
    ag = torch.autograd.grad(actual, (x, weight), upstream)
    bg = torch.autograd.grad(baseline, (x, weight), upstream)
    rg = torch.autograd.grad(oracle, (x, weight), upstream.double())
    precision_policy.assert_close(actual.double(), oracle, baseline=baseline.double(), kind="forward")
    for a, b, r in zip(ag, bg, rg):
        precision_policy.assert_close(a.double(), r.double(), baseline=b.double(), kind="backward")


@pytest.mark.parametrize("pack", [False, True])
def test_leaf_materialization_from_meta(pack):
    declarations = {"q": Projection(3, 2, bias=True), "k": Projection(3, 4)}
    module = Linear(declarations, pack=pack, device="meta")
    module.q.weight._no_weight_decay = True
    module.q.load_state_dict({"weight": torch.ones(2, 3)}, strict=False, assign=True)
    assert module.q.weight._no_weight_decay
    assert module.k.weight.is_meta
    module.k.load_state_dict({"weight": torch.full((4, 3), 2.)}, assign=True)
    module.q.load_state_dict({"bias": torch.full((2,), 3.)}, strict=False, assign=True)
    assert not any(p.is_meta for p in module.parameters())
    if pack:
        assert module.q.weight.data_ptr() == module._packed_weight.data_ptr()
        assert module.k.weight.data_ptr() == module._packed_weight[2:].data_ptr()
    result = module(torch.ones(1, 1, 3))
    assert torch.equal(result["q"], torch.full((1, 1, 2), 6.))
    assert torch.equal(result["k"], torch.full((1, 1, 4), 6.))


@pytest.mark.parametrize("training", [False, True])
def test_owner_output_hook_preserves_packed_execution(monkeypatch, training):
    import fla.modules.linear as linear_module
    module = owner(device="cuda", dtype=torch.float32 if training else torch.bfloat16).proj.train(training)
    calls = []
    original = linear_module.project_packed_linear
    def project(*args, **kwargs):
        calls.append("packed")
        return original(*args, **kwargs)
    monkeypatch.setattr(linear_module, "project_packed_linear", project)
    def output_hook(module, args, outputs):
        calls.append("hook")
        return {**outputs, "gate": torch.zeros_like(outputs["gate"])}
    module.register_forward_hook(output_hook)
    x = torch.randn(2, 17, 16, device="cuda", dtype=module.storage_dtype)
    with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
        outputs = module(x)
    assert calls == ["packed", "hook"]
    assert torch.count_nonzero(outputs["gate"]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pack", [False, True])
def test_declared_amp_output_dtype(pack):
    module = Linear({"output": Projection(16, 8, amp_output_dtype=torch.float32)},
                    pack=pack, device="cuda")
    x = torch.randn(2, 3, 16, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = module(x)["output"]
    expected = torch.mm(x.bfloat16().reshape(-1, 16), module.output.weight.bfloat16().t(),
                        out_dtype=torch.float32).reshape(2, 3, 8) if pack else module.output(x)
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    assert module.output.weight.dtype == torch.float32
    assert torch.isfinite(torch.autograd.grad(y.sum(), x)[0]).all()
    module.bfloat16()
    with torch.no_grad():
        assert module(x.bfloat16())["output"].dtype == torch.bfloat16


def test_declared_amp_output_dtype_validation():
    with pytest.raises(ValueError, match="amp_output_dtype"):
        Projection(16, 8, amp_output_dtype=torch.float64)
    with pytest.raises(ValueError, match="last base projection"):
        Linear({"first": Projection(16, 8, amp_output_dtype=torch.float32),
                "last": Projection(16, 8)})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 17])
def test_compiled_inference_traces_materialized_projection_outputs(tokens):
    module = owner(device="cuda", dtype=torch.bfloat16).proj.eval()
    x = torch.randn(2, tokens, 16, device="cuda", dtype=torch.bfloat16)

    def forward(x):
        return tuple(module(x, contiguous_outputs=("q", "k")).values())

    explanation = torch._dynamo.explain(forward)(x)
    assert explanation.graph_break_count == 0
    targets = [str(node.target) for graph in explanation.graphs for node in graph.graph.nodes]
    assert any("triton_kernel_wrapper" in target for target in targets)
    assert not any("split_biased_projection" in target for target in targets)
    outputs = module(x, contiguous_outputs=("q", "k"))
    assert outputs["q"].is_contiguous() and outputs["k"].is_contiguous()
    before = outputs["q"].clone()
    outputs["k"].zero_()
    torch.testing.assert_close(outputs["q"], before, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [1, 16, 17])
@pytest.mark.parametrize("features", [1023, 1024, 2048, 2560])
def test_small_biased_projection_dispatch(rows, features, precision_policy, monkeypatch):
    """Check the shared biased GEMM, including partial K/N tiles."""
    torch.manual_seed(920)
    module = Linear({
        "plain": Projection(features, 3),
        "biased": Projection(features, 20, bias=True),
        "tail": Projection(features, 65),
    }, device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn(1, rows, features * 2, device="cuda", dtype=torch.bfloat16)[..., ::2]
    native_linear = torch.nn.functional.linear
    expected = {name: native_linear(x.double(), child.weight.double(),
                                   None if child.bias is None else child.bias.double())
                for name, child in module.named_children()}
    baseline = {name: native_linear(x, child.weight, child.bias)
                for name, child in module.named_children()}
    calls = []

    def record(input, weight, bias=None):
        calls.append(input.shape)
        return native_linear(input, weight, bias)

    monkeypatch.setattr(torch.nn.functional, "linear", record)
    native_mm = torch.mm
    def record_mm(input, weight, **kwargs):
        calls.append(input.shape)
        return native_mm(input, weight, **kwargs)
    monkeypatch.setattr(torch, "mm", record_mm)
    with torch.no_grad():
        actual = module(x, contiguous_outputs=("plain", "tail"))
    assert len(calls) == (0 if rows == 1 else 1)
    for name, value in actual.items():
        if name in ("plain", "tail"):
            assert value.is_contiguous()
        precision_policy.assert_close(value.double(), expected[name], baseline=baseline[name].double(), kind="forward")


@pytest.mark.parametrize("pack", [False, True])
@pytest.mark.parametrize("fp32_output", [False, True])
def test_backward_preserves_precision_inside_autocast(pack, fp32_output):
    """Packed FP32 gradients are scope independent; unpacked follows native AMP."""
    torch.manual_seed(821)
    module = Linear({
        "first": Projection(64, 64),
        "last": Projection(64, 64, amp_output_dtype=torch.float32 if fp32_output else None),
    }, pack=pack, device="cuda").train()
    x = torch.randn(2, 17, 64, device="cuda", requires_grad=True)
    targets = (x, *module.parameters())
    incoming = None
    expected = None
    for enabled in (False, True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = tuple(module(x).values())
        if incoming is None:
            incoming = tuple(torch.randn_like(value) for value in outputs)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled):
            gradients = torch.autograd.grad(outputs, targets, incoming)
            assert torch.is_autocast_enabled("cuda") == enabled
        if not pack:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                first = module.first(x)
                with torch.autocast("cuda", enabled=not fp32_output, dtype=torch.bfloat16):
                    last = module.last(x)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled):
                expected = torch.autograd.grad((first, last), targets, incoming)
        if expected is None:
            expected = gradients
        else:
            for actual, reference in zip(gradients, expected):
                assert actual.dtype == torch.float32
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@pytest.mark.parametrize("training", [False, True])
def test_packed_live_descendant_hooks(training, monkeypatch):
    """Adding a descendant after warmup must retain recursive hook checks."""
    from fla.modules import linear
    dtype = torch.float32 if training else torch.bfloat16
    module = Linear({"q": Projection(64, 64), "k": Projection(64, 64)},
                    device="cuda", dtype=dtype).train(training)
    module.add_module("optional", None)
    x = torch.randn(1, 17, 64, device="cuda", dtype=dtype)
    calls = []
    original = linear.project_packed_linear
    def record(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(linear, "project_packed_linear", record)
    with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
        expected = module(x)
        assert len(calls) == 1
        module.q.extra = nn.Identity()
        handle = module.q.extra.register_forward_hook(lambda *args: None)
        actual = module(x)
        assert len(calls) == 1
        handle.remove()
        restored = module(x)
        assert len(calls) == 2
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
        torch.testing.assert_close(restored[name], expected[name], rtol=0, atol=0)


def test_single_projection_reads_replaced_child():
    module = Linear({"output": Projection(3, 2)}, pack=False)
    x = torch.randn(2, 3)
    module(x)
    replacement = nn.Linear(3, 2, bias=False)
    replacement.register_forward_hook(lambda module, args, output: output + 1)
    module.output = replacement
    torch.testing.assert_close(module(x)["output"], replacement(x), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
@pytest.mark.parametrize("positions", [(0, 15, 16), (0, 512, 1023), (15, 31, 511)])
def test_biased_projection_large_opposing_products(positions):
    """Large cancelling terms must not erase a representable residual."""
    module = Linear({
        "plain": Projection(1024, 16),
        "biased": Projection(1024, 4, bias=True),
    }, device="cuda", dtype=torch.bfloat16).eval()
    for parameter in module.parameters():
        parameter.zero_()
    positive, negative, residual = positions
    module.biased.weight[:, positive] = 2.**100
    module.biased.weight[:, negative] = -(2.**100)
    module.biased.weight[:, residual] = 2.**70
    x = torch.ones(1, 17, 1024, device="cuda", dtype=torch.bfloat16)
    actual = module(x)["biased"]
    expected = torch.full_like(actual, 2.**70)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
@pytest.mark.parametrize("rows", [1, 16, 17, 127, 128, 129])
@pytest.mark.parametrize("hopper", [False, True])
@pytest.mark.parametrize("single_position", [False, True])
def test_biased_inference_row_boundary(rows, hopper, single_position, monkeypatch, precision_policy):
    from fla.modules import linear
    module = Linear({"plain": Projection(1024, 13), "biased": Projection(1024, 4, bias=True)},
                    device="cuda", dtype=torch.bfloat16).eval()
    shape = (rows, 1, 1024) if single_position else (1, rows, 1024)
    x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    calls = []
    original_mm = torch.mm
    def record_mm(*args, **kwargs):
        calls.append(kwargs.get("out_dtype"))
        return original_mm(*args, **kwargs)
    monkeypatch.setattr(torch, "mm", record_mm)
    monkeypatch.setattr(linear, "is_hopper_device", lambda device: hopper)
    actual = module(x)
    assert calls == []
    for name, child in module.named_children():
        reference = torch.nn.functional.linear(x.double(), child.weight.double(),
                                              None if child.bias is None else child.bias.double())
        baseline = torch.nn.functional.linear(x, child.weight, child.bias)
        precision_policy.assert_close(actual[name], reference, baseline=baseline, kind="forward")
