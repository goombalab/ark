"""Packed AMP projections: independent oracle, detachment, replay and higher derivatives."""
import copy
import pytest
import torch
import fla.ops.ark.projections as p
from tests.ops.test_ark_layer_interfaces import _layer, _ordinary_qkv
from fla.modules.linear import project_linear
from tests.models.ark_test_helpers import restore_projection_samples


def _ordinary_training(layer, x):
    # Match main's ordinary fallback: QKV and the FP32 gate share one AMP cast;
    # decay/router and both native LoRA stages keep their original boundaries.
    prepared = x.to(torch.bfloat16) if (layer.training and torch.is_autocast_enabled("cuda")
                                      and x.dtype in (torch.float32, torch.bfloat16)) else None
    qkv = _ordinary_qkv(layer, x, prepared_input=prepared)
    return (*qkv, layer.input_proj.f_proj(x),
            layer.input_proj.router_proj(x.detach() if layer.detach_inputs_for_aux_loss else x),
            project_linear(layer.input_proj.g_proj, x, output_fp32=True, prepared_input=prepared) if layer.use_output_gate else None)


@pytest.mark.parametrize('alias', ['none', 'tied', 'overlap'])
@pytest.mark.parametrize('detach', [False, True])
@pytest.mark.parametrize('used', ['all', 'router', 'q', 'gate', 'decay'])
def test_packed_training_projections_forward_and_gradients_match_oracle(detach, used, alias, monkeypatch, precision_policy):
    torch.manual_seed(901)
    layer = _layer(packed_projections=True).float().train()
    layer.detach_inputs_for_aux_loss = detach
    if alias == 'tied':
        layer.input_proj.v_proj.weight = layer.input_proj.k_proj.weight
    elif alias == 'overlap':
        layer.input_proj.v_proj.weight = torch.nn.Parameter(
            layer.input_proj.q_proj.weight[:layer.input_proj.v_proj.out_features])
    ref = copy.deepcopy(layer).double()
    x = torch.randn(2, 17, 64, device='cuda', requires_grad=True)
    xr = x.detach().double().requires_grad_()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        baseline = _ordinary_training(layer, x)
        actual = p.project_ark(layer, x)
    expected = p.project_ark(ref, xr)
    ids = list(range(8)) if used == 'all' else [dict(router=6, q=0, gate=7, decay=5)[used]]
    go = [torch.randn_like(actual[i]) for i in ids]
    leaves = (x, *layer.parameters())
    refs = (xr, *ref.parameters())
    ag = torch.autograd.grad([actual[i] for i in ids], leaves, go, allow_unused=True)
    bg = torch.autograd.grad([baseline[i] for i in ids], leaves, [g.to(baseline[i].dtype) for g, i in zip(go, ids)], allow_unused=True)
    rg = torch.autograd.grad([expected[i] for i in ids], refs, [g.double() for g in go], allow_unused=True)
    for a, b, r in zip(actual, baseline, expected):
        precision_policy.assert_close(a.double(), r, baseline=b.double(), kind='forward')
    for a, b, r in zip(ag, bg, rg):
        assert (a is None) == (r is None)
        if a is not None:
            precision_policy.assert_close(a.double(), r, baseline=b.double(), kind='backward')

@pytest.mark.parametrize('strided', [False, True])
@pytest.mark.parametrize('bias', [False, True])
def test_packed_training_projections_preserve_higher_order_gradients(strided, bias, monkeypatch, precision_policy):
    torch.manual_seed(907)
    rng_state = torch.random.get_rng_state()
    layer = _layer(router_bias=bias, packed_projections=True).float().train()
    restore_projection_samples(layer, rng_state, replacement_router_bias=bias)
    layer.detach_inputs_for_aux_loss = True
    ref = copy.deepcopy(layer).double()
    x = torch.randn(2, 17, 128 if strided else 64, device='cuda')
    if strided:
        x = x[..., ::2]
    x.requires_grad_()
    xr = x.detach().double().requires_grad_()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        baseline = _ordinary_training(layer, x)
        actual = p.project_ark(layer, x)
    expected = p.project_ark(ref, xr)
    leaves = (x, *layer.parameters())
    refs = (xr, *ref.parameters())
    go = tuple((torch.randn_like(y) for y in actual))
    vectors = tuple((torch.randn_like(v) for v in leaves))

    def second(ys, ls, g, v):
        first = torch.autograd.grad(ys, ls, g, create_graph=True, allow_unused=True)
        pairs = [(a, b) for a, b in zip(first, v) if a is not None and a.requires_grad]
        return torch.autograd.grad([a for a, b in pairs], ls, [b for a, b in pairs], allow_unused=True)
    ag = second(actual, leaves, go, vectors)
    bg = second(baseline, leaves, tuple((g.to(y.dtype) for g, y in zip(go, baseline))), vectors)
    rg = second(expected, refs, tuple((g.double() for g in go)), tuple((v.double() for v in vectors)))
    for a, b, r in zip(ag, bg, rg):
        assert (a is None) == (r is None)
        if a is not None:
            precision_policy.assert_close(a.double(), r, baseline=b.double(), kind='backward')

def test_packed_training_projections_cuda_graph_replay_reads_live_inputs_and_weights(monkeypatch, precision_policy):
    torch.manual_seed(908)
    layer = _layer(packed_projections=True).float().train()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x = torch.randn(2, 17, 64, device='cuda', requires_grad=True)
        leaves = (x, *layer.parameters())

        def step():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = p.project_ark(layer, x)
            return (*out, *torch.autograd.grad(out, leaves, tuple((torch.ones_like(v) for v in out)), allow_unused=True))
        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = step()
        for scale in [0.8, -0.7]:
            with torch.no_grad():
                x.mul_(scale)
                for w in layer.parameters():
                    w.add_(0.001)
            graph.replay()
            eager = step()
            for a, b in zip(captured, eager):
                if a is None:
                    assert b is None
                    continue
                assert torch.equal(a, b)
                torch.testing.assert_close(a.double(), b.double(), rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)

@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('gate', [False, True])
@pytest.mark.parametrize('frozen', [False, True])
def test_packed_training_projections_preserve_optional_and_frozen_gradients(dtype, gate, frozen, monkeypatch, precision_policy):
    from tests.models.test_ark_router import _tiny_layer
    torch.manual_seed(910)
    layer = _tiny_layer(hidden_size=64, num_heads=4, num_kv_heads=2, num_state_heads=2, head_qk_dim=16, head_v_dim=16, lora_rank_q=0, lora_rank_k=0, use_output_gate=gate, packed_projections=True).cuda().float().train()
    if frozen:
        layer.input_proj.k_proj.weight.requires_grad_(False)
        layer.input_proj.router_proj.weight.requires_grad_(False)
    ref = copy.deepcopy(layer).double()
    x = torch.randn(2, 19, 64, device='cuda', dtype=dtype, requires_grad=True)
    xr = x.detach().double().requires_grad_()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        base = _ordinary_training(layer, x)
        actual = p.project_ark(layer, x)
    expected = p.project_ark(ref, xr)
    selected = [i for i, v in enumerate(actual) if v is not None and v.requires_grad]
    for a, r in zip(actual, expected):
        if a is not None:
            assert a.requires_grad == r.requires_grad
    leaves = (x, *(v for v in layer.parameters() if v.requires_grad))
    refs = (xr, *(v for v in ref.parameters() if v.requires_grad))
    go = [torch.randn_like(actual[i]) for i in selected]
    ag = torch.autograd.grad([actual[i] for i in selected], leaves, go, retain_graph=True, allow_unused=True)
    again = torch.autograd.grad([actual[i] for i in selected], leaves, go, allow_unused=True)
    bg = torch.autograd.grad([base[i] for i in selected], leaves, [g.to(base[i].dtype) for i, g in zip(selected, go)], allow_unused=True)
    rg = torch.autograd.grad([expected[i] for i in selected], refs, [g.double() for g in go], allow_unused=True)
    for i in selected:
        precision_policy.assert_close(actual[i].double(), expected[i], baseline=base[i].double(), kind='forward')
    for a, b, r, repeat in zip(ag, bg, rg, again):
        assert (a is None) == (r is None)
        if a is not None:
            assert torch.equal(a, repeat)
            precision_policy.assert_close(a.double(), r, baseline=b.double(), kind='backward')


@pytest.mark.parametrize("projection", ["gate_proj", "up_proj", "down_proj", "output"])
@pytest.mark.parametrize("replacement", ["bias", "custom_forward"])
def test_ark_respects_replaced_projections(projection, replacement):
    from fla.models.ark.configuration_ark import ArkConfig
    from fla.models.ark.modeling_ark import ArkModel

    class ShiftedLinear(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x) + self.shift

    model = ArkModel(ArkConfig(
        hidden_size=128, num_hidden_layers=1, num_heads=2, num_kv_heads=1,
        num_state_heads=1, intermediate_size=256, vocab_size=128, use_cache=False,
    )).cuda().float().train()
    block = model.layers[0]
    owner = block.attn.o_proj if projection == "output" else block.mlp
    original = getattr(owner, projection)
    cls = ShiftedLinear if replacement == "custom_forward" else torch.nn.Linear
    changed = cls(original.in_features, original.out_features, bias=replacement == "bias").cuda()

    # Isolate one channel. With unit residuals RMSNorm rounds to one in BF16,
    # and SiLU(32) rounds to 32. The original block adds zero in every case.
    hidden = torch.ones(1, 64, 128, device="cuda")
    shift = hidden.new_zeros(original.out_features)
    shift[0] = 32 if projection == "gate_proj" else 1
    with torch.no_grad():
        block.attn.o_proj.output.weight.zero_()
        block.mlp.gate_proj.weight.zero_()
        block.mlp.up_proj.weight.zero_()
        block.mlp.down_proj.weight.zero_()
        if projection in ("gate_proj", "up_proj"):
            block.mlp.down_proj.weight[0, 0] = 1
            if projection == "gate_proj":
                block.mlp.up_proj.weight[0, 0] = 1
            else:
                block.mlp.gate_proj.weight[0, 0] = 32
        changed.weight.zero_()
        if replacement == "bias":
            changed.bias.copy_(shift)
        else:
            changed.register_buffer("shift", shift.bfloat16())

    expected = hidden.clone()
    expected[..., 0] += 32 if projection in ("gate_proj", "up_proj") else 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        before = model(inputs_embeds=hidden).last_hidden_state
        setattr(owner, projection, changed)
        after = model(inputs_embeds=hidden).last_hidden_state
        torch.testing.assert_close(before, model.norm(hidden), atol=0, rtol=0)
        torch.testing.assert_close(after, model.norm(expected), atol=0, rtol=0)
