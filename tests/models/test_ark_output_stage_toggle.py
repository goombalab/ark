"""Disabling output gating removes both its projection and normalization."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkForCausalLM


def make_attention(enabled, norm=True):
    config = ArkConfig(hidden_size=64, hidden_ratio=2, num_hidden_layers=1,
        num_heads=2, num_kv_heads=1, num_state_heads=1, head_qk_dim=16,
        head_v_dim=16, feature_map="1+elu", vocab_size=128, use_output_gate=enabled, use_output_norm=norm, qk_norm=False,
        fuse_norm=False, fuse_swiglu=False, fuse_cross_entropy=False,
        alignment_weight=0.0)
    return ArkForCausalLM(config).model.layers[0].attn


def run_output_stage(attn, output, gate_projection=None):
    # Exercise the inlined stage through forward, supplying the same tensors
    # formerly passed to _finish_output and stubbing only preceding operations.
    projected = SimpleNamespace(output_gate=gate_projection)
    result = SimpleNamespace(output=output, attentions=None, aux_losses=None)
    with patch("fla.layers.ark._validate_forward_contract", return_value=False), \
         patch("fla.layers.ark.project_ark", return_value=projected), \
         patch("fla.layers.ark.ark_attention", return_value=result):
        return attn(SimpleNamespace(is_cuda=True))[0]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("norm", [False, True])
def test_output_stage_parameters(enabled, norm):
    with torch.device("meta"):
        attn = make_attention(enabled, norm)
    assert ("g_proj" in attn.input_proj.names) is enabled
    assert hasattr(attn, "o_norm") is norm
    names = set(attn.state_dict())
    assert ("input_proj.g_proj.weight" in names) is enabled
    assert ("o_norm.weight" in names) is norm


@pytest.mark.parametrize("length", [1, 7])
def test_disabled_output_stage_is_linear_with_matching_gradients(length):
    torch.manual_seed(12)
    attn = make_attention(False, False)
    output = torch.randn(2, length, 2, 16, requires_grad=True)
    actual = run_output_stage(attn, output)
    expected = torch.nn.functional.linear(output.flatten(-2), attn.o_proj.get_submodule("output").weight)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (output, attn.o_proj.get_submodule("output").weight), upstream)
    expected_grads = torch.autograd.grad(expected, (output, attn.o_proj.get_submodule("output").weight), upstream)
    for a, b in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("gate", [False, True])
def test_legacy_config_keeps_output_norm(gate):
    config = ArkConfig(use_output_gate=gate)
    assert config.use_output_norm is True
    restored = ArkConfig.from_dict(config.to_dict())
    assert restored.use_output_gate is gate
    assert restored.use_output_norm is True


@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("length", [1, 7])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA normalization")
def test_four_output_modes(gate, norm, length, packed, precision_policy):
    torch.manual_seed(12)
    attn = make_attention(gate, norm).cuda()
    y = torch.randn(2, length, 2, 16, device="cuda", requires_grad=True)
    x = torch.randn(2, length, 64, device="cuda", requires_grad=True)
    projected = attn.input_proj(x)["g_proj"] if gate else None
    if gate and packed:
        # Exercise a strided projection slice as well as a contiguous gate.
        projected = torch.cat((projected, torch.zeros_like(projected)), -1)[..., :32]
    actual = run_output_stage(attn, y, gate_projection=projected)
    ref = y
    if norm:
        ref = ref * torch.rsqrt(ref.square().mean(-1, keepdim=True) + attn.o_norm.eps)
        ref = ref * attn.o_norm.weight
    if gate:
        ref = ref * torch.nn.functional.silu(projected.unflatten(-1, (2, 16)))
    expected = torch.nn.functional.linear(ref.flatten(-2), attn.o_proj.get_submodule("output").weight)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    inputs = (y, x) if gate else (y,)
    upstream = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, inputs, upstream, retain_graph=True)
    ge = torch.autograd.grad(expected, inputs, upstream, retain_graph=True)
    wide = y.double()
    if norm:
        wide = wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + attn.o_norm.eps)
        wide = wide * attn.o_norm.weight.double()
    if gate:
        wide = wide * torch.nn.functional.silu(projected.double().unflatten(-1, (2, 16)))
    oracle = torch.nn.functional.linear(wide.flatten(-2), attn.o_proj.get_submodule("output").weight.double())
    grads = torch.autograd.grad(oracle, inputs, upstream.double())
    precision_policy.assert_close(actual.double(), oracle, baseline=expected, kind="forward")
    for a, e, g in zip(ga, ge, grads):
        precision_policy.assert_close(a.double(), g.double(), baseline=e, kind="backward")
        torch.testing.assert_close(a, e, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
@torch.inference_mode()
def test_output_modes_graph_replay(gate, norm):
    attn = make_attention(gate, norm).cuda().bfloat16().eval()
    y = torch.randn(2, 1, 2, 16, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 1, 64, device="cuda", dtype=torch.bfloat16)
    def step():
        projected = attn.input_proj(x)["g_proj"] if gate else None
        return run_output_stage(attn, y, gate_projection=projected)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = step()
    for _ in range(3):
        y.mul_(-0.5)
        x.mul_(0.75)
        graph.replay()
        torch.testing.assert_close(actual, step(), rtol=0, atol=0)


def test_output_projection_owner_and_child_hooks():
    from fla.modules.linear import Linear
    attn = make_attention(False, False)
    assert isinstance(attn.o_proj, Linear)
    assert set(attn.o_proj.state_dict()) == {"output.weight"}
    calls = []
    owner_hook = attn.o_proj.register_forward_hook(lambda *args: calls.append("owner"))
    child_hook = attn.o_proj.get_submodule("output").register_forward_hook(
        lambda *args: calls.append("child"))
    output = torch.randn(2, 3, 2, 16, requires_grad=True)
    actual = run_output_stage(attn, output)
    expected = torch.nn.functional.linear(output.flatten(-2), attn.o_proj.get_submodule("output").weight)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls == ["child", "owner"]
    actual.sum().backward()
    assert attn.o_proj.get_submodule("output").weight.grad is not None
    owner_hook.remove()
    child_hook.remove()


@pytest.mark.parametrize("strategy", ["zero", "rescale"])
def test_output_owner_residual_initialization(strategy):
    from tests.models.test_ark_packed_checkpoint import config
    model = ArkForCausalLM(config())
    attn = model.model.layers[0].attn
    model._init_weights(attn, prenorm_residual_strategy=strategy)
    weight = attn.o_proj.get_submodule("output").weight
    if strategy == "zero":
        assert torch.count_nonzero(weight) == 0
    else:
        assert torch.count_nonzero(weight) > 0
        bound = (weight.shape[1] * 2 * model.config.num_hidden_layers) ** -.5
        assert weight.abs().max() <= bound
