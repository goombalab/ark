# -*- coding: utf-8 -*-

import pytest
import torch

from fla.ops.ark.projections import project_ark
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkBlock
from tests.models.ark_test_helpers import _tiny_layer


def test_router_bias_is_config_controlled():
    assert ArkConfig().router_bias is False
    assert ArkConfig(router_bias=True).router_bias is True

    layer = _tiny_layer(router_bias=True)

    assert layer.router_bias is True
    assert layer.input_proj.router_proj.bias is not None
    assert layer.input_proj.router_proj.bias.shape == (layer.num_kv_heads,)


@pytest.mark.usefixtures("ark_cuda_defaults")
def test_router_uses_main_projection_input():
    layer = _tiny_layer()
    x = torch.randn(2, 3, layer.hidden_size)
    expected_logits = layer.input_proj.router_proj(x)
    router_logits = project_ark(layer, x).router_logits
    from fla.ops.ark.routing import routing_masks_from_logits
    _, soft, linear = routing_masks_from_logits(router_logits, layer.router_threshold, layer.num_state_heads)
    assert not hasattr(layer, "router_norm")
    torch.testing.assert_close(router_logits, expected_logits, rtol=0, atol=0)


def test_ark_block_passes_router_options_from_config():
    config = ArkConfig(
        hidden_size=8,
        num_hidden_layers=1,
        num_heads=4,
        num_kv_heads=2,
        num_state_heads=2,
        head_qk_dim=4,
        head_v_dim=4,
        feature_map="1+elu",
        use_output_gate=False,
        alignment_weight=0.0,
        router_bias=True,
        vocab_size=16,
    )
    block = ArkBlock(config, layer_idx=0)

    assert block.attn.router_bias is True
    assert not hasattr(block.attn, "router_norm")
    assert block.attn.input_proj.router_proj.out_features == config.num_kv_heads
    assert block.attn.input_proj.router_proj.bias is not None


@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.usefixtures("ark_cuda_defaults")
def test_unified_routing_preserves_input_gradient_policy(detach, monkeypatch, precision_policy):
    layer = _tiny_layer(detach_inputs_for_aux_loss=detach).train()
    x = torch.randn(2, 3, layer.hidden_size, requires_grad=True)
    updates = []
    monkeypatch.setattr(layer.router_stats, "update_from_logits", lambda logits, mask: updates.append((logits, mask)))
    logits = project_ark(layer, x).router_logits
    from fla.ops.ark.routing import routing_masks_from_logits
    _, soft, linear = routing_masks_from_logits(logits, layer.router_threshold, layer.num_state_heads)
    assert not updates  # Statistics belong to attention execution, not routing.
    torch.testing.assert_close(soft, logits > 0, rtol=0, atol=0)  # default threshold is 0.5
    torch.testing.assert_close(linear, (~soft).unsqueeze(-1), rtol=0, atol=0)
    dx, dw = torch.autograd.grad(logits.sum(), (x, layer.input_proj.router_proj.weight), allow_unused=True)
    assert dw is not None
    if detach:
        assert dx is None
    else:
        weight = layer.input_proj.router_proj.weight
        precision_policy.assert_close(dx.double(), weight.double().sum(0).expand_as(x),
                                      baseline=weight.sum(0).expand_as(x), kind="backward")
        torch.testing.assert_close(dx, weight.sum(0).expand_as(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("stats_enabled", [False, True])
def test_attention_updates_router_statistics_once(training, stats_enabled, monkeypatch):
    layer = _tiny_layer(hidden_size=64, head_qk_dim=16, head_v_dim=16).cuda().train(training)
    layer.set_metrics_enabled(router_stats=stats_enabled)
    update = layer.router_stats.update_from_logits
    calls = []

    def observe(logits, mask):
        calls.append((logits, mask))
        return update(logits, mask)

    monkeypatch.setattr(layer.router_stats, "update_from_logits", observe)
    for iteration in range(2):
        x = torch.randn(2, 17, 64, device="cuda")
        with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.bfloat16):
            layer(x, use_cache=False)
        assert len(calls) == (iteration + 1) * int(training)
        assert layer.router_stats.step.item() == (iteration + 1) * int(training and stats_enabled)
