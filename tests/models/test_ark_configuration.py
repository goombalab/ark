"""Ark configuration validation, defaults, serialization and retired options."""

import inspect
import json
from pathlib import Path
import pytest
import torch
from fla.ops.ark.projections import project_ark
from fla.layers.ark import Ark
from fla.models.ark.ark_aux_loss import AuxLoss
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkBlock
from tests.models.ark_test_helpers import _tiny_layer

# Ark configuration

def test_config_backed_ark_parameters_are_required():
    config_parameters = inspect.signature(ArkConfig).parameters
    layer_parameters = inspect.signature(Ark).parameters
    shared_parameters = {
        name
        for name, parameter in layer_parameters.items()
        if name in config_parameters
        and parameter.kind is not inspect.Parameter.VAR_KEYWORD
    }

    assert shared_parameters
    assert all(
        layer_parameters[name].default is inspect.Parameter.empty
        for name in shared_parameters
        if name not in ("detach_inputs_for_aux_loss", "use_output_norm", "packed_projections")
    )
    assert layer_parameters["detach_inputs_for_aux_loss"].default is True
    assert layer_parameters["use_output_norm"].default is True
    assert layer_parameters["packed_projections"].default is True
    assert layer_parameters["layer_idx"].default is None
    assert "blend_eps" not in layer_parameters
    assert "blend_eps" not in config_parameters


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("normalize_alignment_loss", False),
        ("alignment_loss_type", "mix_vs_quadratic_KL"),
        ("budget_loss_type", "MSE"),
        ("budget_weight", 0.01),
    ],
)
def test_removed_aux_loss_switches_are_not_layer_options(option, value):
    with pytest.raises(TypeError, match=option):
        _tiny_layer(**{option: value})


def test_detach_inputs_for_aux_loss_round_trips_and_reaches_layer():
    assert ArkConfig().detach_inputs_for_aux_loss is True
    assert AuxLoss().detach_inputs_for_aux_loss is True
    config = ArkConfig(
        detach_inputs_for_aux_loss=True,
    )

    assert config.detach_inputs_for_aux_loss is True
    serialized = config.to_dict()
    assert serialized["detach_inputs_for_aux_loss"] is True
    restored = ArkConfig.from_dict(serialized)
    assert restored.detach_inputs_for_aux_loss is True

    layer = _tiny_layer(detach_inputs_for_aux_loss=True)
    assert layer.detach_inputs_for_aux_loss is True
    assert layer.aux_loss.detach_inputs_for_aux_loss is True
    assert _tiny_layer().detach_inputs_for_aux_loss is True

    opt_out = ArkConfig(detach_inputs_for_aux_loss=False)
    assert ArkConfig.from_dict(opt_out.to_dict()).detach_inputs_for_aux_loss is False
    assert _tiny_layer(detach_inputs_for_aux_loss=False).aux_loss.detach_inputs_for_aux_loss is False


def test_shipped_ark_configs_detach_non_router_aux_inputs():
    config_root = Path(__file__).resolve().parents[2] / "configs"
    configs = [(path, json.loads(path.read_text())) for path in config_root.rglob("*.json")]
    configs = [(path, data) for path, data in configs if data.get("model_type") == "ark"]
    assert configs
    for path, data in configs:
        assert data.get("detach_inputs_for_aux_loss") is True, path
    config = ArkConfig.from_json_file(
        str(config_root / "ark_2B_lora64.json")
    )
    assert config.detach_inputs_for_aux_loss is True
    assert (config.lora_rank_q, config.lora_rank_k) == (64, 64)


def test_router_mode_is_not_a_layer_option():
    with pytest.raises(TypeError, match="router_mode"):
        _tiny_layer(router_mode="learned")


def test_removed_use_omega_is_rejected():
    with pytest.raises(TypeError, match="use_omega"):
        _tiny_layer(use_omega=False)


def test_removed_clamp_min_is_rejected():
    with pytest.raises(TypeError, match="clamp_min"):
        _tiny_layer(clamp_min=None)


def test_removed_short_conv_is_rejected():
    for option, value in (
        ("use_short_conv", False),
        ("conv_size", 4),
        ("conv_bias", False),
    ):
        with pytest.raises(TypeError, match=option):
            _tiny_layer(**{option: value})


@pytest.mark.parametrize("feature_map", ["hedgehog", "dpfp", "t2r", "hedgehog2", "favor"])
def test_nonstable_feature_maps_are_rejected_by_layer(feature_map):
    kwargs = dict(feature_map=feature_map)
    if feature_map in ("hedgehog2", "favor"):
        kwargs.update(num_kv_heads=4, num_state_heads=4)
    with pytest.raises(AssertionError, match="unsupported feature_map"):
        _tiny_layer(**kwargs)


def test_config_without_selector_constructs_ark_block():
    config = ArkConfig(
        hidden_size=8,
        num_heads=4,
        num_kv_heads=2,
        num_state_heads=2,
        head_qk_dim=4,
        head_v_dim=4,
        feature_map="1+elu",
    )

    assert isinstance(ArkBlock(config, layer_idx=0).attn, Ark)


def test_per_query_head_decay_is_rejected_by_layer():
    with pytest.raises(
        AssertionError,
        match="num_state_heads must equal num_kv_heads",
    ):
        _tiny_layer(num_state_heads=4)


def test_ark_norm_eps_reaches_layer():
    config = ArkConfig(
        hidden_size=8,
        hidden_ratio=2,
        num_hidden_layers=1,
        num_heads=2,
        num_kv_heads=1,
        num_state_heads=1,
        head_qk_dim=4,
        head_v_dim=4,
        feature_map="1+elu",
        use_output_gate=False,
        fuse_norm=False,
        fuse_swiglu=False,
        norm_eps=2e-5,
    )
    block = ArkBlock(config, 0)

    assert config.norm_eps == block.attn.norm_eps == block.attn_norm.eps == 2e-5


def test_unknown_ark_layer_options_are_rejected():
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        _tiny_layer(unknown_option=True)


@pytest.mark.usefixtures("ark_cuda_defaults")
def test_ark_layer_rejects_fp16():
    layer = _tiny_layer()
    hidden_states = torch.zeros(1, 1, layer.hidden_size, dtype=torch.float16)

    with pytest.raises(AssertionError, match="must be FP32 or BF16"):
        layer(hidden_states)


@pytest.mark.parametrize("feature_map", ["swish", "gelu", "hadamard"])
def test_signed_feature_map_configs_are_rejected(feature_map):
    with pytest.raises(ValueError, match="unsupported feature_map"):
        ArkConfig(feature_map=feature_map)


@pytest.mark.usefixtures("ark_cuda_defaults")
def test_router_default_is_checkpoint_compatible():
    layer = _tiny_layer()

    assert not hasattr(layer, "router_norm")
    assert layer.input_proj.router_proj.weight.shape == (layer.num_kv_heads, layer.hidden_size)
    assert layer.input_proj.router_proj.bias is None

    x = torch.randn(2, 3, layer.hidden_size)
    router_logits = project_ark(layer, x).router_logits
    from fla.ops.ark.routing import routing_masks_from_logits
    _, soft, linear = routing_masks_from_logits(router_logits, layer.router_threshold, layer.num_state_heads)

    assert router_logits.shape == (2, 3, layer.num_kv_heads)
    torch.testing.assert_close(router_logits, layer.input_proj.router_proj(x), rtol=0, atol=0)


@pytest.mark.parametrize("checkpoint", [None, False, True])
@pytest.mark.parametrize("with_auxiliary", [False, True])
def test_block_output_fields_and_checkpoint_gradients(checkpoint, with_auxiliary):
    from types import SimpleNamespace

    from torch.utils.checkpoint import checkpoint as run_checkpoint

    from fla.models.ark.modeling_ark import ArkBlockOutput

    class Attention(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            auxiliary = None
            if with_auxiliary:
                auxiliary = {
                    "alignment": hidden_states.square().sum(),
                    "linear_sum": hidden_states.sum(dim=-1),
                    "token_count": torch.ones(hidden_states.shape[:-1]),
                }
            return hidden_states, None, None, auxiliary

    # Exercise the real block forward on CPU, isolating the output contract.
    block = ArkBlock.__new__(ArkBlock)
    torch.nn.Module.__init__(block)
    block.config = SimpleNamespace(fuse_norm=False)
    block.attn_norm = torch.nn.Identity()
    block.attn = Attention()
    block.mlp_norm = torch.nn.Identity()
    block.mlp = torch.nn.Identity()
    x = torch.tensor([[1.0, 2.0]], requires_grad=True)
    if checkpoint is None:
        output = block(x)
    else:
        output = ArkBlockOutput(*run_checkpoint(block, x, use_reentrant=checkpoint))
    assert isinstance(output, ArkBlockOutput)
    assert len(output) == 6
    assert output.attentions is None
    assert output.past_key_values is None
    torch.testing.assert_close(output.hidden_states, 4 * x, rtol=0, atol=0)
    loss = output.hidden_states.sum()
    if with_auxiliary:
        torch.testing.assert_close(output.alignment, x.square().sum(), rtol=0, atol=0)
        torch.testing.assert_close(output.linear_sum, x.sum(dim=-1), rtol=0, atol=0)
        torch.testing.assert_close(output.token_count, torch.ones(1), rtol=0, atol=0)
        loss = loss + output.alignment + output.linear_sum.sum()
    else:
        assert output.alignment is output.linear_sum is output.token_count is None
    loss.backward()
    expected = 5 + 2 * x.detach() if with_auxiliary else torch.full_like(x, 4)
    torch.testing.assert_close(x.grad, expected, rtol=0, atol=0)


@pytest.mark.parametrize('settings', [
    dict(router_threshold=0.25, gate_logit_normalizer=8, num_aux_queries=3,
         qk_norm=False, use_output_gate=False, use_output_norm=False,
         packed_projections=False, detach_inputs_for_aux_loss=False),
    dict(router_threshold=0.75, gate_logit_normalizer=4, num_aux_queries=7,
         qk_norm=True, use_output_gate=True, use_output_norm=True,
         packed_projections=True, detach_inputs_for_aux_loss=True),
])
def test_config_values_reach_attention_after_serialization(settings):
    config = ArkConfig(hidden_size=32, num_heads=2, num_kv_heads=1,
                       num_state_heads=1, head_qk_dim=16, head_v_dim=16,
                       lora_rank_q=0, lora_rank_k=0, **settings)
    restored = ArkConfig.from_dict(config.to_dict())
    layer = ArkBlock(restored, layer_idx=0).attn
    for name, expected in settings.items():
        assert getattr(layer, name) == expected, name
