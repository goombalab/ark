import pytest
import torch

from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkForCausalLM, ArkModel


def config(packed_projections=True):
    return ArkConfig(
        hidden_size=64, num_hidden_layers=1, num_heads=4, num_kv_heads=2,
        num_state_heads=2, head_qk_dim=16, head_v_dim=16, intermediate_size=128,
        vocab_size=128, feature_map="1+elu", lora_rank_q=4, lora_rank_k=4, packed_projections=packed_projections,
    )


@pytest.mark.parametrize("source_packed", [False, True])
@pytest.mark.parametrize("target_packed", [False, True])
def test_model_state_dict_compatibility(source_packed, target_packed):
    source = ArkForCausalLM(config(source_packed))
    target = ArkForCausalLM(config(target_packed))
    pointer = next(target.parameters()).data_ptr()
    target.load_state_dict(source.state_dict(), strict=True)
    assert next(target.parameters()).data_ptr() == pointer
    for name, value in source.state_dict().items():
        assert torch.equal(value, target.state_dict()[name]), name
    assert target.model.layers[0].attn.input_proj.router_proj.weight._no_weight_decay


@pytest.mark.parametrize("shard_size", ["30KB", "1GB"])
@pytest.mark.parametrize("source_packed", [False, True])
def test_pretrained_roundtrip(tmp_path, shard_size, source_packed):
    source = ArkForCausalLM(config(source_packed))
    source.save_pretrained(tmp_path, max_shard_size=shard_size)
    target, info = ArkForCausalLM.from_pretrained(
        tmp_path, packed_projections=True, output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert not info["mismatched_keys"]
    assert target.model.layers[0].attn.input_proj.router_proj.weight._no_weight_decay
    for name, value in source.state_dict().items():
        assert torch.equal(value, target.state_dict()[name]), name


def test_pretrained_base_model_prefix(tmp_path):
    source = ArkForCausalLM(config())
    source.save_pretrained(tmp_path)
    target = ArkModel.from_pretrained(tmp_path)
    for name, value in source.model.state_dict().items():
        assert torch.equal(value, target.state_dict()[name]), name


@pytest.mark.parametrize("packed_projections", [False, True])
def test_assign_load_restores_parameter_policies(packed_projections):
    c = config(packed_projections)
    c.decay_type = "Mamba2"
    c.router_bias = True
    model = ArkForCausalLM(c)
    model.load_state_dict(model.state_dict(), assign=True)
    attn = model.model.layers[0].attn
    assert attn.input_proj.router_proj.weight._no_weight_decay
    assert attn.input_proj.router_proj.bias._no_weight_decay
    assert attn.A_log._no_weight_decay
    assert attn.dt_bias._no_weight_decay and attn.dt_bias._no_reinit


@pytest.mark.parametrize("packed_projections", [False, True])
def test_pretrained_parameter_policies_and_storage(tmp_path, packed_projections):
    c = config(packed_projections)
    c.decay_type = "Mamba2"
    c.router_bias = True
    source = ArkForCausalLM(c)
    source.save_pretrained(tmp_path, max_shard_size="30KB")
    target, info = ArkForCausalLM.from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    attn = target.model.layers[0].attn
    assert attn.input_proj.router_proj.weight._no_weight_decay
    assert attn.input_proj.router_proj.bias._no_weight_decay
    assert attn.A_log._no_weight_decay
    assert attn.dt_bias._no_weight_decay and attn.dt_bias._no_reinit
    for name, value in source.state_dict().items():
        assert torch.equal(value, target.state_dict()[name]), name
    if packed_projections:
        packed = attn.input_proj
        offset = 0
        for weight in packed.weight_views():
            assert weight.data_ptr() == packed._packed_weight[offset:].data_ptr()
            offset += weight.shape[0]


@pytest.mark.parametrize("packed_projections", [False, True])
def test_pretrained_base_to_task_native_keys(tmp_path, packed_projections):
    source = ArkModel(config(packed_projections))
    source.save_pretrained(tmp_path, max_shard_size="30KB")
    target, info = ArkForCausalLM.from_pretrained(
        tmp_path, output_loading_info=True, device_map={"": "cpu"}, torch_dtype=torch.bfloat16,
    )
    assert not info["unexpected_keys"] and not info["mismatched_keys"]
    assert all(key.startswith("lm_head.") for key in info["missing_keys"])
    assert not any(p.is_meta for p in target.parameters())
    assert target.model.layers[0].attn.input_proj.storage_dtype == torch.bfloat16
    for name, value in source.state_dict().items():
        loaded = target.model.state_dict()[name]
        assert torch.equal(value.to(loaded.dtype), loaded), name
    assert target.model.layers[0].attn.input_proj.router_proj.weight._no_weight_decay


def test_pretrained_preserves_shard_streaming(tmp_path, monkeypatch):
    from transformers.modeling_utils import PreTrainedModel
    source = ArkForCausalLM(config())
    source.save_pretrained(tmp_path, max_shard_size="30KB")
    original = PreTrainedModel._load_pretrained_model.__func__
    calls = []

    def inspect_load(cls, model, state_dict, checkpoint_files, path, **kwargs):
        assert state_dict is None
        assert len(checkpoint_files) > 1
        assert kwargs["sharded_metadata"] is not None
        calls.append(checkpoint_files)
        return original(cls, model, state_dict, checkpoint_files, path, **kwargs)

    monkeypatch.setattr(PreTrainedModel, "_load_pretrained_model", classmethod(inspect_load))
    ArkForCausalLM.from_pretrained(tmp_path)
    assert len(calls) == 1


def test_pretrained_reports_missing_and_invalid_shapes():
    model = ArkForCausalLM(config())
    state = model.state_dict()
    key = "model.layers.0.attn.input_proj.q_proj.weight"
    native = "model.layers.0.attn.input_proj.q_proj.weight"
    del state[key]
    target, info = ArkForCausalLM.from_pretrained(
        None, config=config(), state_dict=state, output_loading_info=True,
    )
    assert info["missing_keys"] == [native]
    assert not any(p.is_meta for p in target.parameters())
    state[key] = torch.zeros(1, 1)
    with pytest.raises(RuntimeError, match="size mismatch"):
        ArkForCausalLM.from_pretrained(None, config=config(), state_dict=state)


def test_failed_leaf_load_keeps_completed_parameters_owned():
    model = ArkForCausalLM(config())
    owner = model.model.layers[0].attn.input_proj
    child = owner.router_proj
    replacement = torch.ones_like(child.weight)
    child.load_state_dict({"weight": replacement}, assign=True)
    with pytest.raises(RuntimeError, match="size mismatch"):
        owner.q_proj.load_state_dict({"weight": torch.zeros(1, 1)}, assign=True)
    assert child.weight._no_weight_decay
    assert torch.equal(child.weight, replacement)
    offset = 0
    for weight in owner.weight_views():
        assert weight.data_ptr() == owner._packed_weight[offset:].data_ptr()
        offset += weight.shape[0]
    assert not any("_linear_parameter_policies" in m.__dict__ for m in owner.modules())


def test_packed_projections_bool_config():
    for packed in (False, True):
        c = config(packed)
        assert c.to_dict()["packed_projections"] is packed
        assert "projection_type" not in c.to_dict()
        model = ArkForCausalLM(c)
        assert model.model.layers[0].attn.input_proj.pack is packed
    for value in ("packed", "false", 0, 1):
        with pytest.raises(TypeError, match="must be a bool"):
            ArkConfig(packed_projections=value)
        with pytest.raises(TypeError, match="must be a bool"):
            ArkConfig.from_dict({}, packed_projections=value)


def test_ark_has_only_native_projection_children():
    model = ArkForCausalLM(config())
    attn = model.model.layers[0].attn
    assert not hasattr(attn, "_projection_aliases")
    assert not hasattr(attn, "q_proj")
    assert not hasattr(attn, "q_lora_proj")
    assert not hasattr(attn.input_proj, "projections")
    assert attn.input_proj.q_feature_preactivation is attn.input_proj.get_submodule("q_feature_preactivation")
    assert "model.layers.0.attn.input_proj.q_feature_preactivation.0.weight" in model.state_dict()
