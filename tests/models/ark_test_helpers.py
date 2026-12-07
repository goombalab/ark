"""Shared Ark layer, model, and cache builders for tests."""

import torch

from fla.layers.ark import Ark
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkForCausalLM
from fla.models.ark.ark_cache import StaticArkLayerState
from fla.ops.ark.state import LogArkState


def _tiny_layer(**kwargs):
    config = ArkConfig()
    defaults = dict(
        packed_projections=True,
        hidden_size=8,
        num_heads=4,
        num_kv_heads=2,
        num_state_heads=2,
        head_qk_dim=4,
        head_v_dim=4,
        feature_map="1+elu",
        lora_rank_q=config.lora_rank_q,
        lora_rank_k=config.lora_rank_k,
        layer_idx=0,
        use_output_gate=False,
        norm_eps=config.norm_eps,
        gate_logit_normalizer=config.gate_logit_normalizer,
        router_threshold=config.router_threshold,
        router_bias=config.router_bias,
        decay_type=config.decay_type,
        qk_norm=config.qk_norm,
        qk_norm_type=config.qk_norm_type,
        num_aux_queries=config.num_aux_queries,
        use_nope=config.use_nope,
    )
    defaults.update(kwargs)
    return Ark(**defaults)


def _small_config(
    feature_map: str, *, num_hidden_layers: int = 1,
    state_dtype=torch.float32,
) -> ArkConfig:
    return ArkConfig(
        recurrent_state_dtype=str(state_dtype).removeprefix("torch."),
        hidden_size=64,
        hidden_ratio=2,
        num_hidden_layers=num_hidden_layers,
        num_heads=2,
        num_kv_heads=1,
        num_state_heads=1,
        head_qk_dim=16,
        head_v_dim=16,
        feature_map=feature_map,
        vocab_size=128,
        use_output_gate=False,
        qk_norm=False,
        fuse_norm=False,
        fuse_swiglu=False,
        fuse_cross_entropy=False,
        alignment_weight=0.0,
    )


def _small_inference_model(config: ArkConfig) -> ArkForCausalLM:
    return ArkForCausalLM(config).cuda().float().eval()


def state(b, h, k, v, dtype, cap=16, state_dtype=torch.float32):
    s = StaticArkLayerState(b, cap, h, h * 2, k, v, torch.device("cuda"), dtype, recurrent_state_dtype=state_dtype)
    s.initialize_recurrent_state(
        LogArkState(
            torch.zeros(b, h, k, v, device="cuda"), torch.zeros(b, h, k, device="cuda")
        )
    )
    for name in [
        "_k",
        "_v",
        "_key_idx",
        "_logk",
        "_log_cum",
        "_last_log_cum",
        "_last_log_cum_snapshot",
        "_q_pos_start",
        "_decode_pos_snapshot",
        "_n_valid",
    ]:
        getattr(s, name).zero_()
    s._pos.copy_(torch.arange(b, device="cuda") % 3)
    return s


def make_state(b, h, k, v, dtype, cap=16, state_dtype=torch.float32):
    st = StaticArkLayerState(b, cap, h, h*2, k, v, torch.device('cuda'), dtype, recurrent_state_dtype=state_dtype)
    st.initialize_recurrent_state(LogArkState(
        torch.zeros(b,h,k,v,device='cuda'), torch.zeros(b,h,k,device='cuda')))
    return st


def attention_config() -> ArkConfig:
    return ArkConfig(
        hidden_size=8,
        hidden_ratio=2,
        num_hidden_layers=1,
        num_heads=2,
        num_kv_heads=1,
        num_state_heads=1,
        head_qk_dim=4,
        head_v_dim=4,
        use_output_gate=False,
        fuse_norm=False,
        fuse_swiglu=False,
        vocab_size=16,
        use_cache=True,
    )


@torch.no_grad()
def restore_projection_samples(layer, rng_state, *, replacement_q_rank=None, replacement_router_bias=False):
    """Pin seeded regression operands to main's projection initialization order.

    Explicitly generate the original native Linear samples, then copy values
    into the current owner. This does not depend on its construction order.
    The final RNG position also preserves the original subsequent input samples.
    """
    torch.random.set_rng_state(rng_state)
    modules = {}
    rank_q = 4 if replacement_q_rank is not None else layer.lora_rank_q
    for name, rank, width in (("q_feature_preactivation", rank_q, layer.key_dim),
                              ("k_feature_preactivation", layer.lora_rank_k,
                               layer.num_state_heads * layer.head_qk_dim)):
        if rank:
            modules[name] = torch.nn.Sequential(torch.nn.Linear(layer.hidden_size, rank, bias=False),
                                                torch.nn.Linear(rank, width, bias=False))
    for name in ("q_proj", "k_proj", "v_proj", "f_proj", "router_proj", "g_proj"):
        if name in layer.input_proj._modules:
            child = layer.input_proj.get_submodule(name)
            # Higher-order regression added its biased router after construction.
            bias = False if name == "router_proj" and replacement_router_bias else child.bias is not None
            modules[name] = torch.nn.Linear(child.in_features, child.out_features, bias=bias)
    output = layer.o_proj.get_submodule("output")
    output_values = torch.nn.Linear(output.in_features, output.out_features, bias=False)
    if replacement_q_rank is not None:
        modules["q_feature_preactivation"] = torch.nn.Sequential(
            torch.nn.Linear(layer.hidden_size, replacement_q_rank, bias=False),
            torch.nn.Linear(replacement_q_rank, layer.key_dim, bias=False))
    if replacement_router_bias:
        modules["router_proj"] = torch.nn.Linear(layer.hidden_size, layer.num_kv_heads, bias=True)
    for name, module in modules.items():
        # Match main's BF16 layer fixture before .float() in AMP regressions.
        replacement = ((name == "q_feature_preactivation" and replacement_q_rank is not None)
                       or (name == "router_proj" and replacement_router_bias))
        state = {key: value if replacement else value.bfloat16()
                 for key, value in module.state_dict().items()}
        layer.input_proj.get_submodule(name).load_state_dict(state)
    output.load_state_dict({"weight": output_values.weight.bfloat16()})


def storage_contract_model(feature, state_dtype="float32"):
    return ArkForCausalLM(ArkConfig(
        hidden_size=64, hidden_ratio=2, num_hidden_layers=1, vocab_size=128,
        num_heads=4, num_kv_heads=2, num_state_heads=2,
        head_qk_dim=16, head_v_dim=16,
        feature_map=feature, qk_norm=True, use_output_gate=True,
        fuse_cross_entropy=False, use_cache=False, recurrent_state_dtype=state_dtype,
    )).cuda()
