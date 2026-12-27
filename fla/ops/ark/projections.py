"""Ark projections with one interface for packed and ordinary execution.

Single-token execution keeps projection views. Longer sequences materialize
V, decay and router streams for their prefill consumers.
The owned model path prepares storage at construction and shares projection
execution across training, prefill and decode.
"""
from typing import NamedTuple

import torch

from fla.modules.linear import Linear, LinearOverlap


def _prepare_qkv_features(owner, projected):
    """Prepare head layouts and LoRA features from completed input projections."""
    q, k, v = (projected[name] for name in ("q_proj", "k_proj", "v_proj"))
    q = q.unflatten(-1, (owner.num_heads, owner.head_qk_dim))
    k = k.unflatten(-1, (owner.num_kv_heads, owner.head_qk_dim))
    v = v.unflatten(-1, (owner.num_kv_heads, owner.head_v_dim))

    if not owner.lora_rank_q and not owner.lora_rank_k:
        return q, k, v, q, k
    qf = projected["q_feature_preactivation"] if owner.lora_rank_q else projected["q_proj"]
    kf = projected["k_feature_preactivation"] if owner.lora_rank_k else projected["k_proj"]
    return (q, k, v, qf.unflatten(-1, (owner.num_heads, owner.head_qk_dim)),
            kf.unflatten(-1, (owner.num_state_heads, owner.head_qk_dim)))


class ArkProjectionOutputs(NamedTuple):
    """Projection outputs independent of packing or fusion strategy."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    q_feature_preactivation: torch.Tensor
    k_feature_preactivation: torch.Tensor
    decay_logits: torch.Tensor
    router_logits: torch.Tensor
    output_gate: torch.Tensor | None


def project_ark(layer, hidden_states, *, is_decode=False) -> ArkProjectionOutputs:
    """Request completed projections and adapt their head layouts for Ark."""
    projection = layer.input_proj
    options = {}
    if is_decode and type(projection) is Linear:
        overlap = LinearOverlap("staged")
        if projection.supports_weight_overlap(hidden_states, overlap):
            options["overlap_weights"] = overlap
    projected = projection(
        hidden_states,
        contiguous_outputs=() if hidden_states.shape[1] == 1 else ("v_proj", "f_proj", "router_proj"),
        detach_input="router_proj" if layer.training and layer.detach_inputs_for_aux_loss else None,
        **options,
    )
    return prepare_projection_outputs(layer, projected)


def prepare_projection_outputs(layer, projected):
    q, k, v, q_feature, k_feature = _prepare_qkv_features(layer, projected)
    return ArkProjectionOutputs(q, k, v, q_feature, k_feature,
                                projected["f_proj"], projected["router_proj"], projected.get("g_proj"))
