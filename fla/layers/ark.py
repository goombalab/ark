from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Literal, Optional, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from fla.modules import FusedRMSNormGated, LayerNorm, RMSNorm
from fla.ops.ark.materialize import (
    check_attention_matrix_size,
)
from fla.ops.ark.attention import ark_attention
from fla.modules.fused_norm_gate import rms_norm_with_projected_gate
from fla.modules.linear import Linear, Projection
from fla.ops.ark.projections import project_ark

from fla.modules.activations import (
    LOG_ACT2FN,
    NONNEG_ACT2FN,
)

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack
    from fla.models.utils import Cache


def _validate_forward_contract(
    *,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    layer_state,
    cu_seqlens: Optional[torch.LongTensor],
    use_cache: bool,
    output_attentions: bool,
    kwargs: Dict,
) -> bool:
    assert cu_seqlens is None, "cu_seqlens is not supported"
    assert not output_attentions or not use_cache, (
        "output_attentions requires use_cache=False"
    )
    assert hidden_states.dtype in (torch.float32, torch.bfloat16), (
        "Ark hidden_states must be FP32 or BF16"
    )
    assert kwargs.get("window_size") is None, "window_size is unsupported"

    if layer_state is None:
        assert not use_cache, "use_cache=True requires StaticArkCache"
    else:
        from fla.models.ark.ark_cache import StaticArkLayerState

        assert isinstance(layer_state, StaticArkLayerState), (
            "Ark only supports StaticArkCache"
        )
        assert use_cache or layer_state.is_kv_empty, (
            "nonempty cache requires use_cache=True"
        )

    # A one-token prompt with a fresh cache is prefill; only an already initialized
    # cache can turn a one-token call into decode.
    is_decode = (
        use_cache
        and hidden_states.shape[1] == 1
        and not layer_state.is_kv_empty
    )
    if attention_mask is not None:
        assert attention_mask.ndim == 2, (
            "attention_mask must have shape [B, T]"
        )
        if not is_decode:
            assert tuple(attention_mask.shape) == tuple(hidden_states.shape[:2]), (
                "prefill attention_mask must match hidden_states [B, T]"
            )
            torch._assert_async(
                attention_mask.to(torch.bool).all(),
                "Ark prefill does not support padded or variable-length inputs",
            )

    if is_decode:
        assert layer_state.has_recurrent_state, (
            "log-state decode requires initialized recurrent state"
        )
        if attention_mask is not None:
            torch._assert_async(
                attention_mask[:, -1].to(torch.bool).all(),
                "cached decode does not support a padded current token",
            )
    elif layer_state is not None:
        assert layer_state.recurrent_state is None, (
            "prefill append is unsupported"
        )
        assert layer_state.is_kv_empty, "prefill requires an empty cache"

    return is_decode


class Ark(nn.Module):
    """Ark mixer combining packed forgetting attention and recurrent attention."""

    # ArkConfig is the single source of defaults for config-backed options.
    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: Optional[int],
        num_state_heads: Optional[int],
        head_qk_dim: Optional[int],
        head_v_dim: Optional[int],
        feature_map: Optional[str],
        lora_rank_q: int,
        lora_rank_k: int,
        use_output_gate: bool,
        norm_eps: float,
        gate_logit_normalizer: int,
        layer_idx: Optional[int] = None,
        router_threshold: float,
        router_bias: bool,
        decay_type: str,
        qk_norm: bool,
        qk_norm_type: Literal["rmsnorm", "layernorm"],
        num_aux_queries: int,
        detach_inputs_for_aux_loss: bool = True,
        use_nope: bool,
        use_output_norm: bool = True,
        packed_projections: bool = True,
    ) -> None:
        super().__init__()
        assert feature_map in ("relu", "1+elu", "exp"), f"unsupported feature_map: {feature_map!r}"
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else self.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        # Recurrence and decay share the KV-head layout.
        self.num_state_heads = self.num_kv_heads if num_state_heads is None else num_state_heads
        assert self.num_state_heads == self.num_kv_heads, "num_state_heads must equal num_kv_heads"

        if not isinstance(packed_projections, bool):
            raise TypeError("packed_projections must be a bool")
        self.packed_projections = packed_projections
        self.hidden_size = int(hidden_size)
        # Explicit head dims decouple projection width from hidden_size / num_heads.
        self.head_qk_dim = int(head_qk_dim) if head_qk_dim is not None else self.hidden_size // self.num_heads
        self.head_v_dim  = int(head_v_dim)  if head_v_dim  is not None else self.hidden_size // self.num_heads
        self.key_dim   = self.num_heads * self.head_qk_dim
        self.value_dim = self.num_heads * self.head_v_dim
        self.use_output_gate = use_output_gate
        self.use_output_norm = use_output_norm
        self.layer_idx = layer_idx
        self.lora_rank_q = int(lora_rank_q)
        self.lora_rank_k = int(lora_rank_k)
        self.router_threshold = router_threshold
        self.router_bias = bool(router_bias)
        self.norm_eps = norm_eps
        self.feature_map = feature_map
        self.linear_scale = self.head_qk_dim ** -0.5
        self.decay_type = decay_type
        self.qk_norm = qk_norm
        self.num_aux_queries = num_aux_queries
        self.detach_inputs_for_aux_loss = bool(detach_inputs_for_aux_loss)
        self.use_nope = bool(use_nope)

        assert decay_type in ["default", "Mamba2"], f"decay_type must be one of ['default', 'Mamba2'], got {decay_type!r}"
        assert qk_norm_type in ("rmsnorm", "layernorm"), f"qk_norm_type must be 'rmsnorm' or 'layernorm', got {qk_norm_type!r}"
        assert self.num_heads % self.num_kv_heads == 0, f"num_heads must be divisible by num_kv_heads of {num_kv_heads}"
        # The recurrent algorithm is independent of the feature map; strict
        # preactivations are still retained for the auxiliary objective.
        self.log_feature_fn = LOG_ACT2FN[feature_map]
        self.feature_map_fn = NONNEG_ACT2FN[feature_map]

        projections = {
            "q_proj": Projection(hidden_size, self.key_dim),
            "k_proj": Projection(hidden_size, self.num_kv_heads * self.head_qk_dim),
            "v_proj": Projection(hidden_size, self.num_kv_heads * self.head_v_dim),
            "f_proj": Projection(hidden_size, self.num_state_heads, bias=decay_type != "Mamba2"),
            "router_proj": Projection(hidden_size, self.num_kv_heads, bias=self.router_bias),
        }
        if use_output_gate:
            projections["g_proj"] = Projection(hidden_size, self.value_dim, amp_output_dtype=torch.float32)
        if self.lora_rank_q:
            projections["q_feature_preactivation"] = Projection(
                base_proj=projections["q_proj"], lora_dim=self.lora_rank_q,
            )
        if self.lora_rank_k:
            projections["k_feature_preactivation"] = Projection(
                base_proj=projections["k_proj"], lora_dim=self.lora_rank_k,
            )
        self.input_proj = Linear(projections, pack=packed_projections)
        if decay_type == "Mamba2":
            dt_min, dt_max = 0.001, 0.1
            A = torch.empty(self.num_state_heads, dtype=torch.float32).uniform_(0, 16)
            self.A_log = nn.Parameter(torch.log(A))
            self.A_log._no_weight_decay = True
            dt = torch.exp(
                torch.rand(self.num_state_heads) * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            )
            # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias = nn.Parameter(inv_dt)
            self.dt_bias._no_weight_decay = True
        else:
            self.A_log = None
            self.dt_bias = None

        self._set_parameter_policies()
        self.register_load_state_dict_post_hook(Ark._restore_parameter_policies)

        if use_output_norm:
            self.o_norm = (
                FusedRMSNormGated(self.head_v_dim, eps=norm_eps)
                if use_output_gate else RMSNorm(self.head_v_dim, eps=norm_eps)
            )

        if self.qk_norm:
            _qk_norm_cls = RMSNorm if qk_norm_type == "rmsnorm" else LayerNorm
            self.q_norm_attn = _qk_norm_cls(self.head_qk_dim, eps=norm_eps)
            self.k_norm_attn = _qk_norm_cls(self.head_qk_dim, eps=norm_eps)
            self.q_norm_lin = _qk_norm_cls(self.head_qk_dim, eps=norm_eps)
            self.k_norm_lin = _qk_norm_cls(self.head_qk_dim, eps=norm_eps)

        self.o_proj = Linear({
            "output": Projection(self.value_dim, hidden_size, amp_output_dtype=torch.float32),
        }, pack=packed_projections)
        self.gate_logit_normalizer = gate_logit_normalizer

        from fla.ops.ark.routing import RouterStats
        from fla.models.ark.ark_aux_loss import AuxLoss

        self.router_stats = RouterStats(self.num_kv_heads)
        self.aux_loss = AuxLoss(
            num_aux_queries=self.num_aux_queries,
            router_threshold=self.router_threshold,
            feature_map=self.feature_map,
            detach_inputs_for_aux_loss=self.detach_inputs_for_aux_loss,
        )
        self.set_metrics_enabled()

    @torch.no_grad()
    def get_layer_stats(self, all_reduce: bool = True) -> Dict[str, torch.Tensor]:
        stats: Dict[str, torch.Tensor] = {}
        stats.update(self.router_stats.get_stats(all_reduce=all_reduce))
        stats.update(self.router_stats.get_head_compression_stats(all_reduce=all_reduce))
        return stats

    def set_metrics_enabled(
        self,
        *,
        router_stats: bool = True,
    ) -> None:
        self.router_stats.enabled = bool(router_stats)

    @property
    def attention_output_fp32(self):
        """Keep the attention/output boundary precise in FP32-weight AMP training.

        The output projection defines this boundary's storage precision, independent
        of how input projections are grouped or packed.
        """
        return (self.training and self.o_proj.storage_dtype == torch.float32
                and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16)

    def _set_parameter_policies(self):
        self.input_proj.router_proj.weight._no_weight_decay = True
        if self.input_proj.router_proj.bias is not None:
            self.input_proj.router_proj.bias._no_weight_decay = True
        if self.A_log is not None:
            self.A_log._no_weight_decay = True
        if self.dt_bias is not None:
            self.dt_bias._no_weight_decay = True
            self.dt_bias._no_reinit = True

    @staticmethod
    def _restore_parameter_policies(module, incompatible_keys):
        module._set_parameter_policies()

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._set_parameter_policies()
        return result

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        cu_seqlens: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = False,
        output_attentions: Optional[bool] = False,
        aux_idx_all: Optional[torch.Tensor] = None,
        attention_max_elements: Optional[int] = None,
        norm_workspace=None,
        prefill_q_pos_start: Optional[torch.Tensor] = None,
        aux_loss_state=None,
        prepared_projections=None,
        fuse_output=False,
        **kwargs: Unpack[Dict],
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[Cache],
        Optional[Dict[str, torch.Tensor]],
    ]:
        if not hidden_states.is_cuda:
            raise ValueError("Ark.forward requires CUDA hidden_states; CPU execution is not supported")
        use_cache = bool(use_cache)
        output_attentions = bool(output_attentions)
        if output_attentions:
            batch_size, q_len = hidden_states.shape[:2]
            check_attention_matrix_size(
                batch_size,
                self.num_heads,
                q_len,
                q_len,
                attention_max_elements,
            )
        layer_state = None
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            layer_state = past_key_values[self.layer_idx]
        is_decode = _validate_forward_contract(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            layer_state=layer_state,
            cu_seqlens=cu_seqlens,
            use_cache=use_cache,
            output_attentions=output_attentions,
            kwargs=kwargs,
        )
        projected = prepared_projections
        if projected is None:
            projected = project_ark(self, hidden_states, is_decode=is_decode)
        load_output_weights_early = (
            is_decode
            and not (self.use_output_gate or self.use_output_norm)
            and self.o_proj.can_load_weights_early(hidden_states)
        )
        result = ark_attention(
            self, hidden_states, projected, is_decode=is_decode,
            layer_state=layer_state, use_cache=use_cache,
            output_attentions=output_attentions, aux_idx_all=aux_idx_all,
            prefill_q_pos_start=prefill_q_pos_start,
            aux_loss_state=aux_loss_state, load_output_weights_early=load_output_weights_early,
        )
        output = result.output
        gate = None
        if self.use_output_gate:
            assert projected.output_gate is not None, "output gating requires a projected gate"
            gate = projected.output_gate.unflatten(-1, (self.num_heads, self.head_v_dim))

        if fuse_output:
            from fla.ops.ark.training import project_output
            output = project_output(self, output, gate)
        else:
            if self.use_output_norm:
                if gate is None:
                    output = self.o_norm(output, workspace=norm_workspace)
                else:
                    output = rms_norm_with_projected_gate(self.o_norm, output, gate)
            elif gate is not None:
                output = output * F.silu(gate)

            output = output.flatten(-2)
            output = self.o_proj(output, load_weights_early=load_output_weights_early)["output"]
        return output, result.attentions, past_key_values, result.aux_losses


__all__ = ["Ark"]
