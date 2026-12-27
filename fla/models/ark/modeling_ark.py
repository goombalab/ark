# -*- coding: utf-8 -*-

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, NamedTuple, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.utils.checkpoint
from transformers import PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.utils import logging

from fla.layers.ark import Ark
from fla.models.ark.configuration_ark import ArkConfig
from fla.ops.ark.attention import enable_eager_cuda_launchers
from fla.ops.ark.training import ResidualPair, project_mlp, project_residual, supports_training_fusion
from fla.models.ark.ark_cache import StaticArkCache
from fla.models.ark.ark_aux_loss import AuxLossForward
from fla.modules import FusedCrossEntropyLoss, FusedLinearCrossEntropyLoss
from fla.modules import GatedMLP as GLAMLP
from fla.modules import RMSNorm
from fla.modules.layernorm import NormalizationWorkspace
from fla.modules.l2warp import l2_warp

try:
    from torch.distributed.tensor import DTensor
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed._tensor.placement_types import Placement, Replicate
except (ImportError, AttributeError):
    DTensor = None
    DeviceMesh = None
    Placement = None
    Replicate = None

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

logger = logging.get_logger(__name__)


def tensor_to_dtensor(
    tensor: torch.Tensor,
    device_mesh,
    current_placement,
    desired_placement=None,
    run_check: bool = False,
):
    """Convert a local tensor to DTensor with optional redistribution to match parameter placements."""
    if DTensor is None or Replicate is None or not isinstance(tensor, torch.Tensor):
        return tensor
    if isinstance(tensor, DTensor):
        return tensor
    if isinstance(current_placement, Placement):
        current_placement = [current_placement]
    dtensor = DTensor.from_local(
        tensor, device_mesh=device_mesh, run_check=run_check, placements=current_placement
    )
    if desired_placement is not None:
        if isinstance(desired_placement, Placement):
            desired_placement = [desired_placement]
        dtensor = dtensor.redistribute(
            device_mesh=device_mesh, placements=desired_placement, async_op=False
        )
    return dtensor


@dataclass
class ArkModelOutput(BaseModelOutputWithPast):
    """Decoder outputs, including the differentiable aggregated auxiliary loss."""

    accumulated_aux_loss: Optional[torch.Tensor] = None


@dataclass
class ArkCausalLMOutput(CausalLMOutputWithPast):
    """Language-model outputs with auxiliary loss separate from token loss."""

    aux_loss: Optional[torch.Tensor] = None


class ArkBlockOutput(NamedTuple):
    """Flat block outputs keep auxiliary tensors visible to checkpoint autograd."""

    hidden_states: torch.Tensor
    attentions: Optional[torch.Tensor]
    past_key_values: Optional[StaticArkCache]
    alignment: Optional[torch.Tensor]
    linear_sum: Optional[torch.Tensor]
    token_count: Optional[torch.Tensor]


class ArkBlock(nn.Module):
    def __init__(self, config: ArkConfig, layer_idx: int):
        super().__init__()

        self.config = config
        self.layer_idx = layer_idx

        self.attn_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(config.hidden_size, eps=config.norm_eps)
        self.attn = Ark(
            hidden_size=config.hidden_size,
            packed_projections=config.packed_projections,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            head_qk_dim=config.head_qk_dim,
            head_v_dim=config.head_v_dim,
            feature_map=config.feature_map,
            lora_rank_q=config.lora_rank_q,
            lora_rank_k=config.lora_rank_k,
            router_threshold=config.router_threshold,
            router_bias=config.router_bias,
            use_output_gate=config.use_output_gate,
            use_output_norm=config.use_output_norm,
            norm_eps=config.norm_eps,
            gate_logit_normalizer=config.gate_logit_normalizer,
            layer_idx=layer_idx,
            decay_type=config.decay_type,
            qk_norm=config.qk_norm,
            qk_norm_type=config.qk_norm_type,
            num_state_heads=config.num_state_heads,
            num_aux_queries=config.num_aux_queries,
            detach_inputs_for_aux_loss=config.detach_inputs_for_aux_loss,
            use_nope=config.use_nope,
        )
        self.mlp_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(config.hidden_size, eps=config.norm_eps)
        self.mlp = GLAMLP(
            hidden_size=config.hidden_size,
            hidden_ratio=config.hidden_ratio,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            fuse_swiglu=config.fuse_swiglu,
            fp32_projection_gradients=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[StaticArkCache] = None,
        use_cache: Optional[bool] = False,
        output_attentions: Optional[bool] = False,
        aux_idx_all: Optional[torch.Tensor] = None,
        norm_workspace=None,
        prefill_q_pos_start: Optional[torch.Tensor] = None,
        **kwargs: Unpack[Dict]
    ) -> ArkBlockOutput:
        fused = kwargs.pop("fuse_projections", False)
        defer_add = kwargs.pop("defer_residual", False)
        if isinstance(hidden_states, ResidualPair):
            residual, projections = project_residual(self.attn, self.attn_norm, hidden_states)
            kwargs["prepared_projections"] = projections
            hidden_states = residual
        else:
            residual = hidden_states
            hidden_states = (
                self.attn_norm(hidden_states, workspace=norm_workspace)
                if self.config.fuse_norm else self.attn_norm(hidden_states)
            )
        if fused:
            kwargs["fuse_output"] = True
        hidden_states, attentions, past_key_values, aux_losses = self.attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            aux_idx_all=aux_idx_all,
            norm_workspace=norm_workspace,
            prefill_q_pos_start=prefill_q_pos_start,
            **kwargs
        )
        
        if fused:
            residual, hidden_states = project_mlp(self.mlp, self.mlp_norm, hidden_states, residual)
        else:
            if self.config.fuse_norm:
                hidden_states, residual = self.mlp_norm(hidden_states, residual, True, workspace=norm_workspace)
            else:
                residual = residual + hidden_states
                hidden_states = self.mlp_norm(residual)
            hidden_states = self.mlp(hidden_states, **kwargs)
        hidden_states = ResidualPair(residual, hidden_states) if defer_add else residual + hidden_states

        return ArkBlockOutput(
            hidden_states=hidden_states,
            attentions=attentions,
            past_key_values=past_key_values,
            alignment=aux_losses["alignment"] if aux_losses is not None else None,
            linear_sum=aux_losses["linear_sum"] if aux_losses is not None else None,
            token_count=aux_losses["token_count"] if aux_losses is not None else None,
        )


class ArkPreTrainedModel(PreTrainedModel):

    config_class = ArkConfig
    base_model_prefix = 'model'
    supports_gradient_checkpointing = True
    _no_split_modules = ['ArkBlock']
    _supports_cache_class = True
    # Ark owns a recurrent cache whose state cannot be represented by
    # Transformers' DynamicCache.  Marking the model stateful also prevents
    # generation strategies that require speculative cache rollback.
    _is_stateful = True

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        """Tell GenerationMixin not to inject an incompatible DynamicCache."""

        return False

    def __init__(self, *inputs, **kwargs):
        super().__init__(*inputs, **kwargs)

    def _init_weights(
        self,
        module: nn.Module,
        prenorm_residual_strategy: Optional[str] = None,
        num_residuals_per_layer: int = 2,
    ):
        if isinstance(module, Ark):
            # Handle Mamba2 decay initialization
            if module.decay_type == "Mamba2" and module.A_log is not None and module.dt_bias is not None:
                # --- A_log --- (shape matches f_proj out_features == num_logf_heads)
                A = torch.empty(module.num_state_heads, dtype=torch.float32).uniform_(0, 16)
                with torch.no_grad():
                    A_log = torch.log(A)
                    if DTensor is not None and isinstance(module.A_log, DTensor):
                        A_log = tensor_to_dtensor(
                            tensor=A_log,
                            device_mesh=module.A_log.device_mesh,
                            current_placement=[Replicate()] * len(module.A_log.placements),
                            desired_placement=module.A_log.placements,
                            run_check=True,
                        )
                    module.A_log.copy_(A_log)
                module.A_log._no_weight_decay = True

                # --- dt_bias ---
                # hard coded for now
                dt_min = 0.001
                dt_max = 0.1
                dt_init_floor = 1e-4
                dt = torch.exp(
                    torch.rand(module.num_state_heads) * (math.log(dt_max) - math.log(dt_min))
                    + math.log(dt_min)
                )
                dt = torch.clamp(dt, min=dt_init_floor)
                # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
                inv_dt = dt + torch.log(-torch.expm1(-dt))
                with torch.no_grad():
                    if DTensor is not None and isinstance(module.dt_bias, DTensor):
                        inv_dt = tensor_to_dtensor(
                            tensor=inv_dt,
                            device_mesh=module.dt_bias.device_mesh,
                            current_placement=[Replicate()] * len(module.dt_bias.placements),
                            desired_placement=module.dt_bias.placements,
                            run_check=True,
                        )
                    module.dt_bias.copy_(inv_dt)
                # Just to be explicit. Without this we already don't put wd on dt_bias because of the check
                # name.endswith("bias") in param_grouping.py
                module.dt_bias._no_weight_decay = True
                module.dt_bias._no_reinit = True

            # Current Ark convention uses low router scores for the linear path,
            # while the original convention used high scores. Mirror the fresh
            # router initialization so the same seed selects the same physical
            # tokens for the linear/attention split.
            with torch.no_grad():
                module.input_proj.router_proj.weight.neg_()

        elif isinstance(module, (nn.Linear, nn.Conv1d)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif hasattr(module, 'reset_parameters'):
            module.reset_parameters()

        if prenorm_residual_strategy is not None:
            # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
            #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
            #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
            #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
            #
            # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
            p = None
            if hasattr(module, 'o_proj'):
                p = module.o_proj.weight
            elif hasattr(module, 'down_proj'):
                p = module.down_proj.weight
            if p is not None:
                # Special Scaled Initialization --> There are 2 Layer Norms per Transformer Block
                # Following Pytorch init, except scale by 1/sqrt(2 * n_layer)
                # We need to reinit p since this code could be called multiple times
                # Having just p *= scale would repeatedly scale it down
                if prenorm_residual_strategy == 'rescale':
                    nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                    with torch.no_grad():
                        p /= math.sqrt(num_residuals_per_layer * self.config.num_hidden_layers)
                elif prenorm_residual_strategy == 'zero':
                    nn.init.zeros_(p)
                else:
                    raise ValueError(f"Invalid prenorm_residual_strategy: {prenorm_residual_strategy}")


class ArkModel(ArkPreTrainedModel):

    def __init__(self, config: ArkConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([ArkBlock(config, layer_idx) for layer_idx in range(config.num_hidden_layers)])
        self.norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(config.hidden_size, eps=config.norm_eps)

        # Adaptive budget multiplier state. One scalar lambda
        # shared across all layers; updated by dual ascent on the *global*
        # linear-fraction deficit. Persistent so it survives checkpoints.
        self.register_buffer(
            "budget_lambda",
            torch.tensor(float(config.budget_lambda_init), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "budget_deficit_ema",
            torch.zeros((), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "budget_deficit_ema_initialized",
            torch.zeros((), dtype=torch.bool),
            persistent=True,
        )
        # Transient dual-update state. Gradient accumulation can span several
        # forwards, so collect their deficits and let Flame identify the final
        # microbatch. This is intentionally absent from checkpoints, which are
        # written between steps when this state is empty.
        self._budget_deficit_accum_sum: Optional[torch.Tensor] = None
        self._budget_deficit_accum_count = 0

        self.gradient_checkpointing = False

        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self, value):
        self.embeddings = value

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._budget_deficit_accum_sum = None
        self._budget_deficit_accum_count = 0
        return result

    @torch.no_grad()
    def update_budget(
        self,
        linear_frac: torch.Tensor,
        flush_and_update_lambda: bool,
    ) -> None:
        """Accumulate one microbatch and optionally flush one dual update."""
        if not self.training:
            return

        signed_deficit = (
            float(self.config.target_budget) - linear_frac.detach().to(torch.float32)
        )
        deficit_sum = signed_deficit.sum()
        deficit_count = signed_deficit.numel()
        if self._budget_deficit_accum_sum is not None:
            deficit_sum = deficit_sum + self._budget_deficit_accum_sum
            deficit_count += self._budget_deficit_accum_count
        self._budget_deficit_accum_sum = deficit_sum
        self._budget_deficit_accum_count = deficit_count

        if not flush_and_update_lambda:
            return

        # Reduce sums and counts so this remains the true sample mean even if
        # ranks or accumulation microbatches contain different batch sizes.
        if torch.distributed.is_initialized():
            deficit_stats = torch.stack((
                deficit_sum,
                deficit_sum.new_full((), float(deficit_count)),
            ))
            torch.distributed.all_reduce(deficit_stats, op=torch.distributed.ReduceOp.SUM)
            deficit_sum, global_count = deficit_stats.unbind()
            signed_deficit = deficit_sum / global_count.clamp_min(1.0)
        else:
            signed_deficit = deficit_sum / max(deficit_count, 1)

        self._budget_deficit_accum_sum = None
        self._budget_deficit_accum_count = 0

        momentum = float(self.config.budget_deficit_ema_momentum)
        # CUDA graph replay must read the current initialization flag, including
        # after restoring a checkpoint or undoing capture-time warmup.
        new_ema = torch.where(
            self.budget_deficit_ema_initialized,
            momentum * self.budget_deficit_ema + (1.0 - momentum) * signed_deficit,
            signed_deficit,
        )
        self.budget_deficit_ema_initialized.fill_(True)
        self.budget_deficit_ema.copy_(new_ema)

        updated = (
            self.budget_lambda + float(self.config.budget_lambda_lr) * new_ema
        ).clamp(0.0, float(self.config.budget_lambda_max))
        self.budget_lambda.copy_(updated)
        self._last_budget_lambda = self.budget_lambda.detach().clone()
        self._last_budget_deficit_ema = self.budget_deficit_ema.detach().clone()

    def _record_aux_budget(self, linear_frac, budget_term, *, flush_and_update_lambda):
        self._last_global_linear_frac = linear_frac.detach().mean()
        self._last_budget_term = budget_term.detach()
        self._last_budget_lambda = self.budget_lambda.detach().clone()
        self._last_budget_deficit_ema = self.budget_deficit_ema.detach().clone()
        self.update_budget(linear_frac, flush_and_update_lambda)
        self._last_budget_lambda = self.budget_lambda.detach().clone()
        self._last_budget_deficit_ema = self.budget_deficit_ema.detach().clone()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,  # noqa
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[StaticArkCache] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        flush_and_update_lambda: bool = True,
        **kwargs: Unpack[Dict]
    ) -> ArkModelOutput:
        """Return structured decoder outputs; formatting belongs to the LM boundary."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        use_cache = use_cache if use_cache is not None else (self.config.use_cache if not self.training else False)
        if output_attentions and past_key_values is not None:
            raise ValueError(
                "`output_attentions=True` requires the complete sequence and "
                "does not accept `past_key_values`."
            )
        if output_attentions and use_cache:
            logger.warning_once(
                "`output_attentions=True` requires full-sequence materialization. "
                "Setting `use_cache=False`."
            )
            use_cache = False

        # retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        if input_ids is None and inputs_embeds is None:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)
        hidden_states = inputs_embeds
        norm_workspace = None
        if not torch.compiler.is_compiling() and torch.is_inference_mode_enabled():
            norm_workspace = NormalizationWorkspace(
                hidden_states.shape[0] * hidden_states.shape[1] * self.config.num_heads,
                hidden_states.device,
            )
        cache_offset = int(hidden_states.shape[1])

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once("`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`...")
            use_cache = False

        if use_cache and past_key_values is None:
            max_cache_len = kwargs.pop("max_cache_len", None)
            if max_cache_len is None:
                raise ValueError("Pass max_cache_len or a StaticArkCache when use_cache=True.")
            if max_cache_len < cache_offset:
                raise ValueError(
                    f"max_cache_len ({max_cache_len}) must be at least the input sequence length ({cache_offset})."
                )
            past_key_values = StaticArkCache(
                config=self.config,
                batch_size=int(hidden_states.shape[0]),
                max_cache_len=max_cache_len,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )

        assert not use_cache or isinstance(past_key_values, StaticArkCache), (
            "Ark use_cache=True requires a StaticArkCache (or pass `past_key_values=None` "
            "to auto-create one with `max_cache_len`)."
        )
        if use_cache:
            past_key_values.check_capacity(int(hidden_states.shape[1]))

        all_hidden_states = () if output_hidden_states else None
        all_attns = () if output_attentions else None
        aux_loss = AuxLossForward(
            self, hidden_states, attention_mask=attention_mask, use_cache=use_cache,
            output_attentions=output_attentions,
        )
        aux_idx_all = aux_loss.sampled_queries
        aux_layer_kwargs = aux_loss.layer_kwargs

        is_decode = bool(use_cache and past_key_values.has_prefill)
        # Immutable, per-forward offsets: routes and packed indices stay local
        # to each layer. Retain this tensor normally if backward saves it.
        prefill_q_pos_start = None if is_decode else torch.zeros(
            (hidden_states.shape[0],),
            device=hidden_states.device, dtype=torch.int32,
        )
        with enable_eager_cuda_launchers(
            hidden_states,
            self.config,
            training=self.training,
            use_cache=use_cache,
            output_attentions=output_attentions,
            gradient_checkpointing=self.gradient_checkpointing,
        ):
            fuse_projections = (
                not use_cache and not output_attentions and not output_hidden_states
                and not self.gradient_checkpointing and attention_mask is None
                and supports_training_fusion(self, hidden_states)
            )
            for layer in self.layers:
                if fuse_projections:
                    kwargs["fuse_projections"] = True
                    kwargs["defer_residual"] = layer is not self.layers[-1]
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)

                if self.gradient_checkpointing and self.training:
                    # Reentrant checkpoint returns a plain tuple; restore field names.
                    layer_outputs = ArkBlockOutput(*self._gradient_checkpointing_func(
                        layer.__call__,
                        hidden_states,
                        attention_mask,
                        past_key_values,
                        use_cache,
                        output_attentions,
                        aux_idx_all,
                        None,  # Training keeps independently saved norm statistics.
                        prefill_q_pos_start,
                        **kwargs
                    ))
                else:
                    layer_outputs = layer(
                        hidden_states,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        use_cache=use_cache,
                        output_attentions=output_attentions,
                        aux_idx_all=aux_idx_all,
                        norm_workspace=norm_workspace,
                        prefill_q_pos_start=prefill_q_pos_start,
                        **aux_layer_kwargs,
                        **kwargs
                    )
                hidden_states = layer_outputs.hidden_states
                past_key_values = layer_outputs.past_key_values

                aux_loss.record(layer_outputs)
                if output_attentions:
                    all_attns += (layer_outputs.attentions,)

            accumulated_aux_loss = aux_loss.finish(flush_and_update_lambda=flush_and_update_lambda)
            hidden_states = (
                self.norm(hidden_states, workspace=norm_workspace)
                if self.config.fuse_norm else self.norm(hidden_states)
            )

        if use_cache:
            past_key_values.advance(cache_offset)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return ArkModelOutput(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
            attentions=all_attns,
            accumulated_aux_loss=accumulated_aux_loss,
        )


class ArkForCausalLM(ArkPreTrainedModel, GenerationMixin):

    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = ArkModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.cross_entropy = (
            FusedCrossEntropyLoss(inplace_backward=True)
            if config.fuse_cross_entropy else nn.CrossEntropyLoss()
        )
        self.linear_cross_entropy = (
            FusedLinearCrossEntropyLoss(use_l2warp=config.use_l2warp, num_chunks=None)
            if config.fuse_cross_entropy else None
        )

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embeddings

    def set_input_embeddings(self, value):
        self.model.embeddings = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def _prepare_cache_for_generation(
        self,
        generation_config,
        model_kwargs,
        assistant_model,
        batch_size,
        max_cache_length,
        device,
    ):
        """Allocate Ark's fixed cache at GenerationMixin's computed capacity."""
        if (
            generation_config.use_cache is not False
            and int(generation_config.num_beams) > 1
        ):
            raise ValueError(
                "Ark generation does not support beam search because "
                "StaticArkCache cannot reorder beam state; use num_beams=1."
            )

        existing = model_kwargs.get("past_key_values")
        if existing is not None:
            if generation_config.cache_implementation is not None:
                raise ValueError(
                    "Pass either past_key_values or cache_implementation, not both."
                )
            if not isinstance(existing, StaticArkCache):
                raise TypeError(
                    "Ark generation requires past_key_values to be a StaticArkCache."
                )
            return
        if generation_config.use_cache is False:
            return
        if generation_config.cache_implementation is not None:
            raise ValueError(
                "Ark owns its StaticArkCache; cache_implementation is not supported."
            )

        if assistant_model is not None:
            raise ValueError("Ark generation does not support assisted decoding.")

        cache_batch_size = max(
            int(generation_config.num_beams),
            int(generation_config.num_return_sequences),
        ) * int(batch_size)
        model_kwargs["past_key_values"] = StaticArkCache(
            config=self.config,
            batch_size=cache_batch_size,
            max_cache_len=int(max_cache_length),
            device=device,
            dtype=self.dtype,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor = None,
        past_key_values: Optional[StaticArkCache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: bool = True,
        logits_to_keep: Optional[int] = None,
        **kwargs
    ):
        cache_seq_len = int(past_key_values.get_seq_length()) if past_key_values is not None else 0

        if cache_seq_len > 0:
            input_ids = input_ids[:, -1:]

        if inputs_embeds is not None and cache_seq_len == 0:
            model_inputs = {'inputs_embeds': inputs_embeds}
        else:
            model_inputs = {'input_ids': input_ids.contiguous()}

        if logits_to_keep is not None:
            model_inputs['logits_to_keep'] = logits_to_keep

        model_inputs.update({
            'past_key_values': past_key_values,
            'use_cache': use_cache,
            'attention_mask': attention_mask,
        })
        return model_inputs

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        past_key_values: Optional[StaticArkCache] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        logits_to_keep: Optional[int] = 0,
        **kwargs: Unpack[Dict]
    ) -> Union[Tuple, ArkCausalLMOutput]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            **kwargs
        )

        hidden_states = outputs.last_hidden_state
        accumulated_aux_loss = outputs.accumulated_aux_loss

        fuse_linear_and_cross_entropy = self.config.fuse_cross_entropy and self.training and labels is not None

        loss, logits, aux_loss = None, None, None
        if not fuse_linear_and_cross_entropy or labels is None:
            logits = self.lm_head(hidden_states if logits_to_keep is None else hidden_states[:, -logits_to_keep:])
        if labels is not None:
            criterion = (
                self.linear_cross_entropy if fuse_linear_and_cross_entropy
                else self.cross_entropy
            )
            labels = labels.to(hidden_states.device)
            labels = torch.cat((labels[..., 1:], torch.full_like(labels[:, :1], criterion.ignore_index)), 1)
            if fuse_linear_and_cross_entropy:
                loss = criterion(hidden_states, labels, self.lm_head.weight, self.lm_head.bias)
            else:
                # Make the loss precision explicit across eager and compiled AMP.
                scores = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
                loss = criterion(scores.view(labels.numel(), -1), labels.view(-1))
                loss = l2_warp(loss, logits) if self.config.use_l2warp else loss

            # Get aggregated auxiliary loss from the decoder (separate from main loss).
            if accumulated_aux_loss is not None:
                aux_loss = accumulated_aux_loss

        if not return_dict:
            output = (logits,) + tuple(
                value for value in (outputs.past_key_values, outputs.hidden_states, outputs.attentions)
                if value is not None
            )
            if loss is not None:
                return (loss, aux_loss) + output
            return output

        return ArkCausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            aux_loss=aux_loss,
        )
