# -*- coding: utf-8 -*-

from typing import Literal, Optional

from transformers.configuration_utils import PretrainedConfig


class ArkConfig(PretrainedConfig):

    model_type = 'ark'
    keys_to_ignore_at_inference = ['past_key_values']

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        if not isinstance(kwargs.get("packed_projections", config_dict.get("packed_projections", True)), bool):
            raise TypeError("packed_projections must be a bool")
        return super().from_dict(config_dict, **kwargs)

    def __init__(
        self,
        hidden_size: int = 2048,
        hidden_ratio: Optional[int] = 4,
        intermediate_size: Optional[int] = None,
        num_hidden_layers: int = 24,
        num_heads: int = 4,
        num_kv_heads: Optional[int] = None,
        num_state_heads: Optional[int] = None,
        head_qk_dim: Optional[int] = None,
        head_v_dim: Optional[int] = None,
        feature_map: Optional[str] = "exp",
        packed_projections: bool = True,
        lora_rank_q: int = 0,
        lora_rank_k: int = 0,
        router_threshold: float = 0.5,
        router_bias: bool = False,
        use_output_gate: bool = True,
        use_output_norm: bool = True,
        hidden_act: str = "swish",
        norm_eps: float = 1e-6,
        use_cache: bool = True,
        recurrent_state_dtype: Literal["bfloat16", "float32"] = "float32",
        pad_token_id: Optional[int] = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        initializer_range: float = 0.02,
        fuse_swiglu: bool = True,
        fuse_cross_entropy: bool = True,
        fuse_norm: bool = True,
        use_l2warp: bool = False,
        vocab_size: int = 32000,
        alignment_weight: float = 0.1,
        decay_type: str = "default",
        qk_norm: bool = False,
        qk_norm_type: Literal["rmsnorm", "layernorm"] = "rmsnorm",
        gate_logit_normalizer: int = 4,
        target_budget: float = 1.0,
        num_aux_queries: int = 10,
        detach_inputs_for_aux_loss: bool = True,
        use_nope: bool = False,
        budget_lambda_init: float = 0.1,
        budget_lambda_lr: float = 1e-2,
        budget_lambda_max: float = 1e3,
        budget_deficit_ema_momentum: float = 0.9,
        **kwargs
    ):
        if recurrent_state_dtype not in ("bfloat16", "float32"):
            raise ValueError("recurrent_state_dtype must be bfloat16 or float32")
        if not isinstance(packed_projections, bool):
            raise TypeError("packed_projections must be a bool")
        self.packed_projections = packed_projections
        self.recurrent_state_dtype = recurrent_state_dtype
        if feature_map not in ("relu", "1+elu", "exp"):
            raise ValueError(f"unsupported feature_map: {feature_map!r}")
        self.hidden_size = hidden_size
        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_state_heads = num_state_heads
        # Optional explicit per-head dims; when None the layer falls back to
        # head_dim = hidden_size / num_heads (the standard tie).
        self.head_qk_dim = head_qk_dim
        self.head_v_dim = head_v_dim
        self.feature_map = feature_map
        self.lora_rank_q = int(lora_rank_q)
        self.lora_rank_k = int(lora_rank_k)
        self.router_threshold = router_threshold
        self.router_bias = bool(router_bias)
        self.use_output_gate = use_output_gate
        self.use_output_norm = use_output_norm
        self.hidden_act = hidden_act
        self.norm_eps = norm_eps
        self.use_cache = use_cache
        self.initializer_range = initializer_range
        self.gate_logit_normalizer = gate_logit_normalizer

        self.fuse_swiglu = fuse_swiglu
        self.fuse_cross_entropy = fuse_cross_entropy
        self.fuse_norm = fuse_norm
        self.use_l2warp = use_l2warp
        self.vocab_size = vocab_size
        self.alignment_weight = alignment_weight
        self.decay_type = decay_type
        self.qk_norm = qk_norm
        if qk_norm_type not in ("rmsnorm", "layernorm"):
            raise ValueError(f"qk_norm_type must be 'rmsnorm' or 'layernorm', got {qk_norm_type!r}")
        self.qk_norm_type = qk_norm_type
        self.target_budget = target_budget
        self.num_aux_queries = num_aux_queries
        self.detach_inputs_for_aux_loss = bool(detach_inputs_for_aux_loss)
        self.use_nope = use_nope
        self.budget_lambda_init = budget_lambda_init
        self.budget_lambda_lr = budget_lambda_lr
        self.budget_lambda_max = budget_lambda_max
        self.budget_deficit_ema_momentum = budget_deficit_ema_momentum

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
