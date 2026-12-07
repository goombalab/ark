# -*- coding: utf-8 -*-

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkForCausalLM, ArkModel

AutoConfig.register(ArkConfig.model_type, ArkConfig, exist_ok=True)
AutoModel.register(ArkConfig, ArkModel, exist_ok=True)
AutoModelForCausalLM.register(ArkConfig, ArkForCausalLM, exist_ok=True)


__all__ = ['ArkConfig', 'ArkForCausalLM', 'ArkModel']
