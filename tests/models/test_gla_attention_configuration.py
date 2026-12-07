"""Attention configuration must reach the FA layers in hybrid/full-FA models."""
import pytest
import torch

from fla.models.gla.configuration_gla import GLAConfig
from fla.models.gla.modeling_gla import GLABlock


@pytest.mark.parametrize('qk_norm', [None, False, True])
def test_attention_qk_normalization_configuration(qk_norm):
    attention = dict(layers=[0], num_heads=4, num_kv_heads=2, use_rope=False)
    if qk_norm is not None:
        attention['qk_norm'] = qk_norm
    config = GLAConfig(hidden_size=64, num_hidden_layers=1, num_heads=4,
                       attn=attention)
    with torch.device('meta'):
        layer = GLABlock(config, layer_idx=0).attn
    assert layer.qk_norm is (qk_norm is True)
    assert hasattr(layer, 'q_norm') is (qk_norm is True)
    assert hasattr(layer, 'k_norm') is (qk_norm is True)
