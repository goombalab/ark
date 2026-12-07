"""Untimed storage checks for Ark model benchmarks.

Recurrent storage follows ArkConfig.recurrent_state_dtype; it is independent
of kernel accumulation precision.
"""
import torch


def check_weights(model, *, training):
    expected = torch.float32 if training else torch.bfloat16
    for name, parameter in model.named_parameters():
        if parameter.is_floating_point() and parameter.dtype != expected:
            raise ValueError(f'{name}: expected stored {expected}, got {parameter.dtype}')


def check_inference_storage(model, cache):
    check_weights(model, training=False)
    expected_state_dtype = getattr(torch, model.config.recurrent_state_dtype)
    for index, layer in enumerate(cache.states):
        attention = layer.export_attention_state()
        if attention.k.dtype != torch.bfloat16 or attention.v.dtype != torch.bfloat16:
            raise ValueError(f'layer {index}: expected BF16 stored K/V')
        state = layer.recurrent_state
        if state is None or any(t.dtype != expected_state_dtype for t in state):
            raise ValueError(f'layer {index}: expected initialized {expected_state_dtype} recurrent storage')
