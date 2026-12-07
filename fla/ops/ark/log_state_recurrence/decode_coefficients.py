"""Exact FP32 recurrent decode coefficients shared by position and value tiles."""
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


class RecurrentDecodeCoefficients(NamedTuple):
    probability: torch.Tensor
    flags: torch.Tensor


@triton.jit
def recurrent_decode_coefficients(old_log_all, key_log_all, gate_value, route, valid_k):
    old_present_all = valid_k & (old_log_all > -float("inf")) & (old_log_all < float("inf")) & (gate_value > -float("inf"))
    key_present_all = valid_k & route & (key_log_all > -float("inf")) & (key_log_all < float("inf"))
    decayed_all = tl.where(old_present_all, old_log_all + gate_value, -float("inf"))
    both_all = old_present_all & key_present_all
    maximum_all = tl.where(both_all, tl.maximum(decayed_all, key_log_all), 0.)
    weight_all = tl.where(both_all, libdevice.exp(tl.minimum(decayed_all, key_log_all) - maximum_all), 0.)
    probability_all = weight_all / (1. + weight_all)
    dominant_all = ~key_present_all | (old_present_all & (decayed_all >= key_log_all))
    updated_log_all = maximum_all + libdevice.log1p(weight_all)
    updated_log_all = tl.where(old_present_all & ~key_present_all, decayed_all, updated_log_all)
    updated_log_all = tl.where(key_present_all & ~old_present_all, key_log_all, updated_log_all)
    updated_log_all = tl.where(old_present_all | key_present_all, updated_log_all, -float("inf"))
    return probability_all, both_all, dominant_all, updated_log_all
