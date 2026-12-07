# -*- coding: utf-8 -*-

from __future__ import annotations

import math
from typing import Optional, Tuple

import fla  # noqa: F401
import torch
from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM

from fla.models.ark.ark_cache import StaticArkCache


def _static_cache_ratio_for_row(cache: StaticArkCache, row: int) -> Optional[float]:
    n_valid = 0
    n_total = 0

    for layer_state in cache.states:
        pos = int(layer_state._pos.reshape(-1)[row].item())  # _pos is per-request [B]
        if pos <= 0:
            continue
        num_heads = layer_state._n_valid.shape[1]
        n_valid += int(layer_state._n_valid[row].sum().item())
        n_total += int(num_heads * pos)

    if n_total == 0:
        return None
    return 1.0 - (n_valid / n_total)


@register_model("fla")
class FlashLinearAttentionLMWrapper(HFLM):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_ark_stats()

    def reset_ark_stats(self) -> None:
        self._ark_finished_ratios = []

    def get_ark_compression_stats(self) -> Tuple[Optional[float], Optional[float]]:
        ratios = self._ark_finished_ratios
        if not ratios:
            return None, None

        mean_ratio = sum(ratios) / len(ratios)
        if len(ratios) <= 1:
            return mean_ratio, 0.0

        variance = sum((r - mean_ratio) ** 2 for r in ratios) / (len(ratios) - 1)
        stderr = math.sqrt(variance / len(ratios))
        return mean_ratio, stderr

    def _record_finished_row(self, cache: StaticArkCache, row: int) -> None:
        ratio = _static_cache_ratio_for_row(cache, row)
        if ratio is not None:
            self._ark_finished_ratios.append(ratio)

    def _model_generate(
        self,
        context,
        max_length: int,
        stop: list[str],
        **generation_kwargs,
    ) -> torch.Tensor:
        generation_kwargs.pop("past_key_values", None)
        generation_kwargs.pop("use_cache", None)

        if getattr(self.model.config, "model_type", None) != "ark":
            return super()._model_generate(
                context,
                max_length,
                stop,
                **generation_kwargs,
            )

        static_cache = StaticArkCache(
            config=self.model.config,
            batch_size=context.shape[0],
            max_cache_len=max_length,
            device=context.device,
            dtype=next(self.model.parameters()).dtype,
        )

        output = super()._model_generate(
            context,
            max_length,
            stop,
            past_key_values=static_cache,
            **generation_kwargs,
        )

        for row in range(context.shape[0]):
            self._record_finished_row(static_cache, row)

        return output
