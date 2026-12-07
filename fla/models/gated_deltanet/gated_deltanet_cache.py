# -*- coding: utf-8 -*-

from __future__ import annotations

from fla.models.hybrid_static_cache import StaticHybridLinearAttentionCache


class StaticHybridGatedDeltaNetCache(StaticHybridLinearAttentionCache):
    """CUDA-graph-friendly cache for hybrid GatedDeltaNet (softmax + GatedDeltaNet)."""

    is_compileable = True
    is_static_hybrid_gdn_cache = True
