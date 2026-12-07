# -*- coding: utf-8 -*-

from __future__ import annotations

from fla.models.hybrid_static_cache import StaticHybridLinearAttentionCache


class StaticHybridGLACache(StaticHybridLinearAttentionCache):
    """CUDA-graph-friendly cache for hybrid GLA (softmax + GatedLinearAttention).

    Single-token no-grad decoding updates recurrent state in place. Discard or
    reset this cache after a failed decode step; partial updates are not rolled back.
    """

    is_compileable = True
    is_static_hybrid_gla_cache = True
