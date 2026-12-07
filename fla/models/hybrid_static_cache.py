# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from fla.models.utils import Cache


class _StaticHybridLayerState:
    def __init__(self) -> None:
        self.recurrent_state = None
        self.attn_state = None
        self.conv_state = None
        self.ffn_state = None
        self.static_attn_state = None


class StaticHybridLinearAttentionCache(Cache):
    """
    Preallocated K/V buffers for hybrid softmax attention layers combined with
    recurrent linear-attention cache (GatedLinearAttention, GatedDeltaNet, etc.).

    Used for CUDA-graph-friendly decode: no dynamic torch.cat on the attention path.
    """

    is_compileable = True

    def __init__(
        self,
        config,
        batch_size: int,
        max_cache_len: int,
        device: torch.device,
        dtype: torch.dtype,
        seen_tokens: int = 0,
    ) -> None:
        super().__init__(seen_tokens=seen_tokens)
        self.config = config
        self.batch_size = int(batch_size)
        self._max_cache_len = int(max_cache_len)
        self.device = device
        self.dtype = dtype
        self.num_layers = int(config.num_hidden_layers)
        self._states = [_StaticHybridLayerState() for _ in range(self.num_layers)]
        self._seen_tokens = int(seen_tokens)
        self._active_layers = 0

    def __len__(self) -> int:
        return int(self._active_layers)

    def __iter__(self):
        for layer_state in self._states[: self._active_layers]:
            yield {
                "recurrent_state": layer_state.recurrent_state,
                "attn_state": layer_state.attn_state,
                "conv_state": layer_state.conv_state,
                "ffn_state": layer_state.ffn_state,
                "static_attn_state": layer_state.static_attn_state,
            }

    def __getitem__(self, layer_idx: int):
        if layer_idx >= self._active_layers:
            raise KeyError(
                f"Cache only has {self._active_layers} active layers, attempted to access layer {layer_idx}"
            )
        layer_state = self._states[layer_idx]
        return {
            "recurrent_state": layer_state.recurrent_state,
            "attn_state": layer_state.attn_state,
            "conv_state": layer_state.conv_state,
            "ffn_state": layer_state.ffn_state,
            "static_attn_state": layer_state.static_attn_state,
        }

    def get_seq_length(self, layer_idx: Optional[int] = 0, cache_position=None) -> int:
        if layer_idx is not None and int(layer_idx) >= self._active_layers:
            return 0
        return int(self._seen_tokens)

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return int(self._max_cache_len)

    def update(
        self,
        recurrent_state: Optional[torch.Tensor] = None,
        attn_state: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        conv_state: Optional[Any] = None,
        ffn_state: Optional[Any] = None,
        layer_idx: int = 0,
        offset: Optional[int] = 1,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        del cache_kwargs
        layer_state = self._states[layer_idx]
        if layer_idx + 1 > self._active_layers:
            self._active_layers = layer_idx + 1

        if recurrent_state is not None:
            layer_state.recurrent_state = recurrent_state
        if conv_state is not None:
            layer_state.conv_state = conv_state
        if ffn_state is not None:
            layer_state.ffn_state = ffn_state

        if attn_state is not None:
            k_new, v_new = attn_state  # [B, T, kv_dim]
            bsz, t_new, kv_dim = k_new.shape
            if bsz != self.batch_size:
                raise ValueError(
                    f"StaticHybridLinearAttentionCache batch mismatch: got {bsz}, expected {self.batch_size}"
                )

            if layer_state.static_attn_state is None:
                k_buf = torch.zeros(
                    self.batch_size,
                    self._max_cache_len,
                    kv_dim,
                    device=self.device,
                    dtype=self.dtype,
                )
                v_buf = torch.zeros(
                    self.batch_size,
                    self._max_cache_len,
                    kv_dim,
                    device=self.device,
                    dtype=self.dtype,
                )
                pos = torch.zeros((), device=self.device, dtype=torch.int64)
                seq_lens = torch.zeros(self.batch_size, device=self.device, dtype=torch.int32)
                layer_state.static_attn_state = (k_buf, v_buf, pos, seq_lens)
            else:
                k_buf, v_buf, pos, seq_lens = layer_state.static_attn_state

            if t_new == 1:
                safe_pos = torch.clamp(pos, max=self._max_cache_len - 1)
                idx = safe_pos.view(1)
                k_buf.index_copy_(1, idx, k_new)
                v_buf.index_copy_(1, idx, v_new)
                pos.add_(1)
            else:
                if t_new > self._max_cache_len:
                    raise RuntimeError(
                        f"StaticHybridLinearAttentionCache overflow: t_new={t_new} > max_cache_len={self._max_cache_len}"
                    )
                start = pos.to(torch.int64)
                idx = start + torch.arange(t_new, device=pos.device, dtype=torch.int64)
                idx = torch.clamp(idx, max=self._max_cache_len - 1)
                k_buf.index_copy_(1, idx, k_new)
                v_buf.index_copy_(1, idx, v_new)
                pos.add_(t_new)

            seq_len_i32 = torch.clamp(pos, max=self._max_cache_len).to(torch.int32)
            seq_lens.copy_(seq_len_i32.expand_as(seq_lens))
            layer_state.attn_state = (k_buf, v_buf)

        if layer_idx == 0:
            self._seen_tokens += int(offset or 0)

        return {
            "recurrent_state": layer_state.recurrent_state,
            "attn_state": layer_state.attn_state,
            "conv_state": layer_state.conv_state,
            "ffn_state": layer_state.ffn_state,
            "static_attn_state": layer_state.static_attn_state,
        }
