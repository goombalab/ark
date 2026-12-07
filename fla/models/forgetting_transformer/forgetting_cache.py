# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from fla.models.utils import Cache


class _StaticForgettingLayerState:

    def __init__(
        self,
        batch_size: int,
        max_cache_len: int,
        num_kv_heads: int,
        num_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.k = torch.zeros(
            batch_size, max_cache_len, num_kv_heads, head_dim,
            device=device, dtype=dtype
        )
        self.v = torch.zeros(
            batch_size, max_cache_len, num_kv_heads, head_dim,
            device=device, dtype=dtype
        )
        self.g_cumsum = torch.zeros(
            batch_size, max_cache_len, num_heads,
            device=device, dtype=torch.float32
        )
        self.last_g_cum = torch.zeros(
            batch_size, num_heads,
            device=device, dtype=torch.float32
        )
        self.pos = torch.zeros((), device=device, dtype=torch.int64)
        self.seq_lens = torch.zeros(batch_size, device=device, dtype=torch.int32)

    def export_static_attn_state(self):
        return self.k, self.v, self.g_cumsum, self.seq_lens


class StaticForgettingCache(Cache):
    is_compileable = True
    is_static_forgetting_cache = True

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
        self.num_heads = int(config.num_heads)
        self.num_kv_heads = int(config.num_kv_heads) if config.num_kv_heads is not None else self.num_heads
        self.head_dim = int(config.hidden_size // config.num_heads)
        self.window_size = getattr(config, "window_size", None)

        if self.window_size is not None:
            raise NotImplementedError(
                "StaticForgettingCache currently requires window_size=None."
            )

        self._static_states = [
            _StaticForgettingLayerState(
                batch_size=self.batch_size,
                max_cache_len=self._max_cache_len,
                num_kv_heads=self.num_kv_heads,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(self.num_layers)
        ]
        self._seen_tokens = int(seen_tokens)

    def __len__(self) -> int:
        return 0 if self._seen_tokens == 0 else len(self._static_states)

    def __iter__(self):
        for state in self._static_states:
            yield state

    def __getitem__(self, layer_idx: int):
        return self._static_states[layer_idx]

    def get_seq_length(self, layer_idx: Optional[int] = 0, cache_position=None) -> int:
        return int(self._seen_tokens)

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return int(self._max_cache_len)

    def update(
        self,
        recurrent_state: Optional[torch.Tensor] = None,
        attn_state: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        conv_state: Optional[Any] = None,
        ffn_state: Optional[Any] = None,
        layer_idx: int = 0,
        offset: Optional[int] = 1,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        state = self._static_states[layer_idx]

        if cache_kwargs is None:
            cache_kwargs = {}
        attention_mask = cache_kwargs.get("attention_mask", None)

        if attn_state is not None:
            k, v, f = attn_state  # k,v:[B,T,kv_dim], f:[B,T,num_heads]
            bsz, t_new, _ = k.shape

            if bsz != self.batch_size:
                raise ValueError(f"StaticForgettingCache batch mismatch: got {bsz}, expected {self.batch_size}")

            k = k.reshape(bsz, t_new, self.num_kv_heads, self.head_dim)
            v = v.reshape(bsz, t_new, self.num_kv_heads, self.head_dim)
            f = f.reshape(bsz, t_new, self.num_heads).to(torch.float32)

            if t_new == 1:
                # Graph-safe decode update: no .item(), no dynamic allocations.
                safe_pos = torch.clamp(state.pos, max=self._max_cache_len - 1)
                idx = safe_pos.view(1)
                state.k.index_copy_(1, idx, k)
                state.v.index_copy_(1, idx, v)

                cur_g = state.last_g_cum + f[:, 0, :]
                state.g_cumsum.index_copy_(1, idx, cur_g.unsqueeze(1))
                state.last_g_cum.copy_(cur_g)

                state.pos.add_(1)
                if attention_mask is not None and not bool(attention_mask[:, -1].all()):
                    raise NotImplementedError(
                        "StaticForgettingCache decode requires unpadded batches "
                        "(last attention_mask column must be all ones)."
                    )
                state.seq_lens.copy_(torch.clamp(state.seq_lens + 1, max=self._max_cache_len))
            else:
                # Prefill path: graph-safe write without Python scalar cache offsets.
                if t_new > self._max_cache_len:
                    raise RuntimeError(
                        f"StaticForgettingCache overflow: t_new={t_new} > max_cache_len={self._max_cache_len}"
                    )

                start = state.pos.to(torch.int64)
                idx = start + torch.arange(t_new, device=state.pos.device, dtype=torch.int64)
                idx = torch.clamp(idx, max=self._max_cache_len - 1)

                state.k.index_copy_(1, idx, k)
                state.v.index_copy_(1, idx, v)

                g_chunk = torch.cumsum(f, dim=1) + state.last_g_cum.unsqueeze(1)
                state.g_cumsum.index_copy_(1, idx, g_chunk)
                state.last_g_cum.copy_(g_chunk[:, -1, :])

                state.pos.add_(t_new)
                if attention_mask is not None:
                    if attention_mask.ndim != 2 or attention_mask.shape[0] != bsz:
                        raise ValueError("attention_mask must have shape [batch_size, seq_len] when provided.")
                    if attention_mask.shape[1] < t_new:
                        raise ValueError(
                            f"attention_mask is too short: got {attention_mask.shape[1]}, need at least {t_new}."
                        )
                    mask_chunk = attention_mask[:, -t_new:]
                    if not bool(mask_chunk.all()):
                        raise NotImplementedError(
                            "StaticForgettingCache currently requires unpadded batches "
                            "(all-ones attention_mask), because cache writes use a shared time index."
                        )
                seq_len_i32 = torch.clamp(state.pos, max=self._max_cache_len).to(torch.int32)
                state.seq_lens.copy_(seq_len_i32.expand_as(state.seq_lens))

        if layer_idx == 0:
            self._seen_tokens += int(offset or 0)

        return {
            "recurrent_state": recurrent_state,
            "attn_state": attn_state,
            "conv_state": conv_state,
            "ffn_state": ffn_state,
            "static_attn_state": state.export_static_attn_state(),
        }
