# fla/models/ark/ark_cache.py
from __future__ import annotations
from typing import List, NamedTuple, Optional, Tuple
import inspect

import torch
from transformers.cache_utils import Cache as _HFCacheBase
from fla.ops.ark import cache_update
from fla.ops.ark.cache_update import CacheStepBuffers
from fla.ops.ark.packed_forgetting_attention.pack_kv import compress_kv_into
from fla.ops.ark.packed_forgetting_attention.prefill_metadata import write_prefill_metadata
from fla.ops.ark.state import LogArkState

from fla.debug_utils import debug_enabled as validation_enabled
from fla.utils import is_hopper_device


class _ArkCacheLayer:
    pass


class ArkAttentionState(NamedTuple):
    """Persistent packed-attention buffers owned by one Ark layer.

    ``log_cum`` and ``last_log_cum`` are per KV head. ``q_pos_start`` is
    [B]: all heads of one cached request share the same query position.
    """

    k: torch.Tensor
    v: torch.Tensor
    key_idx: torch.Tensor
    log_cum: torch.Tensor
    logk: torch.Tensor
    n_valid: torch.Tensor
    q_pos_start: torch.Tensor
    last_log_cum: torch.Tensor
    pos: torch.Tensor
    initialized: bool


class ArkPrefillAttentionInputs(NamedTuple):
    """Packed cache inputs consumed by prefill packed attention."""

    k: torch.Tensor
    v: torch.Tensor
    key_idx: torch.Tensor
    log_cum: torch.Tensor
    n_valid: torch.Tensor
    logk: Optional[torch.Tensor] = None


class ArkDecodeAttentionInputs(NamedTuple):
    """Live attention-cache tensors, in the historical unpacking order."""

    k: torch.Tensor
    v: torch.Tensor
    key_idx: torch.Tensor
    log_cum: torch.Tensor
    q_pos_start: torch.Tensor
    n_valid: torch.Tensor
    logk: torch.Tensor


class LogDecodeBuffers(NamedTuple):
    """Mutate canonical state in place using reusable log-mass scratch."""

    state: LogArkState
    log_mass_scratch: torch.Tensor


class _ArkCacheBase(_HFCacheBase):
    is_compileable = True

    def __init__(self, seen_tokens: int = 0) -> None:
        parent_init = super().__init__
        params = list(inspect.signature(parent_init).parameters.keys())

        if "layer_class_to_replicate" in params:
            parent_init(layer_class_to_replicate=_ArkCacheLayer)
        elif "layer_classes" in params:
            parent_init(layer_classes=_ArkCacheLayer)
        else:
            parent_init()

        self.states: List = []
        self._seen_tokens: int = int(seen_tokens)
        self._device_sequence_length = False

    def __len__(self) -> int:
        return len(self.states)

    def __iter__(self):
        yield from self.states

    def get_seq_length(self, cache_position=None) -> int:
        if self._device_sequence_length and self.states:
            # Graph replay advances device positions without executing Python.
            return int(self.states[0]._pos[0].item())
        return self._seen_tokens

    def get_max_cache_shape(self) -> int:
        return -1

    @property
    def has_prefill(self) -> bool:
        return bool(self.states and not self.states[0].is_kv_empty)

    def check_capacity(self, tokens: int) -> None:
        """Check capacity now, or defer one-token replay checks to cache append."""
        capacity = self.get_max_cache_shape()
        positions = self.states[0]._pos
        if torch.compiler.is_compiling() or (positions.is_cuda and torch.cuda.is_current_stream_capturing()):
            if not (self.has_prefill and tokens == 1):
                cache_update.assert_cache_capacity(positions, tokens, capacity)
        else:
            length = self.get_seq_length()
            if length + tokens > capacity:
                raise ValueError(
                    "StaticArkCache overflow: "
                    f"current cache length ({length}) + input sequence length ({tokens}) "
                    f"exceeds max_cache_len ({capacity})."
                )


# ---------------------------------------------------------------------------
# Per-layer state objects
# ---------------------------------------------------------------------------


class StaticArkLayerState:
    """
    Per-layer state for StaticArkCache.
    Persistent buffers are preallocated or injected; decode scratch is fixed.

    Parameters:
        recurrent_state: log-state linear-attention state
        _k, _v: primary static KV storage.
        _key_idx: maps compressed KV slots back to original query/logf positions.
        _n_valid: derivable by scanning _key_idx, but intentionally cached as [B, H_kv] so decode kernels know each head’s valid KV length without reductions.
        _pos: global timeline position, needed for log-cum writes and cache length.
        _q_pos_start: one position per request, available to decode kernels without host reads.
        _log_cum: one cumulative decay per distinct state/KV head; query heads map to their group's value.
        _last_log_cum: derivable from _log_cum[:, _pos - 1], but intentionally cached so decode update can do new_cum = last + f without gather/indexing or host sync.
    """

    def __init__(
        self,
        B: int,
        max_cache_len: int,
        H_kv: int,
        H_q: int,
        D: int,
        Dv: int,
        device: torch.device,
        dtype: torch.dtype,
        recurrent_state_dtype: torch.dtype = torch.float32,
    ) -> None:
        if max_cache_len <= 0:
            raise ValueError("max_cache_len must be positive")
        self._recurrent_state_dtype = recurrent_state_dtype
        self._num_query_heads = H_q
        self._h_mean: Optional[torch.Tensor] = None
        self._h_log_mass: Optional[torch.Tensor] = None
        self._h_log_mass_next: Optional[torch.Tensor] = None
        self._k = torch.zeros(B, max_cache_len, H_kv, D, device=device, dtype=dtype)
        self._v = torch.zeros(B, max_cache_len, H_kv, Dv, device=device, dtype=dtype)
        index_dtype = torch.int32 if max_cache_len <= torch.iinfo(torch.int32).max else torch.int64
        self._key_idx = torch.full((B, max_cache_len, H_kv), -1, device=device, dtype=index_dtype)
        self._n_valid = torch.zeros(B, H_kv, device=device, dtype=torch.int32)
        self._pos = torch.zeros(B, device=device, dtype=torch.int64)  # per-request timeline position
        # Decay is stored once per state/KV head; query heads share that timeline.
        self._q_pos_start = torch.zeros(B, device=device, dtype=torch.int32)
        self._log_cum = torch.zeros(B, max_cache_len, H_kv, device=device, dtype=torch.float32)
        self._logk = torch.zeros(B, max_cache_len, H_kv, device=device, dtype=torch.float32)
        self._last_log_cum = torch.zeros(B, H_kv, device=device, dtype=torch.float32)
        self._initialized = False
        self._allocate_decode_scratch()

    @classmethod
    def _from_owned_attention_state(
        cls, state: ArkAttentionState, *, decode_buffers=None, num_query_heads=None, recurrent_state_dtype=torch.float32
    ) -> StaticArkLayerState:
        """Bind internally constructed buffers whose layout is already known."""
        layer_state = cls.__new__(cls)
        layer_state._recurrent_state_dtype = recurrent_state_dtype
        layer_state._num_query_heads = state.k.shape[2] if num_query_heads is None else num_query_heads
        layer_state._h_mean = None
        layer_state._h_log_mass = None
        layer_state._h_log_mass_next = None
        layer_state._assign_attention_state(state)
        layer_state._allocate_decode_scratch(decode_buffers)
        return layer_state

    @staticmethod
    def _decode_scratch_specifications(state: ArkAttentionState):
        return {
            "_last_log_cum_snapshot": (state.last_log_cum.shape, state.last_log_cum.dtype),
            "_decode_pos_snapshot": (state.pos.shape, state.pos.dtype),
        }

    def _allocate_decode_scratch(self, buffers=None) -> None:
        """Bind scratch for the pre-append position and cumulative decay."""
        if buffers is None:
            buffers = {
                name: torch.empty(shape, device=self._k.device, dtype=dtype)
                for name, (shape, dtype) in self._decode_scratch_specifications(self.export_attention_state()).items()
            }
        for name, value in buffers.items():
            setattr(self, name, value)
        self._retained_decode_bound: Optional[torch.Tensor] = None

    @property
    def is_kv_empty(self) -> bool:
        return not self._initialized

    def reset(self) -> None:
        """Return this layer to its empty prefill state."""

        self._key_idx.fill_(-1)
        self._n_valid.zero_()
        self._pos.zero_()
        self._q_pos_start.zero_()
        self._last_log_cum.zero_()
        self._h_mean = None
        self._h_log_mass = None
        self._h_log_mass_next = None
        self._retained_decode_bound = None
        self._initialized = False

    @property
    def has_recurrent_state(self) -> bool:
        return self._h_mean is not None

    @property
    def recurrent_state(self) -> Optional[LogArkState]:
        if self._h_mean is not None:
            return LogArkState(self._h_mean, self._h_log_mass)
        return None

    def initialize_recurrent_state(self, state: LogArkState, *, take_ownership: bool = False) -> None:
        """Validate and initialize cache-owned recurrent buffers.

        The inference prefill producer may transfer its freshly allocated final
        state buffers to the cache. Those buffers must have no external owner
        that will mutate them. Ordinary callers retain copy semantics; training
        cannot transfer buffers that may be saved for backward.
        """
        if take_ownership:
            if not torch.is_inference_mode_enabled():
                raise RuntimeError("prefill state ownership transfer requires inference mode")
            if not isinstance(state, LogArkState):
                raise TypeError("prefill state ownership transfer requires LogArkState")
        if not isinstance(state, LogArkState):
            raise TypeError("state must be LogArkState")

        mean, log_mass = state
        if mean.ndim != 4:
            raise ValueError("log recurrent mean must have shape [B,H,K,V], " f"got {tuple(mean.shape)}")
        if log_mass.ndim == 4 and log_mass.shape[-1] == 1:
            log_mass = log_mass[..., 0]
        if log_mass.shape != mean.shape[:-1]:
            raise ValueError(
                "log recurrent log_mass must have shape [B,H,K], " f"got {tuple(log_mass.shape)} for mean {tuple(mean.shape)}"
            )
        self._validate_bound_recurrent_shapes(mean, log_mass)
        if validation_enabled() and not cache_update.log_state_is_canonical(mean, log_mass):
            raise ValueError(
                "log recurrent state must encode only canonical "
                "(ell, mu): ell is finite or -inf, mu is finite, and "
                "mu is zero wherever ell is -inf"
            )
        take_ownership = take_ownership and mean.dtype == log_mass.dtype == self._recurrent_state_dtype
        if take_ownership:
            self._validate_bound_recurrent_shapes(mean, log_mass, require_contiguous=True)
            # The recurrent producer already wrote every final-state element.
            # Adopt that storage instead of allocating and copying a second pair.
            self._h_mean = mean.detach()
            self._h_log_mass = log_mass.detach()
            self._h_log_mass_next = torch.empty_like(self._h_log_mass)
        elif self._h_mean is None or self._h_mean.shape != mean.shape or self._h_log_mass.shape != log_mass.shape:
            # Store the configured precision; recurrent arithmetic remains FP32.
            self._h_mean = torch.empty(mean.shape, device=mean.device, dtype=self._recurrent_state_dtype)
            self._h_log_mass = torch.empty(log_mass.shape, device=log_mass.device, dtype=self._recurrent_state_dtype)
            self._h_log_mass_next = torch.empty_like(self._h_log_mass)
        if not take_ownership:
            self._h_mean.copy_(mean.detach())
            self._h_log_mass.copy_(log_mass.detach())

    def _validate_bound_recurrent_shapes(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        *,
        require_contiguous: bool = False,
    ) -> None:
        state_heads = first.shape[1] if first.ndim == 4 else -1
        expected_first = (
            self._k.shape[0],
            state_heads,
            self._k.shape[-1],
            self._v.shape[-1],
        )
        valid_state_heads = (self._k.shape[2], self._num_query_heads)
        if first.ndim != 4 or tuple(first.shape) != expected_first or state_heads not in valid_state_heads:
            raise ValueError(
                f"log recurrent value must have shape [B,H,K,V] with "
                f"B={self._k.shape[0]}, K={self._k.shape[-1]}, "
                f"V={self._v.shape[-1]}, H in {valid_state_heads}; "
                f"got {tuple(first.shape)}"
            )
        if second.shape != first.shape[:-1]:
            raise ValueError(f"log recurrent mass must have shape {tuple(first.shape[:-1])}, " f"got {tuple(second.shape)}")
        if first.dtype not in (torch.bfloat16, torch.float32) or second.dtype != first.dtype:
            raise TypeError("log recurrent tensors must have matching BF16 or FP32 dtype")
        if require_contiguous and first.dtype != self._recurrent_state_dtype:
            raise TypeError(f"log recurrent arena tensors must match configured {self._recurrent_state_dtype}")
        if first.device != self._k.device or second.device != self._k.device:
            raise ValueError(f"log recurrent arena tensors must be on {self._k.device}")
        if require_contiguous and (not first.is_contiguous() or not second.is_contiguous()):
            raise ValueError("log recurrent arena tensors must be contiguous")

    def get_log_decode_state_buffers(self) -> LogDecodeBuffers:
        """Return live state and its small, reusable log-mass snapshot.

        The caller must discard the cache if an in-place decode fails.
        """
        if self._h_mean is None or self._h_log_mass is None or self._h_log_mass_next is None:
            raise RuntimeError("log decode requires initialized recurrent state")
        return LogDecodeBuffers(
            LogArkState(self._h_mean, self._h_log_mass),
            self._h_log_mass_next,
        )


    def _init_cache_inline(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        log_cum: torch.Tensor,
        is_softmax: torch.Tensor,
        *,
        retained_empty: bool = False,
        causal_counts: Optional[torch.Tensor] = None,
    ) -> None:
        if log_cum.shape[-1] != self._log_cum.shape[-1]:
            cache_update.assert_grouped_last_dim(log_cum, self._log_cum.shape[-1], name="prefill log_cum")
            log_cum = log_cum[..., :: log_cum.shape[-1] // self._log_cum.shape[-1]]
        t_dense = k.shape[1]
        t_pre = log_cum.shape[1]
        max_len = self._k.shape[1]
        if t_dense > max_len:
            raise ValueError("Overflow in dense prefill: " f"T_dense={t_dense}, max_cache_len={max_len}")
        if t_pre > max_len:
            raise ValueError("Overflow in dense prefill: " f"T_pre={t_pre}, max_cache_len={max_len}")

        if k.is_cuda:
            from fla.ops.ark.packed_forgetting_attention.cache_packing import pack_prefill_cache

            pack_prefill_cache(
                k,
                v,
                is_softmax,
                log_cum,
                self._k,
                self._v,
                self._key_idx,
                self._n_valid,
                self._log_cum,
                self._last_log_cum,
                self._logk,
                self._q_pos_start,
                self._pos,
                retained_empty=retained_empty,
                causal_counts=causal_counts,
            )
            self._initialized = True
            return

        if causal_counts is not None:
            causal_counts.copy_(is_softmax.to(torch.int32).cumsum(1))
        compress_kv_into(
            K=k,
            V=v,
            isexp=is_softmax,
            Kc=self._k[:, :t_dense],
            Vc=self._v[:, :t_dense],
            key_idx=self._key_idx[:, :t_dense],
            n_valid=self._n_valid,
            retained_empty=retained_empty,
        )  # writes into self._k, self._v, self._key_idx, self._n_valid

        write_prefill_metadata(
            log_cum,
            self._key_idx[:, :t_dense],
            self._log_cum,
            self._last_log_cum,
            self._logk,
            self._q_pos_start,
            self._pos,
            retained_empty=retained_empty,
            packed_indices=True,
        )
        self._initialized = True

    def init_from_prefill(
        self,
        k: torch.Tensor,  # dense: [B, T, H_kv, D]; packed by the cache producer
        v: torch.Tensor,
        log_cum: torch.Tensor,  # [B, T_prefill, H_kv]
        is_softmax: Optional[torch.Tensor],  # dense mask [B, T, H_kv]
        *,
        retained_empty: bool = False,
        causal_counts: Optional[torch.Tensor] = None,
    ) -> None:
        if is_softmax is None or is_softmax.shape != k.shape[:3]:
            actual = None if is_softmax is None else tuple(is_softmax.shape)
            raise ValueError("dense init_from_prefill expected is_softmax shape " f"{tuple(k.shape[:3])}, got {actual}")

        if self.is_kv_empty:
            self._init_cache_inline(k, v, log_cum, is_softmax, retained_empty=retained_empty, causal_counts=causal_counts)
        else:
            raise RuntimeError(
                "StaticArkLayerState.init_from_prefill does not currently support chunked prefill append. "
                "Use a single prefill before decode, or implement a Triton append kernel."
            )

    def step(
        self,
        k: torch.Tensor,  # [B,1,H_kv,D]
        v: torch.Tensor,  # [B,1,H_kv,Dv]
        route: Optional[torch.Tensor] = None,  # completed [B,H_kv] mask
        decay: Optional[torch.Tensor] = None,  # completed [B,1,H_kv] or [B,1,H_q]
        *,
        raw_decay: Optional[torch.Tensor] = None,
        router_logits: Optional[torch.Tensor] = None,
        decay_out: Optional[torch.Tensor] = None,
        softmax_mask_out: Optional[torch.Tensor] = None,
        linear_mask_out: Optional[torch.Tensor] = None,
        normalizer: float = 1.0,
        threshold: float = 0.5,
        copy_log_snapshot: bool = False,
        release_scan: bool = False,
        wait_for_norm: bool = False,
        check_capacity: bool = False,
    ) -> None:
        """Append one token using completed inputs or explicit fused destinations.

        Fused calls omit ``route``/``decay`` and supply raw logits plus all
        three output destinations. ``decay_out`` has shape [B,1,Hkv] and
        ``softmax_mask_out`` [B,Hkv]; neither is read before the kernel writes it.
        """
        fused = raw_decay is not None
        B, _, H_kv, D = k.shape
        Dv = v.shape[-1]
        H_q = self._num_query_heads
        f = decay_out if fused else decay
        if f is not None:
            if f.shape not in ((B, 1, H_kv), (B, 1, H_q)):
                raise ValueError("step decay must have shape [B,1,Hkv] or [B,1,Hq]")
            if fused:
                if f.shape[-1] != H_kv:
                    raise ValueError("fused decode expects one projected decay per KV head")
                decay_out = f[:, 0]
            else:
                cache_update.assert_grouped_last_dim(f[:, 0], H_kv, name="StaticArkLayerState.step(f)")
                decay = f[:, 0, :: f.shape[-1] // H_kv]

        buffers = CacheStepBuffers(
            log_cum=self._log_cum,
            last_log_cum=self._last_log_cum,
            last_log_cum_snapshot=self._last_log_cum_snapshot,
            q_pos_start=self._q_pos_start,
            k_buf=self._k,
            v_buf=self._v,
            key_idx=self._key_idx,
            logk_buf=self._logk,
            n_valid=self._n_valid,
            pos=self._pos,
            pos_snapshot=self._decode_pos_snapshot,
        )
        capacity = self._k.shape[1]
        short = B == 2 and 1024 <= capacity <= 1536
        medium = B == 16 and 16384 <= capacity < 32768
        long = B == 8 and 65536 <= capacity <= 65800
        mean = self._h_mean
        prefetch_mean = mean if (
            (short or medium or long) and fused
            and k.is_cuda and k.dtype == torch.bfloat16
            and (H_q, H_kv, D, Dv) == (20, 4, 128, 128)
            and mean is not None and mean.dtype == torch.float32
            and mean.shape == (B, H_kv, D, Dv) and mean.is_contiguous()
            and is_hopper_device(k.device)
        ) else None
        cache_update.cache_decode_step(
            buffers,
            decay,
            k[:, 0],
            v[:, 0],
            route,
            H_q,
            raw_decay=raw_decay, router_logits=router_logits,
            decay_out=decay_out, softmax_mask_out=softmax_mask_out,
            linear_mask_out=linear_mask_out, normalizer=normalizer, threshold=threshold,
            check_capacity=check_capacity
            and (torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()),
            retained_bound=self._retained_decode_bound,
            snapshot_src=self._h_log_mass if copy_log_snapshot else None,
            snapshot_dst=self._h_log_mass_next if copy_log_snapshot else None,
            release_scan=release_scan, wait_for_norm=wait_for_norm,
            prefetch_mean=prefetch_mean,
        )

    def export_attention_state(self) -> ArkAttentionState:
        """Return references to the persistent packed-attention state."""

        return ArkAttentionState(
            k=self._k,
            v=self._v,
            key_idx=self._key_idx,
            log_cum=self._log_cum,
            logk=self._logk,
            n_valid=self._n_valid,
            q_pos_start=self._q_pos_start,
            last_log_cum=self._last_log_cum,
            pos=self._pos,
            initialized=self._initialized,
        )

    def _assign_attention_state(self, state: ArkAttentionState) -> None:
        for name in ArkAttentionState._fields[:-1]:
            setattr(self, f"_{name}", getattr(state, name))
        self._initialized = state.initialized
        self._retained_decode_bound = None

    def certify_retained_decode_prefix(self) -> None:
        """Initialize the bound from the native packed cache after prefill."""
        from fla.ops.ark.log_state_recurrence.retained_bounds import prefill_retained_bound

        self._retained_decode_bound = prefill_retained_bound(
            self._k, self._v, self._logk, self._n_valid,
        )

    @property
    def retained_decode_bound(self) -> Optional[torch.Tensor]:
        return self._retained_decode_bound if self.retained_decode_prefix_is_causal else None

    def get_prefill_attn_inputs(self) -> ArkPrefillAttentionInputs:
        """Return the packed cache inputs used by prefill packed attention."""

        return ArkPrefillAttentionInputs(
            k=self._k,
            v=self._v,
            key_idx=self._key_idx,
            log_cum=self._log_cum,
            n_valid=self._n_valid,
            logk=self._logk,
        )

    @property
    def retained_decode_prefix_is_causal(self) -> bool:
        """The native packer and append have made every live slot causal."""
        return self._initialized

    def get_attn_inputs(self) -> ArkDecodeAttentionInputs:
        return ArkDecodeAttentionInputs(
            self._k,
            self._v,
            self._key_idx,
            self._log_cum,
            self._q_pos_start,
            self._n_valid,
            self._logk,
        )


# ---------------------------------------------------------------------------
# Top-level cache containers
# ---------------------------------------------------------------------------


class StaticArkCache(_ArkCacheBase):
    """
    Fixed-allocation Ark cache for CUDA graph capture.

    Log-state recurrence updates live state in place. Discard the cache
    if a decode step fails.

    Args:
        config: ArkConfig.
        batch_size: decode batch size.
        max_cache_len: prompt_len + max_gen_len (must not be exceeded).
        device / dtype: for pre-allocated tensors.
    """

    def __init__(self, config, batch_size, max_cache_len, device, dtype):
        super().__init__()
        recurrent_state_dtype = getattr(torch, config.recurrent_state_dtype)
        H_q = config.num_heads
        H_kv = config.num_kv_heads if config.num_kv_heads is not None else H_q
        if H_q % H_kv:
            raise ValueError("query heads must be divisible by KV heads")
        # Per-head dims: honor explicit head_qk_dim/head_v_dim, else the hidden/num_heads tie.
        D = config.head_qk_dim if config.head_qk_dim is not None else config.hidden_size // H_q
        Dv = config.head_v_dim if config.head_v_dim is not None else config.hidden_size // H_q
        # Ordinary tensors may enter autograd later, even if allocated under
        # no_grad. Keep their layer mutation counters independent. Explicit
        # inference tensors already exclude that saved-tensor contract and
        # can share field arenas. Compilation retains the original allocator.
        if torch.compiler.is_compiling() or not torch.is_inference_mode_enabled():
            for _ in range(config.num_hidden_layers):
                self.states.append(
                    StaticArkLayerState(batch_size, max_cache_len, H_kv, H_q, D, Dv, device, dtype, recurrent_state_dtype)
                )
            return
        layers = config.num_hidden_layers
        if layers > 0 and max_cache_len <= 0:
            raise ValueError("max_cache_len must be positive")
        # One arena per field, with disjoint contiguous views for each layer.
        # Different fields retain separate storage (including K and V), so
        # packing's conservative alias checks remain valid. Views keep their
        # field arena alive if a layer is exported independently of the cache.
        specifications = (
            ((batch_size, max_cache_len, H_kv, D), dtype, 0),
            ((batch_size, max_cache_len, H_kv, Dv), dtype, 0),
            (
                (batch_size, max_cache_len, H_kv),
                torch.int32 if max_cache_len <= torch.iinfo(torch.int32).max else torch.int64,
                -1,
            ),
            ((batch_size, max_cache_len, H_kv), torch.float32, 0),
            ((batch_size, max_cache_len, H_kv), torch.float32, 0),
            ((batch_size, H_kv), torch.int32, 0),
            ((batch_size,), torch.int32, 0),
            ((batch_size, H_kv), torch.float32, 0),
            ((batch_size,), torch.int64, 0),
        )
        arenas = (
            [
                torch.full((layers, *shape), fill, device=device, dtype=storage_dtype)
                for shape, storage_dtype, fill in specifications
            ]
            if layers > 0
            else []
        )
        # Keep per-layer slices for the snapshots used by the append kernel.
        snapshot_arenas = {}
        if layers:
            first = ArkAttentionState(*(arena[0] for arena in arenas), False)
            snapshot_arenas = {
                name: torch.empty((layers, *shape), device=device, dtype=storage_dtype)
                for name, (shape, storage_dtype) in StaticArkLayerState._decode_scratch_specifications(first).items()
            }
        for layer in range(layers):
            state = ArkAttentionState(*(arena[layer] for arena in arenas), False)
            self.states.append(
                StaticArkLayerState._from_owned_attention_state(
                    state,
                    num_query_heads=H_q,
                    recurrent_state_dtype=recurrent_state_dtype,
                    decode_buffers={name: arena[layer] for name, arena in snapshot_arenas.items()},
                )
            )

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return self.states[layer_idx]._k.shape[1]

    def advance(self, offset: int) -> None:
        """Advance model-level sequence bookkeeping after every layer succeeds."""

        offset = int(offset)
        if offset < 0:
            raise ValueError("cache offset must be nonnegative")
        if torch.compiler.is_compiling() or (
            self.states and self.states[0]._pos.is_cuda and torch.cuda.is_current_stream_capturing()
        ):
            self._device_sequence_length = True
        elif not self._device_sequence_length:
            self._seen_tokens += offset

    def reset(self) -> None:
        """Return all cache layers to their empty prefill state."""

        for state in self.states:
            state.reset()
        self._seen_tokens = 0
        self._device_sequence_length = False

    def __getitem__(self, layer_idx: int) -> StaticArkLayerState:
        if layer_idx < len(self.states):
            return self.states[layer_idx]
        raise KeyError(f"Cache only has {len(self)} layers, attempted layer {layer_idx}")
