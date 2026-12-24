"""Log-state decode: grouped retained-KV scan and fused recurrent update/readout.

Each recurrent state tile is updated once, stored in the requested state buffer,
and consumed by its query group before moving to the next feature tile.
Both branches compute in FP32 and store mean/log-mass in BF16 or FP32.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Optional

import torch
import triton
from triton.tools.tensor_descriptor import TensorDescriptor

from .decode_coefficients import RecurrentDecodeCoefficients
from .decode_kernels import _grouped_retained_scan, _grouped_recurrent_update_readout
from .retained_bounds import MIN_RETAINED_SCAN_CAPACITY
from fla.ops.ark.log_state_recurrence.validation import _validate_decode_inputs, _validate_decode_outputs, decode_validation_enabled
from fla.ops.ark.state import LogArkState
from fla.utils import host_cdiv, host_next_power_of_2, is_tma_supported


def _normalize_decode_route(
    route: torch.Tensor, expected: tuple[int, int, int],
) -> torch.Tensor:
    if route.shape == (*expected, 1):
        route = route[..., 0]
    if route.shape != expected:
        raise ValueError(
            f"linear_route must have shape {expected} or {(*expected, 1)}, "
            f"got {tuple(route.shape)}"
        )
    if route.dtype != torch.bool:
        if decode_validation_enabled():
            torch._assert_async(((route == 0) | (route == 1)).all(),
                                "linear_route must be binary")
    return route


def _normalize_decode_decay(
    gate: torch.Tensor, batch: int, state_heads: int, query_heads: int,
) -> torch.Tensor:
    """Return one decay per state head, without changing storage precision."""
    if (gate.ndim != 3 or gate.shape[:2] != (batch, 1)
            or gate.shape[2] not in (state_heads, query_heads)):
        raise ValueError("decode decay must have shape [B,1,Hs] or [B,1,Hq]")
    gate = gate[:, 0]
    if gate.shape[1] == query_heads and query_heads != state_heads:
        grouped = gate.reshape(batch, state_heads, query_heads // state_heads)
        if decode_validation_enabled():
            torch._assert_async((grouped == grouped[..., :1]).all(),
                                "one decay is required per state-head group")
        gate = grouped[..., 0]
    return gate


def _validate_decode_counts(
    n_valid: torch.Tensor | None, batch: int, kv_heads: int,
) -> None:
    if n_valid is not None and (
        n_valid.shape != (batch, kv_heads) or n_valid.dtype != torch.int32
    ):
        raise ValueError("n_valid must be int32 [B,Hkv]")


def _validate_decode_attention(
    q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
    key_idx: torch.Tensor, positions: torch.Tensor, log_cum: torch.Tensor,
    packed_log: torch.Tensor, n_valid: torch.Tensor | None,
    batch: int, query_heads: int, key_dim: int, value_dim: int,
) -> int:
    """Validate the packed-attention layout and return its KV head count."""
    if q.shape != (batch, 1, query_heads, key_dim):
        raise ValueError("attention query must have shape [B,1,Hq,K]")
    if keys.ndim != 4 or keys.shape[0] != batch or keys.shape[-1] != key_dim:
        raise ValueError("k_buf must have shape [B,Tk,Hkv,K]")
    kv_heads = keys.shape[2]
    if kv_heads <= 0 or query_heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    if values.shape != (*keys.shape[:3], value_dim):
        raise ValueError("v_buf must have shape [B,Tk,Hkv,V]")
    if key_idx.shape != keys.shape[:3]:
        raise ValueError("key_idx must match the cache's [B,Tk,Hkv] shape")
    if positions.shape not in ((batch,), (batch, 1), (batch, query_heads), (batch, kv_heads)):
        raise ValueError("q_pos_start must have shape [B], [B,Hq] or [B,Hkv]")
    if (log_cum.ndim != 3 or log_cum.shape[0] != batch
            or log_cum.shape[2] not in (kv_heads, query_heads)):
        raise ValueError("logf_cumsum must match the query/decay metadata heads")
    if packed_log.shape != keys.shape[:3] or packed_log.dtype != torch.float32:
        raise ValueError("logk_buf must be FP32 [B,Tk,Hkv]")
    _validate_decode_counts(n_valid, batch, kv_heads)
    return kv_heads


TMA_MIN_CAPACITY = {2: 2048, 4: 2048, 8: 2048, 16: 2048}


def _omit_neutral_compact_partitions(batch, capacity):
    return (
        batch == 8 and 16384 <= capacity <= 16648
        or batch == 16 and 8192 <= capacity <= 8456
    )


def _use_single_merge_group(batch, capacity):
    return (
        batch == 8 and 2048 <= capacity <= 2312
        or batch == 4 and 32768 <= capacity <= 33032
    )


def _short_readout_blend(batch: int, capacity: int) -> tuple[bool, bool]:
    b16_mid = batch == 16 and 4096 <= capacity <= 4360
    b16_short = batch == 16 and (1024 <= capacity <= 1288 or 2048 <= capacity <= 2312)
    return b16_mid, b16_short


def _scan_schedule(
    batch, kv_heads, query_heads, key_dim, value_dim, capacity, *,
    native_kv, contiguous_kv, capability, bfloat16, owned_causal_prefix=False,
):
    """Return token tile, stages, warps, split budget/head, and partition cap.

    One grouped kernel. Parallelism and history capacity select a complete
    schedule once; no subsequent override changes one component in isolation.
    Capacity thresholds are 1K/4K/16K/32K allocated positions, not retention.
    BF16 probability/value contraction uses the shared tensor-core scan.
    Long histories use the common capacity/parallelism schedule.
    """
    grid = batch * kv_heads
    eligible = capability == (9, 0) and native_kv and contiguous_kv and query_heads // kv_heads <= 8
    padded_key = max(16, 1 << (key_dim - 1).bit_length())
    padded_value = min(128, 1 << (max(16, value_dim) - 1).bit_length())
    if (
        owned_causal_prefix and eligible and bfloat16 and batch in (2, 4, 16)
        and capacity >= TMA_MIN_CAPACITY[batch]
        and (query_heads, kv_heads, key_dim, value_dim) == (20, 4, 128, 128)
    ):
        # Small batches need more work per head to fill the GPU.
        return 128, 2, 4, 16 if batch <= 4 else 8, False
    if (
        eligible
        and capacity >= 32768
        and key_dim <= 128
        and key_dim % 32 == value_dim % 32 == 0
        and grid * max(padded_key, padded_value) <= 4096
    ):
        if key_dim == value_dim == 128 and grid <= 8 and bfloat16:
            return 64, 2, 4, max(8, (128 + grid - 1) // grid), True
        return 128, (2 if key_dim == 128 and bfloat16 else 3), 4, 8, False
    if eligible and 1024 <= capacity < 32768 and key_dim in (64, 128) and value_dim in (64, 128):
        if key_dim == value_dim == 64 and capacity >= 4096 and 16 < grid <= 64:
            budget = (16 if capacity >= 16384 else 8) if grid <= 32 else 4
            return 64, 2, 2, budget, grid <= 32
        if 8 <= grid <= 32 and (grid <= 16 or key_dim == value_dim == 128):
            if key_dim == 128 and bfloat16:
                return 128, 2, 4, 16, True
            return 32, 3, 4, 16, True
        if 16 < grid <= 32:
            return (32, 1, 4, 16, True) if capacity >= 16384 else (32, None, 4, 8, True)
    if batch == 1 and kv_heads == 4 and key_dim in (64, 128) and value_dim in (64, 128) and 1024 <= capacity < 32768:
        return 32, None, 4, 16, False
    return 32, None, 4, (1 if grid >= 1024 and capacity <= 1024 else 4), False


def _retained_kv_descriptors(k_buf, v_buf, q_scan, *, tile, capability, scan_width=128):
    # Fold heads into the inner axis. Load a full key and only the
    # value columns owned by this program.
    if (
        not is_tma_supported or capability != (9, 0) or tile != 128 or q_scan.dtype != torch.bfloat16
        or q_scan.shape[1] // k_buf.shape[2] > 8
    ):
        return None, None
    for buf in (k_buf, v_buf):
        batch, capacity, heads, width = buf.shape
        batch_stride, token_stride, head_stride, feature_stride = buf.stride()
        if (
            buf.dtype != q_scan.dtype or width not in (32, 64, 128)
            or not (0 < batch < 2**31 and tile <= capacity < 2**31 and heads * width < 2**31)
            or feature_stride != 1 or head_stride != width
            or not (heads * width <= token_stride and capacity * token_stride <= batch_stride < 2**39)
            or token_stride % 8 != 0 or batch_stride % token_stride != 0 or buf.data_ptr() % 16 != 0
        ):
            return None, None
    return (
        TensorDescriptor.from_tensor(k_buf.flatten(2), [1, tile, k_buf.shape[-1]]),
        TensorDescriptor.from_tensor(v_buf.flatten(2), [1, tile, min(scan_width, v_buf.shape[-1])]),
    )


def _recurrent_schedule(batch, state_heads, query_heads, key_dim, value_dim, capability):
    """Schedule one grouped dataflow; leave untuned/partial widths conservative.

    The Hopper specialization is restricted to supported full-width tiles;
    other architectures, partial widths, and larger groups use the general tile.
    """
    groups = query_heads // state_heads
    if capability != (9, 0) or key_dim not in (32, 64, 128) or value_dim not in (64, 128) or groups > 8:
        return 16, 32, 4
    tiles = batch * state_heads * host_cdiv(value_dim, 64)
    if tiles <= 128:
        return min(64, key_dim), 32, 4
    large_grid = 768 if groups <= 4 else 640
    if tiles < large_grid:
        # Wider query groups spill with a 64-row tile at narrow feature widths.
        bk = 32 if groups > 4 and key_dim <= 64 else min(64, key_dim)
        return bk, 64, 4
    # On H100, wider values amortize coefficient/merge work at large grids.
    # Keep the existing tile below this boundary: the wider tile regresses
    # the intermediate grid even though both use the same grouped kernel.
    if key_dim == value_dim == 128 and groups == 5 and tiles >= 1024:
        return 16, 128, 2
    return 32, 64, 2


class PreparedLogDecodeState(NamedTuple):
    """Validated state views and the optional pre-update log-mass snapshot."""

    initial: LogArkState
    destination: LogArkState
    log_mass_scratch: torch.Tensor | None


def _check_log_decode_aliases(inputs, mean, log, scratch, mean_out, log_out):
    if scratch is not None:
        overlaps = torch._C._overlaps
        if overlaps(mean, log):
            raise ValueError("in-place mean and log-mass must not overlap")
        for tensor in (*inputs, mean, log):
            if overlaps(scratch, tensor):
                raise ValueError("log_mass_scratch must not overlap decode inputs")
        for tensor in inputs:
            if overlaps(mean, tensor) or overlaps(log, tensor):
                raise ValueError("in-place state must not overlap other decode inputs")
    elif mean_out is not None:
        if mean_out.data_ptr() == mean.data_ptr() or log_out.data_ptr() == log.data_ptr():
            raise ValueError("log decode requires distinct input and output state buffers")


@torch.library.custom_op("ark::validate_log_decode_aliases", mutates_args=())
def _validate_log_decode_aliases(
    inputs: list[torch.Tensor],
    mean: torch.Tensor,
    log: torch.Tensor,
    scratch: Optional[torch.Tensor],
    mean_out: Optional[torch.Tensor],
    log_out: Optional[torch.Tensor],
) -> torch.Tensor:
    _check_log_decode_aliases(inputs, mean, log, scratch, mean_out, log_out)
    return torch.ones((), dtype=torch.bool, device="cpu")


@_validate_log_decode_aliases.register_fake
def _validate_log_decode_aliases_fake(inputs, mean, log, scratch, mean_out, log_out):
    return torch.empty((), dtype=torch.bool, device="cpu")


def _require_log_decode_aliases(inputs, mean, log, scratch=None, mean_out=None, log_out=None):
    if torch.compiler.is_compiling():
        torch._assert_async(
            _validate_log_decode_aliases(list(inputs), mean, log, scratch, mean_out, log_out),
            "invalid log decode buffer alias",
        )
    else:
        _check_log_decode_aliases(inputs, mean, log, scratch, mean_out, log_out)


def prepare_log_decode_state(
    initial_state: LogArkState,
    final_state_buffers: LogArkState | None,
    *,
    inplace_state: bool,
    log_mass_scratch: torch.Tensor | None,
    inputs: tuple[torch.Tensor, ...],
    expected_shape: tuple[int, int, int, int],
) -> PreparedLogDecodeState:
    """Prepare state storage without updating it or launching decode kernels.

    ``inputs`` excludes recurrent state; include it here for device and scratch
    alias checks while checking state-to-input overlap separately.
    """
    B, H, K, V = expected_shape
    tensors = (*inputs, initial_state.mean, initial_state.log_mass)
    mean0, log0 = initial_state
    if mean0.shape != (B, H, K, V) or mean0.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("log-state mean must be BF16 or FP32 [B,Hs,K,V]")
    if log0.ndim == 4 and log0.shape[-1] == 1:
        log0 = log0[..., 0]
    if log0.shape != (B, H, K) or log0.dtype != mean0.dtype:
        raise ValueError("log-mass state must match the mean dtype and shape [B,Hs,K]")
    if inplace_state:
        if final_state_buffers is not None:
            raise ValueError("in-place decode cannot use output buffers")
        if any(t.device != mean0.device for t in tensors):
            raise ValueError("in-place decode inputs must share one device")
        if not mean0.is_contiguous() or not log0.is_contiguous():
            raise ValueError("in-place state must be contiguous and non-overlapping")
        # All value CTAs read log mass. Keep their shared input immutable until
        # the launch completes; mean tiles have disjoint owners and need no copy.
        if log_mass_scratch is None:
            log_mass_scratch = torch.empty_like(log0)
        if (
            log_mass_scratch.shape != log0.shape
            or log_mass_scratch.dtype != log0.dtype
            or log_mass_scratch.device != log0.device
            or not log_mass_scratch.is_contiguous()
        ):
            raise ValueError("log_mass_scratch must match the contiguous log-mass state")
        _require_log_decode_aliases(inputs, mean0, log0, scratch=log_mass_scratch)
        mean1, log1 = mean0, log0
    elif final_state_buffers is None:
        mean1 = torch.empty_like(mean0)
        log1 = torch.empty_like(log0)
    else:
        mean1, log1 = final_state_buffers
        if mean1.shape != mean0.shape or mean1.dtype != mean0.dtype:
            raise ValueError("final log-state mean buffer must match the initial mean")
        if log1.ndim == 4 and log1.shape[-1] == 1:
            log1 = log1[..., 0]
        if log1.shape != log0.shape or log1.dtype != log0.dtype:
            raise ValueError("final log-mass buffer must match the initial log-mass")
        _require_log_decode_aliases(inputs, mean0, log0, mean_out=mean1, log_out=log1)

    return PreparedLogDecodeState(
        initial=LogArkState(mean0, log0),
        destination=LogArkState(mean1, log1),
        log_mass_scratch=log_mass_scratch,
    )


def _fused_decode_step_logstate(
    q_feature_log: torch.Tensor,
    k_feature_log: torch.Tensor,
    v_linear: torch.Tensor,
    linear_route: torch.Tensor,
    logf_linear: torch.Tensor,
    q_attn: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    key_idx: torch.Tensor,
    q_pos_start: torch.Tensor,
    logf_cumsum: torch.Tensor,
    logk_buf: torch.Tensor,
    *,
    attention_scale: float,
    linear_scale: float,
    initial_state: LogArkState,
    final_state_buffers: Optional[LogArkState] = None,
    n_valid: Optional[torch.Tensor] = None,
    inplace_state: bool = False,
    log_mass_scratch: Optional[torch.Tensor] = None,
    _retained_cache_is_causal: bool = False,
    _retained_has_decay: bool = False,
    _retained_norm_bound: Optional[torch.Tensor] = None,
    _snapshot_ready: bool = False,
    _append_released: bool = False,
    load_output_weights_early: bool = False,
    _recurrent_coefficients: Optional[RecurrentDecodeCoefficients] = None,
) -> tuple[torch.Tensor, LogArkState]:
    """Decode one token while preserving the log linear-state contract."""

    if not isinstance(initial_state, LogArkState):
        raise TypeError("log-state decode requires LogArkState initial_state")
    if final_state_buffers is not None and not isinstance(final_state_buffers, LogArkState):
        raise TypeError("log-state decode requires LogArkState final_state_buffers")

    tensors = (
        q_feature_log,
        k_feature_log,
        v_linear,
        logf_linear,
        q_attn,
        k_buf,
        v_buf,
        key_idx,
        q_pos_start,
        logf_cumsum,
        logk_buf,
        linear_route,
        *((n_valid,) if n_valid is not None else ()),
        initial_state.mean,
        initial_state.log_mass,
    )
    if not all(tensor.is_cuda for tensor in tensors):
        raise RuntimeError("log-state Ark decode is CUDA-only")
    if q_feature_log.ndim != 4 or q_feature_log.shape[1] != 1:
        raise ValueError("q_feature_log must have shape [B,1,Hq,K]")
    if k_feature_log.ndim != 4 or k_feature_log.shape[1] != 1:
        raise ValueError("k_feature_log must have shape [B,1,Hs,K]")
    if v_linear.ndim != 4 or v_linear.shape[1] != 1:
        raise ValueError("v_linear must have shape [B,1,Hs,V]")
    B, _, HQ, K = q_feature_log.shape
    H = k_feature_log.shape[2]
    V = v_linear.shape[-1]
    HK = _validate_decode_attention(
        q_attn,
        k_buf,
        v_buf,
        key_idx,
        q_pos_start,
        logf_cumsum,
        logk_buf,
        n_valid,
        B,
        HQ,
        K,
        V,
    )
    if HQ % H != 0:
        raise ValueError("query heads must be divisible by state and KV heads")
    if k_feature_log.shape != (B, 1, H, K):
        raise ValueError("q/k log-features must share batch and feature dimensions")
    if v_linear.shape[:3] != (B, 1, H):
        raise ValueError("v_linear must share [B,1,Hs] with k_feature_log")
    if q_pos_start.dtype != torch.int32:
        raise ValueError("q_pos_start must be int32 [B], [B,Hq] or [B,Hkv]")
    if logf_cumsum.dtype != torch.float32:
        raise TypeError("logf_cumsum must be FP32")
    if not math.isfinite(float(attention_scale)) or float(attention_scale) <= 0:
        raise ValueError("attention_scale must be finite and positive")
    if not math.isfinite(float(linear_scale)) or float(linear_scale) <= 0:
        raise ValueError("linear_scale must be finite and positive")

    route = _normalize_decode_route(linear_route, (B, 1, H)).bool().contiguous()[:, 0]
    gate = _normalize_decode_decay(logf_linear.float(), B, H, HQ)
    if logf_linear.shape[2] == HQ and HQ != H:
        gate = gate.contiguous()

    state = prepare_log_decode_state(
        initial_state,
        final_state_buffers,
        inplace_state=inplace_state,
        log_mass_scratch=log_mass_scratch,
        inputs=tensors[:-2],
        expected_shape=(B, H, K, V),
    )
    mean0, log0 = state.initial
    mean1, log1 = state.destination

    # Validation, scan and recurrent kernels all consume explicit strides.
    # Keep packed projection views instead of copying each decode input.
    q_log = q_feature_log[:, 0]
    k_log = k_feature_log[:, 0]
    v_new = v_linear[:, 0]
    q_scan = q_attn[:, 0]
    _validate_decode_inputs(q_log, k_log, gate, mean0, log0)
    output = torch.empty((B, HQ, V), device=q_attn.device, dtype=q_attn.dtype)

    capability = torch.cuda.get_device_capability(q_attn.device)
    BK, BV, recurrent_warps = _recurrent_schedule(B, H, HQ, K, V, capability)
    BLOCK_D = max(16, host_next_power_of_2(K))
    native_kv = q_attn.dtype == k_buf.dtype == v_buf.dtype and k_buf.element_size() == 2
    contiguous_kv = k_buf.stride(-1) == v_buf.stride(-1) == 1
    owned_causal_prefix = _retained_cache_is_causal and inplace_state and n_valid is not None and q_pos_start.ndim == 1
    # With a short owned cache, four equal partitions give each KV head
    # enough parallel work without allocating or computing split counts.
    fixed_short = (
        _retained_cache_is_causal and inplace_state and n_valid is not None
        and capability == (9, 0) and native_kv and contiguous_kv
        and q_attn.dtype == torch.bfloat16 and (HQ, HK, K, V) == (20, 4, 128, 128)
        and B in (2, 8) and 1024 <= k_buf.shape[1] <= 1536
    )
    if fixed_short:
        BLOCK_TK, pipeline_stages, scan_warps, per_head_splits, cap_partitions = 64, 2, 4, 4, False
    else:
        BLOCK_TK, pipeline_stages, scan_warps, per_head_splits, cap_partitions = _scan_schedule(
            B, HK, HQ, K, V, k_buf.shape[1],
            native_kv=native_kv, contiguous_kv=contiguous_kv, capability=capability,
            bfloat16=q_attn.dtype == torch.bfloat16, owned_causal_prefix=owned_causal_prefix,
        )
    k_descriptor, v_descriptor = None, None
    causal_prefix = (
        owned_causal_prefix and capability == (9, 0) and native_kv and q_attn.dtype == torch.bfloat16
        and (HQ, HK, K, V) == (20, 4, 128, 128)
    )
    if causal_prefix and mean0.dtype == torch.float32 and H == 4 and (
        (B in (2, 4) and 1024 <= k_buf.shape[1] <= 1536)
        or (B == 2 and 32768 <= k_buf.shape[1] <= 33032)
    ):
        # Use more independent value tiles when few requests occupy the GPU.
        BV = 16
    NV = host_cdiv(V, BV)
    # Narrower value tiles expose more parallelism for the two BF16 bands.
    capacity = k_buf.shape[1]
    split_values = (
        causal_prefix and mean0.dtype == torch.float32 and H == 4
        and B in (1, 2, 4, 8) and 512 <= capacity <= 8192
    )
    scan_width = 128
    if split_values:
        scan_width = 32 if B >= 2 and capacity >= 4096 else 64
    # The allocated history must fit one complete tile per scheduled split.
    if owned_causal_prefix and k_buf.shape[1] >= BLOCK_TK * per_head_splits:
        k_descriptor, v_descriptor = _retained_kv_descriptors(
            k_buf, v_buf, q_scan, tile=BLOCK_TK, capability=capability, scan_width=scan_width,
        )
    # Keep the existing cutoff, merge, and overlap schedule independent of
    # whether the retained scan can issue descriptor loads.
    tuned_tma_scan = (
        k_descriptor is not None and causal_prefix
        and k_buf.shape[1] >= TMA_MIN_CAPACITY.get(B, math.inf)
        and k_buf.is_contiguous() and v_buf.is_contiguous()
    )
    bounded = (
        _retained_norm_bound is not None and owned_causal_prefix
        and capability == (9, 0) and native_kv and q_attn.dtype == torch.bfloat16
        and logf_cumsum.shape[2] == HK
    )
    # Keep the already tuned compact schedule. On other schedules, including
    # newly eligible TMA layouts, omit only whole existing partitions.
    compact_cutoff = bounded and tuned_tma_scan
    whole_partitions = bounded and not compact_cutoff
    recent_tiles = 0
    elide_neutral_payload = False
    short_compact_scan = (
        tuned_tma_scan and logf_cumsum.shape[2] == HK
        and B in (2, 8) and 2048 <= k_buf.shape[1] <= 2312
    )
    compact_scan = tuned_tma_scan and logf_cumsum.shape[2] == HK and (
        compact_cutoff or short_compact_scan
        or (_retained_has_decay and k_buf.shape[1] < MIN_RETAINED_SCAN_CAPACITY)
    )
    if compact_scan:
        midrange_b8 = B == 8 and 16384 <= k_buf.shape[1] < 65536
        elide_neutral_payload = B == 16 and 16384 <= k_buf.shape[1] < 32768
        recent_tiles = 4 if midrange_b8 or elide_neutral_payload else 8
        per_head_splits = 3 if B == 8 else 4
    shared_query_decay = causal_prefix and recent_tiles > 0
    if shared_query_decay:
        # With smaller value panels, prefetch the next tile while both
        # exponent bands of the current tile are being contracted.
        pipeline_stages = 2 if split_values else 1
    # The tuned long-context windows use fixed per-head splits to avoid
    # rebuilding the same partition metadata for each tile.
    adaptive = k_buf.shape[1] > 512 and not fixed_short and recent_tiles == 0
    splits = per_head_splits * HK
    merge_tile = (1 if splits <= 4 else 8) if adaptive else min(8, host_next_power_of_2(per_head_splits))
    scratch_splits = splits if adaptive else per_head_splits
    split_counts = torch.empty((B, HK), device=q_attn.device, dtype=torch.int32) if adaptive else None
    m_part = torch.empty((scratch_splits, B * HQ, NV), device=q_attn.device, dtype=torch.float32)
    l_part = torch.empty_like(m_part)
    acc_part = torch.empty((scratch_splits, B * HQ, NV, BV), device=q_attn.device, dtype=torch.float32)

    # Dense batches of aligned token rows have aligned pitches at every capacity.
    kv_batch_scale = 16 if all(
        x.stride(1) % 16 == 0 and x.stride(0) == x.shape[1] * x.stride(1)
        for x in (k_buf, v_buf)
    ) else 1
    # PDL only changes the producer/consumer ordering. The retained scan's
    # causal shortcut, tile geometry and TMA eligibility are independent.
    can_overlap = owned_causal_prefix and capability == (9, 0) and native_kv and q_attn.dtype == torch.bfloat16
    dependent_launch = _snapshot_ready and can_overlap
    release_after_setup = adaptive or tuned_tma_scan
    if _recurrent_coefficients is not None and not dependent_launch:
        raise ValueError("prepared recurrent coefficients require an owned in-place log-state decode")
    wait_for_append = _append_released and can_overlap
    # For these dense owned caches, element offsets including padded
    # token/head tails and split scratch fit in signed 32 bits.
    narrow_offsets = tuned_tma_scan and (
        (B in (2, 4) and 32768 <= capacity <= 33032)
        or (B == 4 and 16384 <= capacity <= 16648)
        or (B == 8 and 2048 <= capacity <= 2312)
    )
    index32 = (
        (split_values or narrow_offsets) and logf_cumsum.shape[2] == HK
        and all(tensor.is_contiguous() and tensor.numel() < 2**27 for tensor in (
            q_scan, k_buf, v_buf, key_idx, q_pos_start, logf_cumsum, logk_buf,
            n_valid, m_part, l_part, acc_part,
        ))
    )
    # One grouped scan dataflow, tiled over query groups and value columns.
    _grouped_retained_scan[(host_cdiv(V, scan_width), B * splits, host_cdiv(HQ // HK, 16))](
        q_attn=q_scan,
        k_cache=k_buf,
        v_cache=v_buf,
        key_idx=key_idx,
        q_pos_start=q_pos_start,
        log_cum=logf_cumsum,
        logk_cache=logk_buf,
        split_counts=split_counts,
        n_valid=n_valid,
        m_part=m_part,
        l_part=l_part,
        acc_part=acc_part,
        s_q_attn_b=q_scan.stride(0),
        s_q_attn_h=q_scan.stride(1),
        s_q_attn_d=q_scan.stride(2),
        s_k_cache_b=k_buf.stride(0) // kv_batch_scale,
        s_k_cache_t=k_buf.stride(1),
        s_k_cache_h=k_buf.stride(2),
        s_k_cache_d=k_buf.stride(3),
        s_v_cache_b=v_buf.stride(0) // kv_batch_scale,
        s_v_cache_t=v_buf.stride(1),
        s_v_cache_h=v_buf.stride(2),
        s_v_cache_d=v_buf.stride(3),
        s_key_idx_b=key_idx.stride(0),
        s_key_idx_t=key_idx.stride(1),
        s_key_idx_h=key_idx.stride(2),
        s_q_pos_start_b=q_pos_start.stride(0),
        s_q_pos_start_h=q_pos_start.stride(1) if q_pos_start.ndim == 2 and q_pos_start.shape[1] != 1 else 0,
        s_log_cum_b=logf_cumsum.stride(0),
        s_log_cum_t=logf_cumsum.stride(1),
        s_log_cum_h=logf_cumsum.stride(2),
        s_logk_cache_b=logk_buf.stride(0),
        s_logk_cache_t=logk_buf.stride(1),
        s_logk_cache_h=logk_buf.stride(2),
        s_n_valid_b=0 if n_valid is None else n_valid.stride(0),
        s_n_valid_h=0 if n_valid is None else n_valid.stride(1),
        s_m_part_s=m_part.stride(0),
        s_m_part_bhq=m_part.stride(1),
        s_m_part_nv=m_part.stride(2),
        s_l_part_s=l_part.stride(0),
        s_l_part_bhq=l_part.stride(1),
        s_l_part_nv=l_part.stride(2),
        s_acc_part_s=acc_part.stride(0),
        s_acc_part_bhq=acc_part.stride(1),
        s_acc_part_nv=acc_part.stride(2),
        s_acc_part_v=acc_part.stride(3),
        scale=float(attention_scale),
        B=B,
        T_LOGF=logf_cumsum.shape[1],
        H=H,
        HQ=HQ,
        HK=HK,
        H_META=logf_cumsum.shape[2],
        H_POS=q_pos_start.shape[1] if q_pos_start.ndim == 2 else 1,
        G_KV=HQ // HK,
        K=K,
        V=V,
        BV=BV,
        BLOCK_TK=BLOCK_TK,
        BLOCK_D=BLOCK_D,
        SPLITS=splits,
        ADAPTIVE=adaptive,
        T_K=k_buf.shape[1],
        PIPELINE_STAGES=pipeline_stages,
        CAP_PARTITIONS=cap_partitions,
        KV_BATCH_SCALE=kv_batch_scale,
        K_DESC=k_descriptor,
        V_DESC=v_descriptor,
        # Inductor needs explicit values for unused Triton arguments.
        NORM_BOUND=_retained_norm_bound if bounded else None,
        RECENT_TILES=recent_tiles,
        WHOLE_PARTITIONS=whole_partitions,
        MERGE_TILE=merge_tile,
        LOG_STATE=log0,
        LOG_SNAPSHOT=state.log_mass_scratch,
        SNAPSHOT_LOG=inplace_state and not dependent_launch,
        USE_N_VALID=n_valid is not None,
        CAUSAL_PREFIX=causal_prefix,
        INDEX32=index32,
        SCAN_WIDTH=scan_width,
        SHARED_QUERY_DECAY=shared_query_decay,
        ORDER_DECAY_TERMS=B == 8 and short_compact_scan,
        INITIALIZE_TMA_TAIL=tuned_tma_scan and B == 8 and short_compact_scan,
        TRANSPOSE_PV=causal_prefix and B == 8 and (fixed_short or 4096 <= k_buf.shape[1] <= 4360),
        RELEASE_READOUT=dependent_launch, WAIT_FOR_APPEND=wait_for_append,
        RELEASE_AFTER_SETUP=release_after_setup and dependent_launch,
        launch_pdl=dependent_launch or wait_for_append,
        num_warps=scan_warps,
        num_stages=3,
        # Separate FP32 score bias additions to retain the error budget.
        enable_fp_fusion=q_attn.dtype != torch.float32,
        # The tighter span regresses the four-request compact schedule.
        SCORE_SPAN_FACTOR=4. if B == 4 and recent_tiles else 1.25,
        # A gap of 108 covers FP32 exponential underflow with rounding headroom.
        RECENT_UNDERFLOW_MARGIN=108. if B == 16 and recent_tiles and k_buf.shape[1] < 32768 else 128.,
        OMIT_NEUTRAL_COMPACT_PARTITIONS=(
            compact_cutoff and recent_tiles > 0 and not adaptive
            and per_head_splits <= 8 and _omit_neutral_compact_partitions(B, k_buf.shape[1])
        ),
        ELIDE_NEUTRAL_PAYLOAD=elide_neutral_payload,
        maxnreg=200 if recent_tiles and (
            (B == 4 and 65536 <= k_buf.shape[1] <= 65800)
            or (B == 16 and 16384 <= k_buf.shape[1] < 32768)
        ) else None,
    )

    read_log_mass = state.log_mass_scratch if inplace_state else log0
    early_first_partial, shared_blend = (False, False)
    if causal_prefix and dependent_launch and mean0.dtype == torch.float32:
        early_first_partial, shared_blend = _short_readout_blend(B, k_buf.shape[1])
    shared_readout = split_values or (B == 8 and short_compact_scan)
    # Each state tile is updated once and consumed by its full query group.
    _grouped_recurrent_update_readout[(NV, B * H, 1)](
        q_log,
        k_log,
        v_new,
        route,
        gate,
        mean0,
        read_log_mass,
        m_part,
        l_part,
        acc_part,
        output,
        mean1,
        log1,
        q_log.stride(0),
        q_log.stride(1),
        q_log.stride(2),
        k_log.stride(0),
        k_log.stride(1),
        k_log.stride(2),
        v_new.stride(0),
        v_new.stride(1),
        v_new.stride(2),
        route.stride(0),
        route.stride(1),
        gate.stride(0),
        gate.stride(1),
        *mean0.stride(),
        *read_log_mass.stride(),
        m_part.stride(0),
        m_part.stride(1),
        m_part.stride(2),
        l_part.stride(0),
        l_part.stride(1),
        l_part.stride(2),
        acc_part.stride(0),
        acc_part.stride(1),
        acc_part.stride(2),
        acc_part.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        mean1.stride(0),
        mean1.stride(1),
        mean1.stride(2),
        mean1.stride(3),
        log1.stride(0),
        log1.stride(1),
        log1.stride(2),
        log_linear_scale=math.log(float(linear_scale)),
        H=H,
        HQ=HQ,
        K=K,
        V=V,
        G=HQ // H,
        BK=BK,
        BV=BV,
        SPLITS=0 if adaptive else per_head_splits,
        MERGE_TILE=merge_tile,
        ADAPTIVE=adaptive,
        SINGLE_MERGE_GROUP=(
            not adaptive and 0 < per_head_splits <= merge_tile and (split_values or _use_single_merge_group(B, capacity))
        ),
        INPLACE=inplace_state,
        ELIDE_NEUTRAL_PAYLOAD=elide_neutral_payload,
        INITIALIZE_FROM_FIRST=shared_readout or early_first_partial or elide_neutral_payload,
        SHARE_BLEND_STATISTICS=shared_readout or shared_blend,
        COEFF_PROB=None if _recurrent_coefficients is None else _recurrent_coefficients.probability,
        COEFF_FLAGS=None if _recurrent_coefficients is None else _recurrent_coefficients.flags,
        WAIT_FOR_SCAN=dependent_launch,
        RELEASE_PROJECTION=load_output_weights_early,
        launch_pdl=dependent_launch or load_output_weights_early,
        split_counts=split_counts,
        HK=HK,
        num_warps=recurrent_warps,
        num_stages=1,
        debug=decode_validation_enabled(),
    )
    _validate_decode_outputs(output, mean1, log1)
    return output[:, None], state.destination


__all__ = ["fused_decode_step_logstate"]


@torch.library.custom_op("ark::log_decode_inplace", mutates_args=("mean", "log_mass", "scratch"))
def _log_decode_inplace(
    inputs: list[torch.Tensor],
    mean: torch.Tensor,
    log_mass: torch.Tensor,
    scratch: torch.Tensor,
    n_valid: Optional[torch.Tensor],
    retained_bound: Optional[torch.Tensor],
    attention_scale: float,
    linear_scale: float,
    retained_cache_is_causal: bool,
    retained_has_decay: bool,
    snapshot_ready: bool,
    append_released: bool,
    load_output_weights_early: bool,
) -> torch.Tensor:
    output, _ = _fused_decode_step_logstate(
        *inputs,
        attention_scale=attention_scale,
        linear_scale=linear_scale,
        initial_state=LogArkState(mean, log_mass),
        n_valid=n_valid,
        inplace_state=True,
        log_mass_scratch=scratch,
        _retained_cache_is_causal=retained_cache_is_causal,
        _retained_has_decay=retained_has_decay,
        _retained_norm_bound=retained_bound, _snapshot_ready=snapshot_ready, _append_released=append_released,
        load_output_weights_early=load_output_weights_early,
    )
    return output


@_log_decode_inplace.register_fake
def _log_decode_inplace_fake(
    inputs, mean, log_mass, scratch, n_valid, retained_bound, attention_scale, linear_scale,
    retained_cache_is_causal, retained_has_decay, snapshot_ready, append_released, load_output_weights_early,
):
    q_attn, v = inputs[5], inputs[2]
    return q_attn.new_empty((q_attn.shape[0], 1, q_attn.shape[2], v.shape[-1]))


def fused_decode_step_logstate(
    q_feature_log: torch.Tensor,
    k_feature_log: torch.Tensor,
    v_linear: torch.Tensor,
    linear_route: torch.Tensor,
    logf_linear: torch.Tensor,
    q_attn: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    key_idx: torch.Tensor,
    q_pos_start: torch.Tensor,
    logf_cumsum: torch.Tensor,
    logk_buf: torch.Tensor,
    *,
    attention_scale: float,
    linear_scale: float,
    initial_state: LogArkState,
    final_state_buffers: Optional[LogArkState] = None,
    n_valid: Optional[torch.Tensor] = None,
    inplace_state: bool = False,
    log_mass_scratch: Optional[torch.Tensor] = None,
    _retained_cache_is_causal: bool = False,
    _retained_has_decay: bool = False,
    _retained_norm_bound: Optional[torch.Tensor] = None,
    _snapshot_ready: bool = False,
    _append_released: bool = False,
    load_output_weights_early: bool = False,
    _recurrent_coefficients: Optional[RecurrentDecodeCoefficients] = None,
) -> tuple[torch.Tensor, LogArkState]:
    """Decode, optionally mutating the BF16 or FP32 recurrent state in place.

    In-place failures after launch do not preserve the previous state. Callers
    must discard/reconstruct that cache. A small log-mass snapshot prevents
    cross-value-tile races; means are read and written directly, once per tile.
    """
    if torch.compiler.is_compiling() and inplace_state:
        if _recurrent_coefficients is not None:
            raise ValueError("prepared recurrent coefficients require direct decode graph capture")
        if not isinstance(initial_state, LogArkState):
            raise TypeError("log-state decode requires LogArkState initial_state")
        if final_state_buffers is not None:
            raise ValueError("in-place decode cannot use output buffers")
        if log_mass_scratch is None:
            log_mass_scratch = torch.empty_like(initial_state.log_mass)
        output = _log_decode_inplace(
            [
                q_feature_log,
                k_feature_log,
                v_linear,
                linear_route,
                logf_linear,
                q_attn,
                k_buf,
                v_buf,
                key_idx,
                q_pos_start,
                logf_cumsum,
                logk_buf,
            ],
            initial_state.mean,
            initial_state.log_mass,
            log_mass_scratch,
            n_valid,
            _retained_norm_bound,
            attention_scale,
            linear_scale,
            _retained_cache_is_causal,
            _retained_has_decay,
            _snapshot_ready,
            _append_released,
            load_output_weights_early,
        )
        return output, initial_state
    return _fused_decode_step_logstate(
        q_feature_log=q_feature_log,
        k_feature_log=k_feature_log,
        v_linear=v_linear,
        linear_route=linear_route,
        logf_linear=logf_linear,
        q_attn=q_attn,
        k_buf=k_buf,
        v_buf=v_buf,
        key_idx=key_idx,
        q_pos_start=q_pos_start,
        logf_cumsum=logf_cumsum,
        logk_buf=logk_buf,
        attention_scale=attention_scale,
        linear_scale=linear_scale,
        initial_state=initial_state,
        final_state_buffers=final_state_buffers,
        n_valid=n_valid,
        inplace_state=inplace_state,
        log_mass_scratch=log_mass_scratch,
        _retained_cache_is_causal=_retained_cache_is_causal,
        _retained_has_decay=_retained_has_decay,
        _retained_norm_bound=_retained_norm_bound, _snapshot_ready=_snapshot_ready,
        _append_released=_append_released,
        load_output_weights_early=load_output_weights_early,
        _recurrent_coefficients=_recurrent_coefficients,
    )
