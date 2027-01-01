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

from .decode_kernels import _grouped_retained_scan, _grouped_recurrent_update_readout
from fla.ops.ark.log_state_recurrence.validation import _validate_decode_inputs, _validate_decode_outputs, decode_validation_enabled
from fla.ops.ark.state import LogArkState
from fla.ops.ark.storage import overlapping_layout, overlapping_pair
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


TMA_MIN_CAPACITY = 2048


def _scan_schedule(
    batch, kv_heads, query_heads, key_dim, value_dim, capacity, *,
    native_kv, contiguous_kv, capability, bfloat16, owned_causal_prefix=False,
    compact_stages=None, sm_count=128,
):
    """Return token tile, stages, warps, split budget/head, and partition cap.

    A compact scan fits all eight splits into a single merge group.
    Capacity thresholds are 1K/4K/16K/32K allocated positions, not retention.
    BF16 probability/value contraction uses the shared tensor-core scan.
    Long histories use the common capacity/parallelism schedule.
    """
    if compact_stages is not None:
        return 128, compact_stages, 4, 8, False
    grid = batch * kv_heads
    # Budget one power-of-two wave of CTAs. Grid thresholds are fractions
    # of that wave so different SM counts use the same occupancy policy.
    wave = 1 << (sm_count.bit_length() - 1)
    default = (32, None, 4, 1 if grid >= 8 * wave and capacity <= 1024 else 4, False)
    if capability != (9, 0) or not native_kv or not contiguous_kv or query_heads // kv_heads > 8:
        return default
    widths = (key_dim, value_dim)
    full_tiles = all(d in (32, 64, 128) for d in widths)
    splits = host_cdiv(wave, grid)
    if owned_causal_prefix and bfloat16:
        if capacity < TMA_MIN_CAPACITY and 64 < value_dim <= 128:
            return 64, 2, 4, 4, False
        if capacity >= TMA_MIN_CAPACITY and full_tiles and (value_dim > 64 or grid > wave // 4):
            return 128, 2, 4, min(16, max(4, splits)), False

    if capacity >= 32768:
        padded = max(host_next_power_of_2(key_dim), min(128, host_next_power_of_2(value_dim)))
        if key_dim > 128 or key_dim % 32 or value_dim % 32 or grid * padded > wave * 32:
            return default
        if widths == (128, 128) and grid <= wave // 16 and bfloat16:
            return 64, 2, 4, max(8, splits), True
        return 128, (2 if key_dim == 128 and bfloat16 else 3), 4, 8, False

    if capacity < 1024:
        return default
    if grid < wave // 16:
        return 32, None, 4, 16, False
    if not full_tiles or min(widths) < 64:
        return default
    long = capacity >= 16384
    if widths == (64, 64) and capacity >= 4096 and wave // 8 < grid <= wave // 2:
        capped = grid <= wave // 4
        return 64, 2, 2, (16 if long else 8) if capped else 4, capped
    if grid > wave // 4:
        return default
    if grid > wave // 8 and widths != (128, 128):
        return (32, 1, 4, 16, True) if long else (32, None, 4, 8, True)
    return (128, 2, 4, 16, True) if key_dim == 128 and bfloat16 else (32, 3, 4, 16, True)


def _supports_tma_layout(k_buf, v_buf):
    """Both buffers must support an aligned 128-token descriptor."""
    for buf in (k_buf, v_buf):
        batch, capacity, heads, width = buf.shape
        batch_stride, token_stride, head_stride, feature_stride = buf.stride()
        if (
            width not in (32, 64, 128)
            or not (0 < batch < 2**31 and TMA_MIN_CAPACITY <= capacity < 2**31 and heads * width < 2**31)
            or feature_stride != 1 or head_stride != width
            or not (heads * width <= token_stride and capacity * token_stride <= batch_stride < 2**39)
            or token_stride % 8 != 0 or batch_stride % token_stride != 0 or buf.data_ptr() % 16 != 0
        ):
            return False
    return True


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
        # Cover the whole feature vector in one pass. Bound the state
        # tile to 2048 elements to keep register pressure in check.
        return key_dim, min(32, 2048 // key_dim), 4
    large_grid = 768 if groups <= 4 else 640
    if tiles < large_grid:
        # Wider query groups spill with a 64-row tile at narrow feature widths.
        bk = 32 if groups > 4 and key_dim <= 64 else min(64, key_dim)
        return bk, 64, 4
    # On H100, wider values amortize coefficient/merge work at large grids.
    # Keep the existing tile below this boundary: the wider tile regresses
    # the intermediate grid even though both use the same grouped kernel.
    if value_dim == 128 and groups > 4 and tiles >= 1024:
        return 16, 128, 2
    return 32, 64, 2


class PreparedLogDecodeState(NamedTuple):
    """Validated state views and the optional pre-update log-mass snapshot."""

    initial: LogArkState
    destination: LogArkState
    log_mass_scratch: torch.Tensor | None


def _check_log_decode_aliases(inputs, mean, log, scratch, mean_out, log_out):
    if scratch is not None:
        pair = overlapping_pair((scratch, mean, log), inputs)
        if pair is None:
            return
        if pair[0] == 0:
            raise ValueError("log_mass_scratch must not overlap decode inputs")
        if pair[1] < 3:
            raise ValueError("in-place mean and log-mass must not overlap")
        raise ValueError("in-place state must not overlap other decode inputs")
    elif mean_out is not None:
        sources = (*inputs, mean, log)
        if any(t.device != mean.device for t in (*sources, mean_out, log_out)):
            raise ValueError("decode inputs and state buffers must share one device")
        if (overlapping_layout(mean_out) or overlapping_layout(log_out)
                or overlapping_pair((mean_out, log_out), sources) is not None):
            raise ValueError("decode output buffers must not overlap each other or decode inputs")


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


class _DecodePlan(NamedTuple):
    BK: int
    BV: int
    recurrent_warps: int
    BLOCK_TK: int
    pipeline_stages: int | None
    scan_warps: int
    per_head_splits: int
    cap_partitions: bool
    scan_width: int
    can_overlap: bool
    causal_prefix: bool
    tuned_tma_scan: bool
    compact: bool
    adaptive: bool


def _decode_plan(q_scan, k_buf, v_buf, H, V, *, owned_cache, single_position,
                 shared_decay, has_decay, fp32_state):
    B, HQ, K = q_scan.shape
    capacity, HK = k_buf.shape[1:3]
    capability = torch.cuda.get_device_capability(q_scan.device)
    BK, BV, recurrent_warps = _recurrent_schedule(B, H, HQ, K, V, capability)
    native_kv = q_scan.dtype == k_buf.dtype == v_buf.dtype and k_buf.element_size() == 2
    contiguous_kv = k_buf.stride(-1) == v_buf.stride(-1) == 1
    owned_causal_prefix = owned_cache and single_position
    hopper_kv = capability == (9, 0) and native_kv and q_scan.dtype == torch.bfloat16
    can_overlap = owned_causal_prefix and hopper_kv
    grid = B * HK
    tma_layout = (can_overlap and is_tma_supported and HQ // HK <= 8
                  and capacity >= TMA_MIN_CAPACITY and _supports_tma_layout(k_buf, v_buf))
    compact = tma_layout and shared_decay and has_decay and (V > 64 or grid > 32)
    # Split wide values only when the head grid underfills the GPU.
    split_values = can_overlap and fp32_state and 64 < V <= 128 and BV <= 64 and grid <= 32
    compact_stages = 2 if split_values and capacity <= 64 * 128 else 1
    schedule = _scan_schedule(
        B, HK, HQ, K, V, capacity, native_kv=native_kv, contiguous_kv=contiguous_kv,
        sm_count=torch.cuda.get_device_properties(q_scan.device).multi_processor_count,
        capability=capability, bfloat16=q_scan.dtype == torch.bfloat16,
        owned_causal_prefix=owned_causal_prefix, compact_stages=compact_stages if compact else None,
    )
    tile, _, _, splits, _ = schedule
    scan_width = 64 if split_values and tile <= capacity <= 64 * tile else 128
    tuned_tma_scan = tma_layout and tile == 128 and capacity >= tile * splits
    k_descriptor = v_descriptor = None
    if tuned_tma_scan:
        k_descriptor = TensorDescriptor.from_tensor(k_buf.flatten(2), [1, tile, K])
        v_descriptor = TensorDescriptor.from_tensor(v_buf.flatten(2), [1, tile, min(scan_width, V)])
    return _DecodePlan(
        BK, BV, recurrent_warps, *schedule, scan_width, can_overlap, owned_causal_prefix,
        tuned_tma_scan, compact, capacity > 512 and not owned_causal_prefix,
    ), k_descriptor, v_descriptor


class _DecodeInputs(NamedTuple):
    """Tensor order at the in-place custom-op boundary."""
    q_feature_log: torch.Tensor
    k_feature_log: torch.Tensor
    v_linear: torch.Tensor
    linear_route: torch.Tensor
    logf_linear: torch.Tensor
    q_attn: torch.Tensor
    k_buf: torch.Tensor
    v_buf: torch.Tensor
    key_idx: torch.Tensor
    q_pos_start: torch.Tensor
    logf_cumsum: torch.Tensor
    logk_buf: torch.Tensor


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
    _snapshot_ready: bool = False,
    _append_released: bool = False,
) -> tuple[torch.Tensor, LogArkState]:
    """Decode, optionally mutating the BF16 or FP32 recurrent state in place.

    In-place failures after launch do not preserve the previous state. Callers
    must discard/reconstruct that cache. A small log-mass snapshot prevents
    cross-value-tile races; means are read and written directly, once per tile.
    """
    if not isinstance(initial_state, LogArkState):
        raise TypeError("log-state decode requires LogArkState initial_state")
    if final_state_buffers is not None and not isinstance(final_state_buffers, LogArkState):
        raise TypeError("log-state decode requires LogArkState final_state_buffers")

    inputs = _DecodeInputs(
        q_feature_log, k_feature_log, v_linear, linear_route, logf_linear,
        q_attn, k_buf, v_buf, key_idx, q_pos_start, logf_cumsum, logk_buf,
    )
    if torch.compiler.is_compiling() and inplace_state:
        if final_state_buffers is not None:
            raise ValueError("in-place decode cannot use output buffers")
        if log_mass_scratch is None:
            log_mass_scratch = torch.empty_like(initial_state.log_mass)
        output = _log_decode_inplace(
            list(inputs),
            initial_state.mean,
            initial_state.log_mass,
            log_mass_scratch,
            n_valid,
            attention_scale,
            linear_scale,
            _retained_cache_is_causal,
            _retained_has_decay,
            _snapshot_ready,
            _append_released,
        )
        return output, initial_state

    tensors = (*inputs, *((n_valid,) if n_valid is not None else ()), *initial_state)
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

    capacity = k_buf.shape[1]
    shared_decay = logf_cumsum.shape[2] == HK
    plan, k_descriptor, v_descriptor = _decode_plan(
        q_scan, k_buf, v_buf, H, V,
        owned_cache=_retained_cache_is_causal and inplace_state and n_valid is not None,
        single_position=q_pos_start.ndim == 1, shared_decay=shared_decay,
        has_decay=_retained_has_decay,
        fp32_state=mean0.dtype == torch.float32,
    )
    value_tiles = host_cdiv(V, plan.BV)
    split_values = plan.scan_width < 128
    splits = plan.per_head_splits * HK
    scratch_splits = splits if plan.adaptive else plan.per_head_splits
    merge_tile = (1 if splits <= 4 else 8) if plan.adaptive else min(8, host_next_power_of_2(plan.per_head_splits))
    split_counts = torch.empty((B, HK), device=q_attn.device, dtype=torch.int32) if plan.adaptive else None
    m_part = torch.empty((scratch_splits, B * HQ, value_tiles), device=q_attn.device, dtype=torch.float32)
    l_part = torch.empty_like(m_part)
    acc_part = torch.empty((scratch_splits, B * HQ, value_tiles, plan.BV), device=q_attn.device, dtype=torch.float32)

    # Dense batches of aligned token rows have aligned pitches at every capacity.
    kv_batch_scale = 16 if all(
        x.stride(1) % 16 == 0 and x.stride(0) == x.shape[1] * x.stride(1)
        for x in (k_buf, v_buf)
    ) else 1
    # PDL only changes the producer/consumer ordering. The retained scan's
    # causal shortcut, tile geometry and TMA eligibility are independent.
    dependent_launch = _snapshot_ready and plan.can_overlap
    release_after_setup = plan.adaptive or plan.tuned_tma_scan
    wait_for_append = _append_released and plan.can_overlap
    index32 = (
        split_values and shared_decay
        and all(tensor.is_contiguous() and tensor.numel() < 2**27 for tensor in (
            q_scan, k_buf, v_buf, key_idx, q_pos_start, logf_cumsum, logk_buf,
            n_valid, m_part, l_part, acc_part,
        ))
    )
    # One grouped scan dataflow, tiled over query groups and value columns.
    _grouped_retained_scan[(host_cdiv(V, plan.scan_width), B * splits, host_cdiv(HQ // HK, 16))](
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
        BV=plan.BV,
        BLOCK_TK=plan.BLOCK_TK,
        BLOCK_D=max(16, host_next_power_of_2(K)),
        SPLITS=splits,
        ADAPTIVE=plan.adaptive,
        T_K=capacity,
        PIPELINE_STAGES=plan.pipeline_stages,
        CAP_PARTITIONS=plan.cap_partitions,
        KV_BATCH_SCALE=kv_batch_scale,
        K_DESC=k_descriptor,
        V_DESC=v_descriptor,
        LOG_STATE=log0,
        LOG_SNAPSHOT=state.log_mass_scratch,
        SNAPSHOT_LOG=inplace_state and not dependent_launch,
        USE_N_VALID=n_valid is not None,
        CAUSAL_PREFIX=plan.causal_prefix,
        INDEX32=index32,
        SCAN_WIDTH=plan.scan_width,
        SHARED_QUERY_DECAY=plan.compact,
        RELEASE_READOUT=dependent_launch, WAIT_FOR_APPEND=wait_for_append,
        RELEASE_AFTER_SETUP=release_after_setup and dependent_launch,
        launch_pdl=dependent_launch or wait_for_append,
        num_warps=plan.scan_warps,
        num_stages=3,
        # Separate FP32 score bias additions to retain the error budget.
        enable_fp_fusion=q_attn.dtype != torch.float32,
    )

    read_log_mass = state.log_mass_scratch if inplace_state else log0
    # Each state tile is updated once and consumed by its full query group.
    _grouped_recurrent_update_readout[(value_tiles, B * H, 1)](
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
        BK=plan.BK,
        BV=plan.BV,
        SPLITS=0 if plan.adaptive else plan.per_head_splits,
        MERGE_TILE=merge_tile,
        INPLACE=inplace_state,
        WAIT_FOR_SCAN=dependent_launch,
        launch_pdl=dependent_launch,
        split_counts=split_counts,
        HK=HK,
        num_warps=plan.recurrent_warps,
        num_stages=1,
        debug=decode_validation_enabled(),
    )
    _validate_decode_outputs(output, mean1, log1)
    return output[:, None], state.destination


_fused_decode_step_logstate = fused_decode_step_logstate
__all__ = ["fused_decode_step_logstate"]


@torch.library.custom_op("ark::log_decode_inplace", mutates_args=("mean", "log_mass", "scratch"))
def _log_decode_inplace(
    inputs: list[torch.Tensor],
    mean: torch.Tensor,
    log_mass: torch.Tensor,
    scratch: torch.Tensor,
    n_valid: Optional[torch.Tensor],
    attention_scale: float,
    linear_scale: float,
    retained_cache_is_causal: bool,
    retained_has_decay: bool,
    snapshot_ready: bool,
    append_released: bool,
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
        _snapshot_ready=snapshot_ready, _append_released=append_released,
    )
    return output


@_log_decode_inplace.register_fake
def _log_decode_inplace_fake(
    inputs, mean, log_mass, scratch, n_valid, attention_scale, linear_scale,
    retained_cache_is_causal, retained_has_decay, snapshot_ready, append_released,
):
    decoded = _DecodeInputs(*inputs)
    q_attn, v = decoded.q_attn, decoded.v_linear
    return q_attn.new_empty((q_attn.shape[0], 1, q_attn.shape[2], v.shape[-1]))
