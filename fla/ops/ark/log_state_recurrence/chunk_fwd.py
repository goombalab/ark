"""Normalized log-feature prefill with canonical (mean, log_mass) states.

BF16 and FP32 Hopper values share the same matrix forward in training and
inference. Key-weight operands use round-to-nearest TF32 for the score
contractions. Decay prefixes, recurrent states and accumulation use FP32.
Backward reconstructs its own derivative statistics without changing forward.
Unsupported value dtypes and devices are rejected; there is no serial fallback.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
import triton
from triton.tools.tensor_descriptor import TensorDescriptor
import triton.language as tl
from triton.language.extra import libdevice

from fla.ops.ark.state import LogArkState
from fla.utils import host_cdiv
from .prefill_types import PrefillResult, PrefillWorkspaces
from .validation import _validate_log_feature_inputs


@torch.compiler.assume_constant_result
@lru_cache(maxsize=None)
def _readout_sm_budget(device_index: int) -> int:
    """Cache the device metadata used by the measured Hopper tile policy."""
    properties = torch.cuda.get_device_properties(device_index)
    if torch.version.hip is None and (properties.major, properties.minor) == (9, 0):
        return properties.multi_processor_count
    return 0


@triton.jit
def chunk_log_state_decay_tile(raw):
    reset = raw == -float("inf")
    running = tl.cumsum(tl.where(reset, 0., raw), 0)
    epoch = tl.cumsum(reset.to(tl.int64), 0)
    return running, epoch, reset




@triton.jit
def _add_suffix_decay(left, right):
    return left + right


@triton.jit(do_not_specialize=["T", "N"])
def chunk_log_state_fwd_kernel_decay(
    g,
    p,
    e,
    c,
    T,
    H: tl.constexpr,
    N,
    BT: tl.constexpr = 64,
    Suffix=None,
    Route=None,
    Active=None,
    FirstRoute=None,
    BH: tl.constexpr = 1,
):
    # Scan each batch/head independently; widen before forming tensor offsets.
    bh = tl.program_id(1).to(tl.int64)
    groups = tl.cdiv(H, BH)
    b = bh // groups
    h = (bh % groups) * BH + tl.arange(0, BH)
    head_present = h < H
    chunk = tl.program_id(0)
    t = tl.arange(0, BT)
    idx = (b * T + chunk * BT + t[:, None]) * H + h[None, :]
    raw = tl.load(g + idx, head_present[None, :], 0.).to(tl.float32)
    running, epoch, reset = chunk_log_state_decay_tile(raw)
    tl.store(p + idx, running, head_present[None, :])
    tl.store(e + idx, epoch, head_present[None, :])
    if Active is not None:
        routed = tl.load(Route + idx, head_present[None, :], False).to(tl.int1)
        final_epoch = tl.sum(tl.where(t[:, None] == BT - 1, epoch, 0), 0)
        tl.store(Active + idx, routed & (epoch == final_epoch[None, :]), head_present[None, :])
        if FirstRoute is not None:
            first_token = tl.min(tl.where(routed, t[:, None], BT), 0)
            tl.store(FirstRoute + (b * N + chunk) * H + h, first_token, head_present)
    if Suffix is not None:
        next_gate = tl.load(g + idx + H, (t[:, None] + 1 < BT) & head_present[None, :], 0.)
        next_gate = tl.where(next_gate == -float("inf"), 0.0, next_gate)
        suffix = tl.associative_scan(next_gate, 0, _add_suffix_decay, reverse=True)
        tl.store(Suffix + idx, suffix, head_present[None, :])
    end = tl.sum(tl.where(t[:, None] == BT - 1, running, 0.), 0)
    survives = tl.sum(reset.to(tl.int32), 0) == 0
    tl.store(c + (b * N + chunk) * H + h, tl.where(survives, end, -float("inf")), head_present)


def chunk_log_state_fwd_decay(
    g, *, chunk_size=64, suffix=None, route=None, active=None, first_route=None,
):
    """Prepare FP32 chunk-local prefixes and reset epochs in parallel.

    Reset epochs exclude contributions across resets. Prefixes sum finite gates
    within each chunk.
    """
    g = g.contiguous()
    B, T, H = g.shape
    N = T // chunk_size
    p = torch.empty_like(g, dtype=torch.float32)
    e = torch.empty_like(g, dtype=torch.int64)
    c = torch.empty((B, N, H), device=g.device, dtype=torch.float32)
    chunk_log_state_fwd_kernel_decay[
        (N, B * triton.cdiv(H, 4))
    ](
        g,
        p,
        e,
        c,
        T,
        H,
        N,
        BT=chunk_size, BH=4,
        Suffix=suffix, Route=route, Active=active, FirstRoute=first_route,
        num_warps=4,
    )
    return p, e, c


# Public calls establish no-grad; internal calls already have that scope.
_chunk_log_state_fwd_decay = chunk_log_state_fwd_decay
chunk_log_state_fwd_decay = torch.no_grad()(chunk_log_state_fwd_decay)

_CHUNK_SIZE = 64


@triton.jit
def _log1p_from_probability(weight, probability):
    # Approximate log1p(weight) / weight on probability in [0, 0.5].
    # The final multiply preserves representable tiny weights.
    scale = tl.full((), -0.12973418831825256, tl.float32)
    scale = tl.fma(scale, probability, 0.13468308746814728)
    scale = tl.fma(scale, probability, -0.11486829072237015)
    scale = tl.fma(scale, probability, -0.0037265820428729057)
    scale = tl.fma(scale, probability, -0.055457815527915955)
    scale = tl.fma(scale, probability, -0.082780443131923676)
    scale = tl.fma(scale, probability, -0.16669429838657379)
    scale = tl.fma(scale, probability, -0.49999946355819702)
    scale = tl.fma(scale, probability, 1.0)
    return weight * scale


@triton.jit(do_not_specialize=["T"])
def chunk_log_state_fwd_kernel_h(
    local_mean,
    local_log_mass,
    chunk_decay,
    boundary_mean,
    boundary_log_mass,
    final_mean,
    final_log_mass,
    canonical_flag,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    """Compose chunk summaries; final state exports are optional."""

    feature, i_v, i_bh = (
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
    )
    i_b = i_bh // H
    i_h = i_bh % H
    chunks = tl.cdiv(T, BT)
    lane = i_v * BV + tl.arange(0, BV)
    lane_present = lane < V
    scalar_lane = tl.arange(0, 1)

    state_mean = tl.zeros((BV,), dtype=tl.float32)
    state_log = tl.full((1,), -float("inf"), dtype=tl.float32)
    if canonical_flag is not None:
        canonical = tl.full((BV,), True, tl.int1)

    for i_chunk in range(0, chunks):
        state_row = (((i_b * chunks + i_chunk) * H + i_h) * D + feature).to(tl.int64)
        state_offset = state_row * V + lane
        tl.store(
            boundary_mean + state_offset,
            state_mean,
            mask=lane_present,
        )
        if i_v == 0:
            tl.store(
                boundary_log_mass + state_row + scalar_lane,
                state_log,
            )

        local_mean_value = tl.load(
            local_mean + state_offset,
            mask=lane_present,
            other=0.0,
        ).to(tl.float32)
        local_log = tl.load(local_log_mass + state_row + scalar_lane).to(tl.float32)
        if canonical_flag is not None:
            canonical &= (local_log == local_log) & (local_log != float("inf"))
            canonical &= (
                (local_log != -float("inf")) | (local_mean_value == 0.0) | ~lane_present
            )
        local_present = (local_log > -float("inf")) & (local_log < float("inf"))
        decay = tl.load(chunk_decay + (i_b * chunks + i_chunk) * H + i_h).to(tl.float32)
        decay_is_finite = (decay > -float("inf")) & (decay < float("inf"))
        state_present = (state_log > -float("inf")) & (state_log < float("inf"))
        old_present = state_present & decay_is_finite
        old_log = tl.where(old_present, state_log + decay, -float("inf"))

        both = old_present & local_present
        maximum = tl.maximum(old_log, local_log)
        safe_maximum = tl.where(both, maximum, 0.0)
        old_is_maximum = old_log >= local_log
        smaller = tl.minimum(old_log, local_log)
        small_weight = tl.where(
            both,
            libdevice.exp(smaller - safe_maximum),
            0.0,
        )
        denominator = 1.0 + small_weight
        # The denominator and its reciprocal are normal even for empty merges.
        reciprocal = tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;", constraints="=f,f",
            args=[denominator], dtype=tl.float32, is_pure=True, pack=1,
        )
        reciprocal = tl.fma(reciprocal, tl.fma(-denominator, reciprocal, 1.0), reciprocal)
        small_probability = small_weight * reciprocal
        dominant_mean = tl.where(old_is_maximum, state_mean, local_mean_value)
        other_mean = tl.where(old_is_maximum, local_mean_value, state_mean)
        merged_mean = dominant_mean + small_probability * (other_mean - dominant_mean)
        merged_log = safe_maximum + _log1p_from_probability(small_weight, small_probability)

        merged_mean = tl.where(
            old_present & ~local_present,
            state_mean,
            merged_mean,
        )
        merged_mean = tl.where(
            local_present & ~old_present,
            local_mean_value,
            merged_mean,
        )
        present = old_present | local_present
        state_mean = tl.where(present, merged_mean, 0.0)
        merged_log = tl.where(
            old_present & ~local_present,
            old_log,
            merged_log,
        )
        merged_log = tl.where(
            local_present & ~old_present,
            local_log,
            merged_log,
        )
        state_log = tl.where(present, merged_log, -float("inf"))
        if canonical_flag is not None:
            canonical &= (state_log == state_log) & (state_log != float("inf"))
            canonical &= (
                (state_log != -float("inf")) | (state_mean == 0.0) | ~lane_present
            )

    if canonical_flag is not None:
        tl.atomic_min(canonical_flag, 0, mask=(tl.min(canonical.to(tl.int32), 0) == 0))
    if final_mean is not None:
        final_offset = (i_bh * D + feature).to(tl.int64) * V + lane
        tl.store(final_mean + final_offset, state_mean, mask=lane_present)
    if final_log_mass is not None and i_v == 0:
        tl.store(
            final_log_mass + i_bh * D + feature + scalar_lane,
            state_log,
        )



@triton.jit(do_not_specialize=["T"])
def vector_state_scan_kernel(Mean, Log, Decay, Out, OutLog, Final, FinalLog, Canonical,
                             T, H: tl.constexpr, D: tl.constexpr, V: tl.constexpr,
                             BT: tl.constexpr, BD: tl.constexpr, BV: tl.constexpr,
                             STAGES: tl.constexpr):
    df, vf, bh = tl.program_id(0),tl.program_id(1),tl.program_id(2)
    b,h = bh//H,bh%H
    n = tl.cdiv(T,BT)
    d = df * BD + tl.arange(0,BD)
    v = vf * BV + tl.arange(0,BV)
    valid = (d[:,None]<D)&(v[None,:]<V)
    state = tl.full((BD,BV),0.,tl.float32)
    log = tl.full((BD,),-float("inf"),tl.float32)
    canonical = tl.full((BD,BV),True,tl.int1)
    last = n if Final is not None or FinalLog is not None or Canonical is not None else n-1
    for c in tl.range(0,last,num_stages=STAGES):
        idx = (b.to(tl.int64)*n+c)*H+h
        rows = idx*D+d
        offset = rows[:,None]*V+v[None,:]
        new = tl.load(Mean+offset,valid,0.)
        new_log = tl.load(Log+rows,d<D,-float("inf"))
        tl.store(Out+offset,state,valid)
        if vf == 0:
            tl.store(OutLog+rows,log,d<D)
        g = tl.load(Decay+idx)
        np = (new_log > -float("inf")) & (new_log < float("inf"))
        hp = (log > -float("inf")) & (log < float("inf")) & (g > -float("inf")) & (g < float("inf"))
        old = tl.where(hp, log+g, -float("inf"))
        both = hp & np
        hi = tl.maximum(old,new_log)
        lo = tl.minimum(old,new_log)
        top = tl.where(both,hi,0.)
        small_weight = tl.where(both,libdevice.exp(lo-top),0.)
        den = 1.+small_weight
        inv = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;","=f,f",[den],
                                       tl.float32,is_pure=True,pack=1)
        inv = tl.fma(inv,tl.fma(-den,inv,1.),inv)
        prob = small_weight * inv
        old_larger = old >= new_log
        dominate = tl.where(old_larger[:,None],state,new)
        other = tl.where(old_larger[:,None],new,state)
        mix = dominate + prob[:,None]*(other-dominate)
        mix = tl.where((hp&~np)[:,None],state,mix)
        mix = tl.where((np&~hp)[:,None],new,mix)
        state = tl.where((hp|np)[:,None],mix,0.)
        log = tl.where(both,top+_log1p_from_probability(small_weight,prob),hi)
        if Canonical is not None:
            canonical &= ((new_log == new_log) & (new_log != float("inf")))[:,None]
            canonical &= (new_log != -float("inf"))[:,None] | (new == 0.) | ~valid
            canonical &= ((log == log) & (log != float("inf")))[:,None]
            canonical &= (log != -float("inf"))[:,None] | (state == 0.) | ~valid
    if Final is None and FinalLog is None and Canonical is None:
        rows = ((b.to(tl.int64)*n+last)*H+h)*D+d
        tl.store(Out+rows[:,None]*V+v[None,:],state,valid)
        if vf == 0:
            tl.store(OutLog+rows,log,d<D)
    if Final is not None:
        rows = bh.to(tl.int64)*D+d
        tl.store(Final+rows[:,None]*V+v[None,:],state,valid)
    if FinalLog is not None and vf == 0:
        tl.store(FinalLog+bh.to(tl.int64)*D+d,log,d<D)
    if Canonical is not None:
        tl.atomic_min(Canonical,0,mask=tl.min(tl.min(canonical.to(tl.int32),1),0)==0)


def _validate_prefill_support(q_log, k_log, value):
    """Hard public support contract; never select a different algorithm."""
    if value.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("log-state matrix prefill requires BF16 or FP32 values")
    for tensor in (q_log, k_log):
        if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError("log-state matrix prefill requires FP16, BF16 or FP32 log features")
    if value.device.type != "cuda" or torch.version.hip is not None:
        raise RuntimeError("log-state matrix prefill requires an NVIDIA SM90 CUDA device")
    if q_log.device != value.device or k_log.device != value.device:
        raise ValueError("all prefill inputs must use the same CUDA device")
    if _readout_sm_budget(value.device.index) == 0:
        raise RuntimeError("log-state matrix prefill requires an NVIDIA SM90 CUDA device")


def chunk_log_state_gla_fwd(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    *,
    scale: float,
    synchronous_validation: bool = True,
    retain_auxiliaries: bool = True,
    attention_mean: torch.Tensor | None = None,
    attention_log_mass: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.float32,
    linear_output_dtype: torch.dtype = torch.float32,
    return_linear: bool = True,
    return_mean: bool = True,
    output_final_state: bool = True,
    chunk_size: int = _CHUNK_SIZE,
    allow_fused_decay: bool = True,
    blended_out: torch.Tensor | None = None,
) -> PrefillResult:
    """Run max-shifted prefill; optionally produce the normalized branch blend.

    ``return_linear=True`` exports the linear branch's normalized value mean
    and log normalization mass in named result fields. ``linear_output_dtype``
    sets the mean's storage dtype and leaves the state and log mass in FP32.
    ``return_mean=False`` omits the mean export while preserving the log mass
    needed by backward.
    Input support is checked here before log features are promoted to FP32.

    ``return_linear=False`` lets the fused matrix path omit allocations and
    global-memory writes for those two tensors, returning None in their slots.
    Linear attention is still computed: its mean and log mass are needed inside
    the kernel to blend with ``attention_mean`` and ``attention_log_mass``. The blended
    output and final recurrent state are unchanged. Omission requires a blended
    output; debug validation forces the exports on.

    ``output_final_state=False`` omits final-state buffers and stores while
    preserving the recurrence and its debug checks.
    """

    _validate_prefill_support(q_log, k_log, value)
    tensors = (q_log, k_log, value, raw_gate, route)
    if not all(tensor.is_cuda for tensor in tensors):
        raise RuntimeError("log-feature chunk forward is CUDA-only")
    if q_log.ndim != 4 or k_log.ndim != 4 or value.ndim != 4:
        raise ValueError("q_log, k_log, and value must have rank four")
    B, T, HQ, D = q_log.shape
    if k_log.shape[:2] != (B, T) or k_log.shape[-1] != D:
        raise ValueError(
            "q_log and k_log must share batch, time, and feature dimensions"
        )
    HS = k_log.shape[2]
    V = value.shape[-1]
    if value.shape[:3] != (B, T, HS):
        raise ValueError("value must share [B,T,HS] with k_log")
    if raw_gate.shape != (B, T, HS):
        raise ValueError("raw_gate must have shape [B,T,HS]")
    if route.shape == (B, T, HS, 1):
        route = route[..., 0]
    if route.shape != (B, T, HS):
        raise ValueError(
            f"route must have shape [B,T,HS] or [B,T,HS,1], got {tuple(route.shape)}"
        )
    if linear_output_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("linear output storage must be BF16 or FP32")
    if (attention_mean is None) != (attention_log_mass is None):
        raise ValueError("both retained branch tensors are required for fusion")
    if attention_mean is not None:
        if attention_mean.shape != (B, T, HQ, V) or attention_log_mass.shape != (B, T, HQ):
            raise ValueError("retained branch tensors must match output shapes")
        if attention_mean.device != q_log.device or attention_log_mass.device != q_log.device:
            raise ValueError("retained branch tensors must share the input device")
        if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError("blend output storage must be FP16, BF16, or FP32")
        attention_mean = attention_mean.contiguous()
        attention_log_mass = attention_log_mass.contiguous()
    if min(B, T, HQ, HS, D, V) < 1:
        raise ValueError("log-feature prefill dimensions must be positive")
    if HQ % HS:
        raise ValueError("query heads must be divisible by state heads")
    if raw_gate.dtype != torch.float32:
        raise TypeError("raw_gate must remain FP32")
    if T % chunk_size:
        raise ValueError("production log-feature prefill requires padded chunks")
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError("scale must be finite and positive")
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("all inputs must use one CUDA device")
    original_features, original_values = D, V
    padded_features = max(16, 1 << (D - 1).bit_length())
    padded_values = max(16, 1 << (V - 1).bit_length())
    if blended_out is not None and (
        attention_mean is None or padded_values != V or blended_out.shape != (B, T, HQ, V)
        or blended_out.device != q_log.device or blended_out.dtype != output_dtype or not blended_out.is_contiguous()
    ):
        raise ValueError("blend destination must match the contiguous padded output")
    if padded_features != D:
        q_log = torch.nn.functional.pad(q_log, (0, padded_features - D), value=-float("inf"))
        k_log = torch.nn.functional.pad(k_log, (0, padded_features - D), value=-float("inf"))
        D = padded_features
    if padded_values != V:
        value = torch.nn.functional.pad(value, (0, padded_values - V))
        if attention_mean is not None:
            attention_mean = torch.nn.functional.pad(attention_mean, (0, padded_values - V))
        V = padded_values
    q_log = q_log.contiguous()
    k_log = k_log.contiguous()
    value = value.contiguous()
    raw_gate = raw_gate.contiguous()
    route = route.contiguous()
    canonical_flag = _validate_log_feature_inputs(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        synchronous=bool(synchronous_validation),
    )
    route = route.to(torch.bool).contiguous()
    chunks = T // chunk_size
    hopper = _readout_sm_budget(q_log.device.index) > 0
    # The paired short Hopper measurements use the 400M and 2B BF16
    # geometries through batch eight. Share eligibility across both schedules.
    fuse_decay = (
        allow_fused_decay and hopper and D == V and (D, HQ) in ((64, 16), (128, 20)) and HS == 4
        and B <= 8 and T <= 512 and value.dtype == torch.bfloat16
    )
    bf16_logs = q_log.dtype == k_log.dtype == torch.bfloat16
    # Reuse stored weights when multiple query heads amortize their write.
    # Paired H100 benchmarks cover 4–16 batches and 2K–8K tokens.
    store_shared_keys = (
        bf16_logs and value.dtype == torch.bfloat16 and chunk_size == 128
        and (HQ, HS, original_features, original_values) == (20, 4, 128, 128)
        and 4 <= B <= 16 and 2048 <= T <= 8192 and B * T >= 16384
    )
    recompute_keys = bf16_logs and not store_shared_keys
    prepared_suffix = torch.empty_like(raw_gate) if recompute_keys and not fuse_decay else None
    prepared_active = torch.empty_like(route) if prepared_suffix is not None else None
    prepared_first = (
        torch.empty((B, chunks, HS), device=value.device, dtype=torch.int32)
        if prepared_active is not None else None
    )
    if fuse_decay:
        decay_prefix = torch.empty_like(raw_gate, dtype=torch.float32)
        decay_epoch = torch.empty_like(raw_gate, dtype=torch.int64)
        chunk_decay = torch.empty((B, chunks, HS), device=raw_gate.device, dtype=torch.float32)
    elif prepared_suffix is not None:
        decay_prefix, decay_epoch, chunk_decay = _chunk_log_state_fwd_decay(
            raw_gate, chunk_size=chunk_size,
            suffix=prepared_suffix, route=route, active=prepared_active,
            first_route=prepared_first,
        )
    else:
        decay_prefix, decay_epoch, chunk_decay = _chunk_log_state_fwd_decay(raw_gate, chunk_size=chunk_size)
    local_mean = torch.empty(
        (B, chunks, HS, D, V),
        device=q_log.device,
        dtype=torch.float32,
    )
    local_log_mass = torch.empty(
        (B, chunks, HS, D),
        device=q_log.device,
        dtype=torch.float32,
    )
    boundary_mean = torch.empty_like(local_mean)
    boundary_log_mass = torch.empty(
        (B, chunks, HS, D),
        device=q_log.device,
        dtype=torch.float32,
    )
    final_mean_internal = torch.empty(
        (B, HS, D, V), device=q_log.device, dtype=torch.float32
    ) if output_final_state else None
    final_log_mass_internal = torch.empty(
        (B, HS, D), device=q_log.device, dtype=torch.float32
    ) if output_final_state else None

    BD_SUMMARY = 16
    BV_SUMMARY = 32
    summary_warps = 4
    # The FP32 normalization is shared across values. Hopper measurements
    # favor reusing the weights across 64 values once there is enough work.
    # D128 has four times the state work per chunk/head and benefits earlier.
    summary_work = B * HS * chunks
    if hopper and D == V == 64 and summary_work >= 64:
        BV_SUMMARY = 64
        if summary_work >= 128:
            summary_warps = 2
    elif hopper and D == V == 128 and ((B == 1 and HS == 4 and 5 <= chunks <= 8) or summary_work >= 32):
        # Wider value tiles reuse the weights across 128 values. Fused short
        # grids also benefit from doing the decay scan in fewer CTAs.
        if summary_work >= 512 or (fuse_decay and summary_work >= 128):
            # Cover twice as many features while reusing each loaded value panel.
            BD_SUMMARY, BV_SUMMARY = 32, 128
        else:
            BV_SUMMARY, summary_warps = 64, 2
    if chunk_size >= 128:
        BD_SUMMARY, summary_warps = 64, 4
        BV_SUMMARY = 64 if V <= 64 else 128
    from .chunk_summary import chunk_log_state_fwd_kernel_summary

    value_view = TensorDescriptor.from_tensor(value, [1, chunk_size, 1, BV_SUMMARY])
    summary_view = TensorDescriptor.from_tensor(local_mean, [1, 1, 1, BD_SUMMARY, BV_SUMMARY])
    first_route = prepared_first if prepared_first is not None else torch.empty(
        (B, chunks, HS), device=value.device, dtype=torch.int32,
    )
    key_weights = torch.empty(
        (B, chunks, HS, D, chunk_size), device=value.device, dtype=torch.float32,
    )
    key_shift = torch.empty_like(local_log_mass)
    key_tile_valid = torch.empty(
        (B, chunks, HS, host_cdiv(D, BD_SUMMARY)), device=value.device, dtype=torch.bool,
    )
    key_decay = None
    if recompute_keys:
        key_decay = prepared_suffix if prepared_suffix is not None else torch.empty_like(raw_gate)
    weight_view = None if key_decay is not None else TensorDescriptor.from_tensor(
        key_weights, [1, 1, 1, BD_SUMMARY, chunk_size],
    )
    skip_final = not output_final_state and canonical_flag is None
    # Narrow the scale panels for FP32 scores so rounding a long decay sum
    # does not distort relative weights for nearby tokens.
    fp32_scores = torch.float32 in (q_log.dtype, k_log.dtype)
    panel_decay_range = 4.0 if fp32_scores else 32.0
    common_decay_range = 8.0 if fp32_scores else 32.0
    chunk_log_state_fwd_kernel_summary[
        (host_cdiv(D, BD_SUMMARY) * host_cdiv(V, BV_SUMMARY) * B * HS * chunks,)
    ](
        k_log, value, route, decay_epoch, local_mean, local_log_mass, T,
        H=HS, D=D, V=V, BT=chunk_size, BD=BD_SUMMARY, BV=BV_SUMMARY,
        raw_gate=None, decay_prefix=decay_prefix,
        RAW_GATE=raw_gate if fuse_decay else None,
        CHUNK_DECAY=chunk_decay if fuse_decay else None,
        SummaryGate=raw_gate, PreparedSuffix=prepared_suffix,
        PreparedActive=prepared_active,
        ValueView=value_view, SummaryView=summary_view,
        FusedWeight=key_weights, FusedShift=key_shift, FusedValid=key_tile_valid,
        WeightView=weight_view,
        HEADS_CONTIGUOUS=True, RECIP_MODE=2,
        BF16_VALUE_OPERAND=value.dtype == torch.bfloat16,
        DOT_PRECISION="bf16x3" if value.dtype == torch.bfloat16 else "ieee",
        KeyDecay=key_decay,
        READOUT_DECAY_RANGE=common_decay_range, COMPACT_SUMMARY=store_shared_keys,
        FirstRoute=None if prepared_first is not None else first_route, SKIP_FINAL=skip_final,
        num_warps=summary_warps, enable_fp_fusion=False,
    )
    vector_state_scan_kernel[(host_cdiv(D, 4), host_cdiv(V, 64), B * HS)](
        local_mean, local_log_mass, chunk_decay, boundary_mean, boundary_log_mass,
        final_mean_internal, final_log_mass_internal, canonical_flag, T, HS, D, V,
        chunk_size, 4, 64, 1, num_warps=2,
    )

    from .chunk_o import chunk_log_state_fwd_o

    output_mean, output_log_mass, blended = chunk_log_state_fwd_o(
        q_log,
        k_log,
        value,
        route,
        decay_prefix,
        decay_epoch,
        boundary_mean,
        boundary_log_mass,
        scale,
        attention_mean=attention_mean,
        attention_log_mass=attention_log_mass,
        output_dtype=output_dtype,
        linear_output_dtype=linear_output_dtype,
        return_linear=return_linear or canonical_flag is not None,
        return_mean=return_mean or canonical_flag is not None,
        chunk_size=chunk_size,
        gates=raw_gate,
        key_weights=key_weights,
        key_shift=key_shift,
        key_tile_valid=key_tile_valid,
        first_route=first_route,
        readout_decay_range=panel_decay_range, key_decay=key_decay, blended_out=blended_out,
    )
    if canonical_flag is not None:
        torch._assert_async(
            canonical_flag,
            "log-feature GLA violated canonical state",
        )
        torch._assert_async(
            torch.isfinite(output_mean).all(),
            "matrix prefill produced nonfinite output",
        )
    auxiliaries = (
        PrefillWorkspaces(
            boundary_mean,
            boundary_log_mass,
            local_mean,
            local_log_mass,
            decay_prefix,
            decay_epoch,
            chunk_decay,
        )
        if retain_auxiliaries
        else None
    )
    if original_values != V:
        blended = blended[..., :original_values] if blended is not None else None
        output_mean = output_mean[..., :original_values] if output_mean is not None else None
    if output_final_state:
        final_mean_internal = final_mean_internal[..., :original_features, :original_values].contiguous()
        final_log_mass_internal = final_log_mass_internal[..., :original_features].contiguous()
    if auxiliaries is not None and (original_features != D or original_values != V):
        auxiliaries = PrefillWorkspaces(
            boundary_mean[..., :original_features, :original_values].contiguous(),
            boundary_log_mass[..., :original_features].contiguous(),
            local_mean[..., :original_features, :original_values].contiguous(),
            local_log_mass[..., :original_features].contiguous(),
            decay_prefix, decay_epoch, chunk_decay,
        )
    return PrefillResult(
        blended, output_mean, output_log_mass, route,
        LogArkState(final_mean_internal, final_log_mass_internal) if output_final_state else None, auxiliaries,
    )


# Share the exact body with the guarded blend entry, without nesting contexts.
_chunk_log_state_gla_fwd = chunk_log_state_gla_fwd
chunk_log_state_gla_fwd = torch.no_grad()(chunk_log_state_gla_fwd)

__all__ = [
    "chunk_log_state_gla_fwd",
]
