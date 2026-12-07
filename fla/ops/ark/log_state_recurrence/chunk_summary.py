"""Stable chunk summaries for matrix log-state prefill."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

from .chunk_fwd import chunk_log_state_decay_tile


@triton.jit
def _add_decay(a, b):
    return a + b


@triton.jit
def _merge_summary_bounds(hi_a, lo_a, hi_b, lo_b):
    return tl.maximum(hi_a, hi_b), tl.minimum(lo_a, lo_b)


@triton.jit
def _pack_bf16_pair(left, right):
    return tl.inline_asm_elementwise(
        "mov.b32 $0, {$1,$2};", "=r,h,h", [left, right],
        dtype=tl.uint32, is_pure=True, pack=1,
    )


@triton.jit
def _max_bf16_pair(left, right):
    return tl.inline_asm_elementwise(
        "max.bf16x2 $0, $1, $2;", "=r,r,r", [left, right],
        dtype=tl.uint32, is_pure=True, pack=1,
    )


@triton.jit
def _unpack_bf16_pair(bits):
    left, right = tl.inline_asm_elementwise(
        "mov.b32 {$0,$1}, $2;", "=h,=h,r", [bits],
        dtype=(tl.bfloat16, tl.bfloat16), is_pure=True, pack=1,
    )
    return tl.join(left, right)


@triton.jit(do_not_specialize=["T"])
def chunk_log_state_fwd_kernel_summary(
    k_log,
    value,
    route,
    decay_epoch,
    local_mean,
    local_log_mass,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    raw_gate=None,
    decay_prefix=None,
    RAW_GATE=None,
    CHUNK_DECAY=None,
    SummaryGate=None,
    PreparedSuffix=None,
    PreparedActive=None,
    ValueView=None,
    SummaryView=None,
    DOT_PRECISION: tl.constexpr = "bf16x3",
    FusedWeight=None,
    FusedShift=None,
    FusedValid=None,
    WeightView=None,
    HEADS_CONTIGUOUS: tl.constexpr = False,
    FirstRoute=None,
    SKIP_FINAL: tl.constexpr = False,
    RECIP_MODE: tl.constexpr = 0,
    BF16_VALUE_OPERAND: tl.constexpr = False,
    READOUT_DECAY_RANGE: tl.constexpr = 32.0,
    KeyDecay=None,
    COMPACT_SUMMARY: tl.constexpr = False,
):
    """Build one max-shifted key/value barycenter per chunk and feature."""

    linear = tl.program_id(0)
    feature_tiles = tl.cdiv(D, BD)
    value_tiles = tl.cdiv(V, BV)
    i_d = linear % feature_tiles
    i_v = (linear // feature_tiles) % value_tiles
    i_chunk_bh = linear // (feature_tiles * value_tiles)
    chunks = tl.cdiv(T, BT)
    if HEADS_CONTIGUOUS:
        i_b = i_chunk_bh // (H * chunks)
        i_chunk = (i_chunk_bh // H) % chunks
        i_h = i_chunk_bh % H
    else:
        i_bh = i_chunk_bh // chunks
        i_chunk = i_chunk_bh % chunks
        i_b = i_bh // H
        i_h = i_bh % H

    # Keep wide arithmetic in the scalar base address. Tile-local offsets
    # need wide integers only when that tile itself spans the int32 range.
    base_row = (i_b.to(tl.int64) * T + i_chunk * BT) * H + i_h
    k_log += base_row * D
    value += base_row * V
    route += base_row
    if decay_prefix is not None:
        decay_prefix += base_row
    decay_epoch += base_row
    offset_dtype: tl.constexpr = (
        tl.int64 if BT * H * max(D, V) > 2147483647 else tl.int32
    )
    local_token = tl.arange(0, BT).to(offset_dtype)
    feature = i_d * BD + tl.arange(0, BD)
    feature_present = feature < D
    token = i_chunk * BT + tl.arange(0, BT)
    token_present = token < T
    lane = i_v * BV + tl.arange(0, BV)
    lane_present = lane < V

    key_offset = local_token[None, :] * H * D + feature[:, None]
    key_log = tl.load(
        k_log + key_offset,
        mask=feature_present[:, None] & token_present[None, :],
        other=-float("inf"),
    ).to(tl.float32)
    if PreparedActive is not None:
        routed = tl.load(PreparedActive + base_row + local_token * H, token_present, 0).to(tl.int1)
    else:
        routed = tl.load(route + local_token * H, mask=token_present, other=0).to(tl.int1)
    if FirstRoute is not None and i_d == 0 and i_v == 0:
        first_routed = tl.load(route + local_token * H, mask=token_present, other=0).to(tl.int1) if PreparedActive is not None else routed
        first_route = tl.min(tl.where(first_routed,local_token,BT),0).to(tl.int32)
        tl.store(FirstRoute + (i_b.to(tl.int64)*chunks+i_chunk)*H+i_h,first_route)
    last_token = (tl.minimum(BT, T - i_chunk * BT) - 1).to(offset_dtype)
    if decay_prefix is None:
        raw = tl.load(raw_gate + base_row + local_token * H, token_present, 0).to(tl.float32)
        prefix, _, _ = chunk_log_state_decay_tile(raw)
        end_prefix = tl.sum(tl.where(local_token == last_token, prefix, 0.), 0)
        epoch = tl.load(decay_epoch + local_token * H, token_present, -1).to(tl.int64)
        end_epoch = tl.load(decay_epoch + last_token * H).to(tl.int64)
    elif RAW_GATE is not None:
        raw = tl.load(RAW_GATE + base_row + local_token * H, token_present, 0).to(tl.float32)
        token_raw, epoch, _ = chunk_log_state_decay_tile(raw)
        end_raw = tl.sum(tl.where(local_token == last_token, token_raw, 0.), 0)
        end_epoch = tl.sum(tl.where(local_token == last_token, epoch, 0), 0)
        prefix, end_prefix = token_raw.to(tl.float32), end_raw.to(tl.float32)
        if (i_d == 0) & (i_v == 0):
            tl.store(decay_prefix + local_token * H, token_raw, token_present)
            tl.store(decay_epoch + local_token * H, epoch, token_present)
            index = ((i_b.to(tl.int64) * chunks + i_chunk) * H + i_h)
            tl.store(CHUNK_DECAY + index, tl.where(end_epoch == 0, end_raw, -float('inf')))
    else:
        prefix = tl.load(
            decay_prefix + local_token * H,
            mask=token_present,
            other=0.0,
        ).to(tl.float32)
        if PreparedActive is None:
            epoch = tl.load(
                decay_epoch + local_token * H,
                mask=token_present,
                other=-1,
            ).to(tl.int64)
        else:
            epoch = tl.full((BT,), 0, tl.int64)
        last_token = (tl.minimum(BT, T - i_chunk * BT) - 1).to(offset_dtype)
        end_prefix = tl.load(decay_prefix + last_token * H).to(tl.float32)
        end_epoch = tl.load(decay_epoch + last_token * H).to(tl.int64)
    key_finite = tl.abs(key_log) < float("inf")
    if PreparedActive is not None:
        active_token = token_present & routed
    else:
        active_token = token_present & routed & (epoch == end_epoch)
    leaf_present = feature_present[:, None] & active_token[None, :] & key_finite
    if PreparedSuffix is not None:
        suffix_decay = tl.load(
            PreparedSuffix + base_row + local_token * H, token_present, 0.0,
        )
    else:
        if SummaryGate is None:
            SummaryGate = raw_gate
        next_gate = tl.load(
            SummaryGate + base_row + (local_token + 1) * H,
            (local_token + 1 < BT) & (token + 1 < T), 0.0,
        ).to(tl.float32)
        next_gate = tl.where(next_gate == -float("inf"), 0.0, next_gate)
        suffix_decay = tl.associative_scan(next_gate, 0, _add_decay, reverse=True)
        if KeyDecay is not None and i_d == 0 and i_v == 0:
            tl.store(KeyDecay + base_row + local_token * H, suffix_decay, token_present)
    decay = suffix_decay[None, :]
    masked_key = tl.where(leaf_present, key_log, -float("inf"))
    if KeyDecay is not None and BD >= 2 and k_log.dtype.element_ty == tl.bfloat16:
        keys = masked_key.to(tl.bfloat16)
        left, right = tl.split(keys.reshape(BD // 2, 2, BT).permute(0, 2, 1))
        paired_max = tl.reduce(_pack_bf16_pair(left, right), 1, _max_bf16_pair)
        key_max = _unpack_bf16_pair(paired_max).reshape(BD).to(tl.float32)
    else:
        key_max = tl.max(masked_key, 1)
    row_present = key_max != -float("inf")
    safe_key_max = tl.where(row_present, key_max, 0.0)
    relative = masked_key - safe_key_max[:, None] + decay
    if KeyDecay is not None:
        minimum_input = tl.where((routed & token_present)[None, :], relative, float("inf"))
        if end_epoch == 0 and tl.abs(end_prefix) <= 16.0:
            relative_max = tl.full((BD,), 0.0, tl.float32)
            relative_min = tl.min(minimum_input, 1)
        else:
            relative_max, relative_min = tl.reduce((relative, minimum_input), 1, _merge_summary_bounds)
    else:
        relative_max = tl.max(relative, 1)
    safe_relative_max = tl.where(row_present, relative_max, 0.0)
    maximum = tl.where(row_present, safe_key_max + safe_relative_max, -float("inf"))
    shifted = relative - safe_relative_max[:, None]
    if KeyDecay is not None or COMPACT_SUMMARY:
        # The power-of-two shift preserves representable FP32 subnormal weights.
        weight = tl.exp2(tl.fma(shifted, 1.4426950408889634, 24.0)) * 2.0 ** -24
    else:
        weight = tl.where(leaf_present, libdevice.exp(shifted), 0.0)
    # Fix the FP32 normalization tree across launch geometries. A different
    # tree can cross BF16 rounding boundaries in the downstream readout even
    # when the FP32 difference is only one ULP. Pair token offsets in the
    # established order 32, 4, 2, 1, 16, 8, shrinking the tile at each step.
    if BT == 64:
        a0, a1 = tl.split(tl.permute(weight.reshape(BD, 2, 32), (0, 2, 1)))
        partial = a0 + a1
        a0, a1 = tl.split(tl.permute(partial.reshape(BD, 4, 2, 4), (0, 1, 3, 2)))
        partial = a0 + a1
        a0, a1 = tl.split(tl.permute(partial.reshape(BD, 4, 2, 2), (0, 1, 3, 2)))
        partial = a0 + a1
        a0, a1 = tl.split(partial)
        partial = a0 + a1
        a0, a1 = tl.split(tl.permute(partial.reshape(BD, 2, 2), (0, 2, 1)))
        a0, a1 = tl.split(a0 + a1)
        mass = a0 + a1
    else:
        mass = tl.sum(weight, 1)
    safe_mass = tl.where(row_present, mass, 1.0)
    if FusedWeight is not None and i_v == 0:
        group = (i_b.to(tl.int64) * chunks + i_chunk) * H + i_h
        if KeyDecay is not None:
            valid_feature = (~row_present) | ((relative_max - relative_min) < 32.0)
            within_range = tl.max((~valid_feature & feature_present).to(tl.int32), 0) == 0
        else:
            key_active = routed & token_present
            min_weight = tl.min(tl.where(key_active[None, :], weight, 1.0), 1)
            suitable = (~row_present) | (min_weight >= 1.2664165549094176e-14)
            within_range = tl.max((~suitable & feature_present).to(tl.int32), 0) == 0
        usable = within_range & (end_epoch == 0) & (tl.abs(end_prefix) <= READOUT_DECAY_RANGE)
        tl.store(FusedShift + group * D + feature, tl.where(row_present, maximum, -float("inf")), feature_present)
        tl.store(FusedValid + group * tl.cdiv(D, BD) + i_d, usable)
        if KeyDecay is None:
            score_weight = weight
            if WeightView is not None:
                WeightView.store([i_b, i_chunk, i_h, i_d * BD, 0], score_weight.reshape(1,1,1,BD,BT))
            else:
                offset = group * BT * D + feature[:, None] * BT + local_token[None, :]
                tl.store(FusedWeight + offset, score_weight, feature_present[:, None] & token_present[None, :])


    state_row = ((i_b.to(tl.int64) * chunks + i_chunk) * H + i_h) * D + feature
    if not SKIP_FINAL or i_chunk < chunks-1:
        value_offset = local_token.to(offset_dtype)[:, None] * H * V + lane[None, :]
        if ValueView is not None:
            value_tile = ValueView.load([i_b, i_chunk * BT, i_h, i_v * BV]).reshape(BT, BV).to(tl.float32)
        else:
            value_tile = tl.load(value + value_offset,
                                 token_present[:, None] & lane_present[None, :], 0.0).to(tl.float32)
        if (KeyDecay is not None or COMPACT_SUMMARY) and BV >= 2 and BF16_VALUE_OPERAND:
            absolute = tl.abs(value_tile).to(tl.bfloat16)
            value_left, value_right = tl.split(absolute.reshape(BT, BV // 2, 2))
            value_pair_max = tl.reduce(_pack_bf16_pair(value_left, value_right), 0, _max_bf16_pair)
            max_value = _unpack_bf16_pair(value_pair_max).reshape(BV).to(tl.float32)
        else:
            max_value = tl.max(tl.abs(value_tile), 0)
        downscale = max_value >= 2.0 ** 94
        upscale = max_value < 2.0 ** -64
        value_scale = tl.where(downscale, 2.0 ** -32, tl.where(upscale, 2.0 ** 32, 1.0))
        scaled_value = value_tile * value_scale[None, :]
        if BF16_VALUE_OPERAND:
            scaled_value = scaled_value.to(tl.bfloat16).to(tl.float32)
        if KeyDecay is not None or COMPACT_SUMMARY:
            weighted_value = tl.trans(tl.dot(
                tl.trans(scaled_value), tl.trans(weight * 2.0 ** 24),
                input_precision=DOT_PRECISION,
            ))
        else:
            weighted_value = tl.dot(weight * 2.0 ** 24, scaled_value, input_precision=DOT_PRECISION)
        undo_scale = tl.where(downscale, 2.0 ** 8, tl.where(upscale, 2.0 ** -56, 2.0 ** -24))
        if RECIP_MODE == 2:
            inv_mass = tl.inline_asm_elementwise(
                "rcp.approx.ftz.f32 $0, $1;","=f,f",[safe_mass],tl.float32,is_pure=True,pack=1,
            )
            inv_mass = tl.fma(inv_mass,tl.fma(-safe_mass,inv_mass,1.),inv_mass)
            chunk_mean = weighted_value * inv_mass[:,None]
        else:
            chunk_mean = weighted_value / safe_mass.to(tl.float32)[:, None]
        chunk_mean *= undo_scale[None, :]
        if KeyDecay is None:
            chunk_mean = tl.where(row_present[:, None], chunk_mean, 0.0)
        # For reconstructed keys, an empty row has zero weights, so the
        # finite-value contraction already yields zero.

        state_offset = state_row[:, None] * V + lane[None, :]
        if SummaryView is not None:
            SummaryView.store([i_b, i_chunk, i_h, i_d * BD, i_v * BV], chunk_mean.reshape(1, 1, 1, BD, BV))
        else:
            tl.store(
                local_mean + state_offset,
                chunk_mean,
                mask=feature_present[:, None] & lane_present[None, :],
            )

    if i_v == 0:
        # Preserve a positive tail when FP32 rounds the mass to one.
        if KeyDecay is not None:
            unit_mass = safe_mass == 1.0
            log_mass = libdevice.log(safe_mass)
            if tl.max((unit_mass & row_present).to(tl.int32), 0) != 0:
                tail = tl.sum(tl.where(weight < 1.0, weight, 0.0), 1)
                unit_mass = unit_mass & (tail < 0.5)
                log_mass = tl.where(unit_mass, libdevice.log1p(tail), log_mass)
        else:
            tail = tl.sum(tl.where(weight < 1.0, weight, 0.0), 1)
            log_mass = tl.where(safe_mass == 1.0, libdevice.log1p(tail), libdevice.log(safe_mass))
        chunk_log = tl.where(
            row_present,
            safe_key_max + (safe_relative_max + log_mass),
            -float("inf"),
        )
        tl.store(
            local_log_mass + state_row,
            chunk_log,
            mask=feature_present,
        )
