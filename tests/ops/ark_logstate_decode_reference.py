"""Test-only differentiable PyTorch reference for log-state Ark decode.

This module implements the semantic decode equation directly in FP64.  It is
intended for readable correctness checks and autograd comparisons, not
bitwise reproduction of a particular Triton reduction order.  Raw-state
numerical references live beside this helper under ``tests/ops``.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from fla.ops.ark.state import LogArkState


def _normalize_route(
    route: torch.Tensor,
    expected: tuple[int, int, int],
) -> torch.Tensor:
    if route.shape == (*expected, 1):
        route = route[..., 0]
    if route.shape != expected:
        raise ValueError(
            f"linear_route must have shape {expected} or {(*expected, 1)}, "
            f"got {tuple(route.shape)}"
        )
    if route.dtype != torch.bool:
        if not bool(((route == 0) | (route == 1)).all()):
            raise ValueError("linear_route must be binary")
        route = route.to(torch.bool)
    return route


def _normalize_gate(
    gate: torch.Tensor,
    *,
    batch: int,
    state_heads: int,
    query_heads: int,
) -> torch.Tensor:
    if gate.ndim != 3 or gate.shape[:2] != (batch, 1):
        raise ValueError("logf_linear must have shape [B,1,Hs] or [B,1,Hq]")
    if gate.shape[2] not in (state_heads, query_heads):
        raise ValueError("logf_linear must have shape [B,1,Hs] or [B,1,Hq]")
    gate = gate[:, 0]
    if gate.shape[1] == query_heads and query_heads != state_heads:
        grouped = gate.reshape(batch, state_heads, query_heads // state_heads)
        if not bool((grouped == grouped[..., :1]).all()):
            raise ValueError(
                "log-state reference requires one decay per recurrent-state group"
            )
        gate = grouped[..., 0]
    gate = gate.double()
    valid = torch.isneginf(gate) | (torch.isfinite(gate) & (gate <= 0.0))
    if not bool(valid.all()):
        raise ValueError(
            "decode gate must be nonpositive finite or structural -inf"
        )
    return gate


def _update_logstate_reference(
    state: LogArkState,
    k_log: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    route: torch.Tensor,
) -> LogArkState:
    """Apply the log recurrent update without materializing raw masses."""

    mean = state.mean.double()
    log_mass = state.log_mass.double()
    k_log = k_log.double()
    value = value.double()

    decayed = torch.where(
        torch.isfinite(log_mass),
        log_mass + gate[..., None],
        torch.full_like(log_mass, -torch.inf),
    )
    incoming = torch.where(
        route[..., None],
        k_log,
        torch.full_like(k_log, -torch.inf),
    )
    merged = torch.logaddexp(decayed, incoming)
    present = torch.isfinite(merged)
    safe_merged = torch.where(present, merged, torch.zeros_like(merged))
    old_weight = torch.where(
        torch.isfinite(decayed) & present,
        torch.exp(decayed - safe_merged),
        torch.zeros_like(merged),
    )
    new_weight = torch.where(
        torch.isfinite(incoming) & present,
        torch.exp(incoming - safe_merged),
        torch.zeros_like(merged),
    )
    merged_mean = (
        old_weight[..., None] * mean
        + new_weight[..., None] * value[..., None, :]
    )
    return LogArkState(
        torch.where(
            present[..., None],
            merged_mean,
            torch.zeros_like(merged_mean),
        ),
        merged,
    )


def _linear_branch(
    q_log: torch.Tensor,
    state: LogArkState,
    *,
    linear_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    leaves = q_log.double() + state.log_mass.double() + math.log(linear_scale)
    log_mass = torch.logsumexp(leaves, dim=0)
    if bool(torch.isfinite(log_mass)):
        weight = torch.exp(leaves - log_mass)
        mean = torch.sum(weight[:, None] * state.mean.double(), dim=0)
    else:
        mean = torch.zeros(
            state.mean.shape[-1],
            device=q_log.device,
            dtype=torch.float64,
        )
    return mean, log_mass


def _packed_attention_branch(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    key_positions: torch.Tensor,
    logk_cache: torch.Tensor,
    *,
    query_position: int,
    query_log_decay: torch.Tensor,
    attention_scale: float,
    valid_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    slots = torch.arange(valid_count, device=q.device)
    positions = key_positions[:valid_count]
    slots = slots[(positions >= 0) & (positions <= query_position)]
    if slots.numel() == 0:
        return (
            torch.zeros(v_cache.shape[-1], device=q.device, dtype=torch.float64),
            torch.full((), -torch.inf, device=q.device, dtype=torch.float64),
        )
    logits = (
        torch.einsum("d,td->t", q.double(), k_cache[slots].double())
        * attention_scale
        + query_log_decay.double()
        - logk_cache[slots].double()
    )
    log_mass = torch.logsumexp(logits, dim=0)
    weights = torch.softmax(logits, dim=0)
    mean = torch.sum(weights[:, None] * v_cache[slots].double(), dim=0)
    return mean, log_mass


def _blend_branches(
    linear_mean: torch.Tensor,
    linear_log_mass: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log_mass: torch.Tensor,
) -> torch.Tensor:
    has_linear = bool(torch.isfinite(linear_log_mass))
    has_attention = bool(torch.isfinite(attention_log_mass))
    if has_linear and has_attention:
        weights = torch.softmax(
            torch.stack((linear_log_mass, attention_log_mass)),
            dim=0,
        )
        return weights[0] * linear_mean + weights[1] * attention_mean
    if has_linear:
        return linear_mean
    if has_attention:
        return attention_mean
    return torch.zeros_like(linear_mean)


def logstate_decode_reference(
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
) -> tuple[torch.Tensor, LogArkState]:
    """Decode one token with direct FP64 PyTorch equations.

    The signature and shapes mirror ``fused_decode_step_logstate``.  Without
    explicit final-state buffers, output and state remain FP64 so this function
    can serve as a tolerance-based semantic reference and retain autograd. BF16
    or FP32 final-state buffers follow the fused inference contract: they are filled
    under ``no_grad`` and the returned buffered state is intentionally detached.
    """

    if q_feature_log.ndim != 4 or q_feature_log.shape[1] != 1:
        raise ValueError("q_feature_log must have shape [B,1,Hq,K]")
    if k_feature_log.ndim != 4 or k_feature_log.shape[1] != 1:
        raise ValueError("k_feature_log must have shape [B,1,Hs,K]")
    if v_linear.ndim != 4 or v_linear.shape[1] != 1:
        raise ValueError("v_linear must have shape [B,1,Hs,V]")
    batch, _, query_heads, feature_dim = q_feature_log.shape
    state_heads = k_feature_log.shape[2]
    value_dim = v_linear.shape[-1]
    kv_heads = k_buf.shape[2] if k_buf.ndim == 4 else -1
    if query_heads % state_heads != 0 or query_heads % kv_heads != 0:
        raise ValueError("query heads must be divisible by state and KV heads")
    if k_feature_log.shape != (batch, 1, state_heads, feature_dim):
        raise ValueError("q/k log-features must share batch and feature dimensions")
    if v_linear.shape != (batch, 1, state_heads, value_dim):
        raise ValueError("v_linear must share [B,1,Hs] with k_feature_log")
    if q_attn.shape != (batch, 1, query_heads, feature_dim):
        raise ValueError("q_attn must have shape [B,1,Hq,K]")
    if k_buf.ndim != 4 or k_buf.shape[0] != batch or k_buf.shape[3] != feature_dim:
        raise ValueError("k_buf must have shape [B,Tk,Hkv,K]")
    cache_length = k_buf.shape[1]
    if v_buf.shape != (batch, cache_length, kv_heads, value_dim):
        raise ValueError("v_buf must have shape [B,Tk,Hkv,V]")
    if key_idx.shape != (batch, cache_length, kv_heads):
        raise ValueError("key_idx must match the cache's [B,Tk,Hkv] shape")
    if q_pos_start.shape != (batch, query_heads) or q_pos_start.dtype != torch.int32:
        raise ValueError("q_pos_start must be int32 [B,Hq]")
    if logf_cumsum.ndim != 3 or logf_cumsum.shape[:1] != (batch,):
        raise ValueError("logf_cumsum must have shape [B,T,Hq]")
    if logf_cumsum.shape[2] != query_heads:
        raise ValueError("logf_cumsum must have shape [B,T,Hq]")
    if logk_buf.shape != (batch, cache_length, kv_heads):
        raise ValueError("logk_buf must have shape [B,Tk,Hkv]")
    if not math.isfinite(float(attention_scale)) or float(attention_scale) <= 0:
        raise ValueError("attention_scale must be finite and positive")
    if not math.isfinite(float(linear_scale)) or float(linear_scale) <= 0:
        raise ValueError("linear_scale must be finite and positive")

    mean0 = initial_state.mean
    log0 = initial_state.log_mass
    if log0.ndim == 4 and log0.shape[-1] == 1:
        log0 = log0[..., 0]
    if mean0.shape != (batch, state_heads, feature_dim, value_dim):
        raise ValueError("log-state mean must have shape [B,Hs,K,V]")
    if log0.shape != (batch, state_heads, feature_dim):
        raise ValueError("log-mass state must have shape [B,Hs,K]")
    if not bool(torch.isfinite(mean0).all()):
        raise ValueError("log-state mean must be finite")
    if not bool((torch.isfinite(log0) | torch.isneginf(log0)).all()):
        raise ValueError("log-mass state must be finite or -inf")
    if not bool(
        torch.where(
            torch.isneginf(log0)[..., None],
            mean0 == 0,
            torch.ones_like(mean0, dtype=torch.bool),
        ).all()
    ):
        raise ValueError("log-state mean must be zero wherever log-mass is -inf")

    q_log = q_feature_log[:, 0]
    k_log = k_feature_log[:, 0]
    value = v_linear[:, 0]
    if not bool((torch.isfinite(q_log) | torch.isneginf(q_log)).all()):
        raise ValueError("query log-features must be finite or -inf")
    if not bool((torch.isfinite(k_log) | torch.isneginf(k_log)).all()):
        raise ValueError("key log-features must be finite or -inf")
    route = _normalize_route(linear_route, (batch, 1, state_heads))[:, 0]
    gate = _normalize_gate(
        logf_linear,
        batch=batch,
        state_heads=state_heads,
        query_heads=query_heads,
    )
    state = _update_logstate_reference(
        LogArkState(mean0, log0),
        k_log,
        value,
        gate,
        route,
    )

    if n_valid is None:
        valid_counts = torch.full(
            (batch, kv_heads),
            cache_length,
            device=k_buf.device,
            dtype=torch.int32,
        )
    else:
        if n_valid.shape != (batch, kv_heads) or n_valid.dtype != torch.int32:
            raise ValueError("n_valid must be int32 [B,Hkv]")
        if not bool(((n_valid >= 0) & (n_valid <= cache_length)).all()):
            raise ValueError("n_valid must lie within the allocated cache")
        valid_counts = n_valid

    outputs: list[torch.Tensor] = []
    state_group = query_heads // state_heads
    kv_group = query_heads // kv_heads
    for batch_index in range(batch):
        head_outputs: list[torch.Tensor] = []
        for query_head in range(query_heads):
            state_head = query_head // state_group
            kv_head = query_head // kv_group
            query_position = int(q_pos_start[batch_index, query_head].item())
            if not 0 <= query_position < logf_cumsum.shape[1]:
                raise ValueError("q_pos_start must index logf_cumsum")
            linear_mean, linear_log = _linear_branch(
                q_log[batch_index, query_head],
                LogArkState(
                    state.mean[batch_index, state_head],
                    state.log_mass[batch_index, state_head],
                ),
                linear_scale=linear_scale,
            )
            attention_mean, attention_log = _packed_attention_branch(
                q_attn[batch_index, 0, query_head],
                k_buf[batch_index, :, kv_head],
                v_buf[batch_index, :, kv_head],
                key_idx[batch_index, :, kv_head],
                logk_buf[batch_index, :, kv_head],
                query_position=query_position,
                query_log_decay=logf_cumsum[
                    batch_index,
                    query_position,
                    query_head,
                ],
                attention_scale=attention_scale,
                valid_count=int(valid_counts[batch_index, kv_head].item()),
            )
            head_outputs.append(
                _blend_branches(linear_mean, linear_log, attention_mean, attention_log)
            )
        outputs.append(torch.stack(head_outputs, dim=0))
    output = torch.stack(outputs, dim=0)[:, None]

    if final_state_buffers is None:
        return output, state
    mean_buffer = final_state_buffers.mean
    log_buffer = final_state_buffers.log_mass
    if log_buffer.ndim == 4 and log_buffer.shape[-1] == 1:
        log_buffer = log_buffer[..., 0]
    if mean_buffer.shape != state.mean.shape or log_buffer.shape != state.log_mass.shape:
        raise ValueError("final stable buffers must match the reference state shapes")
    if mean_buffer.dtype not in (torch.bfloat16, torch.float32) or log_buffer.dtype != mean_buffer.dtype:
        raise TypeError("final state buffers must use matching BF16 or FP32 storage")
    if mean_buffer.data_ptr() == mean0.data_ptr() or log_buffer.data_ptr() == log0.data_ptr():
        raise ValueError("log decode requires distinct input and output state buffers")
    with torch.no_grad():
        mean_buffer.copy_(state.mean)
        log_buffer.copy_(state.log_mass)
    return output, LogArkState(mean_buffer, log_buffer)


__all__ = ["logstate_decode_reference"]
