"""Test-only independent FP64 reference for normalized log-feature GLA.

This module deliberately uses ordinary PyTorch tensor operations and a
token-by-token recurrence.  Production kernels must not import it.  It is the
specification reference for the canonical ``(log_mass, mean)`` state:

``log_mass = log(z)`` and ``mean = n / z``.

Absence has no separate stored flag: it is encoded only as
``log_mass = -inf`` and ``mean = 0``.  Neither raw positive Q/K features nor
recurrent numerator/denominator tensors are constructed.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from fla.modules.activations import relu_log_feature
from fla.ops.ark.log_state_recurrence.chunk import (normalized_ark_log_feature_prefill)
from fla.ops.ark.state import LogArkState


def structural_zero_log_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log_mass: torch.Tensor,
    *,
    scale: float,
    layer_idx: int | None = None,
    output_final_state: bool = False,
):
    """Test the shared prefill core with exact structural-zero log-features."""

    return normalized_ark_log_feature_prefill(
        relu_log_feature(q),
        relu_log_feature(k),
        v,
        raw_gate,
        route,
        attention_mean,
        attention_log_mass,
        scale=scale,
        layer_idx=layer_idx,
        output_final_state=output_final_state,
        strict_positive=False,
    )


class LogFeatureReferenceOutput(NamedTuple):
    mean: torch.Tensor
    log_mass: torch.Tensor
    final_state: LogArkState


def _valid_log_coordinate(value: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(value) | torch.isneginf(value)


def _exp_nonpositive(exponent: torch.Tensor) -> torch.Tensor:
    """Keep the FP64 reference honest about max-shifted exponentiation."""

    finite = torch.isfinite(exponent)
    if bool(finite.any()) and not bool((exponent[finite] <= 0.0).all()):
        raise AssertionError(
            "log-feature reference exponent must be nonpositive"
        )
    return torch.exp(exponent)


def _validate_log_barycenter(
    mean: torch.Tensor,
    log_mass: torch.Tensor,
    *,
    name: str,
) -> None:
    if log_mass.shape != mean.shape[:-1]:
        raise ValueError(f"{name} log mass must match its mean row shape")
    if not bool(_valid_log_coordinate(log_mass).all()):
        raise ValueError(f"{name} log mass must contain only finite values or -inf")
    if not bool(torch.isfinite(mean).all()):
        raise ValueError(f"{name} mean must be finite")
    absent_is_zero = torch.where(
        torch.isneginf(log_mass)[..., None],
        mean == 0.0,
        torch.ones_like(mean, dtype=torch.bool),
    )
    if not bool(absent_is_zero.all()):
        raise ValueError(f"{name} mean must be zero wherever log mass is -inf")


def merge_log_barycenters(
    mean_a: torch.Tensor,
    log_a: torch.Tensor,
    mean_b: torch.Tensor,
    log_b: torch.Tensor,
) -> LogArkState:
    """Merge two positive measures without evaluating an empty/empty merge."""

    if mean_a.shape != mean_b.shape:
        raise ValueError("barycenter means must have the same shape")
    if log_a.shape != mean_a.shape[:-1] or log_b.shape != log_a.shape:
        raise ValueError("log masses must match the mean row shape")
    _validate_log_barycenter(mean_a, log_a, name="left barycenter")
    _validate_log_barycenter(mean_b, log_b, name="right barycenter")

    present_a = torch.isfinite(log_a)
    present_b = torch.isfinite(log_b)
    both = present_a & present_b

    safe_a = torch.where(present_a, log_a, torch.zeros_like(log_a))
    safe_b = torch.where(present_b, log_b, torch.zeros_like(log_b))
    # Do not use torch.maximum/minimum here.  At an exact tie their autograd
    # rules split the derivative equally between both inputs, so
    # ``minimum - maximum`` spuriously has zero derivative.  Select one
    # dominant branch explicitly; the value remains symmetric while the
    # softmax/logaddexp VJP at a tie is the correct 1/2, 1/2 split.
    a_is_dominant = safe_a >= safe_b
    dominant_log = torch.where(a_is_dominant, safe_a, safe_b)
    other_log = torch.where(a_is_dominant, safe_b, safe_a)
    small_weight = torch.where(
        both,
        _exp_nonpositive(other_log - dominant_log),
        torch.zeros_like(dominant_log),
    )
    small_probability = small_weight / (1.0 + small_weight)
    dominant_mean = torch.where(
        a_is_dominant[..., None], mean_a, mean_b
    )
    other_mean = torch.where(
        a_is_dominant[..., None], mean_b, mean_a
    )
    merged_mean = dominant_mean + small_probability[..., None] * (
        other_mean - dominant_mean
    )
    merged_mean = torch.where(
        (present_a & ~present_b)[..., None],
        mean_a,
        merged_mean,
    )
    merged_mean = torch.where(
        (present_b & ~present_a)[..., None],
        mean_b,
        merged_mean,
    )
    present = present_a | present_b
    merged_mean = torch.where(
        present[..., None],
        merged_mean,
        torch.zeros_like(merged_mean),
    )
    merged_log = torch.where(
        both,
        dominant_log + torch.log1p(small_weight),
        torch.where(
            present_a,
            log_a,
            torch.where(
                present_b,
                log_b,
                torch.full_like(log_a, -torch.inf),
            ),
        ),
    )
    return LogArkState(merged_mean, merged_log)


def decay_log_barycenter(
    state: LogArkState,
    log_decay: torch.Tensor,
) -> LogArkState:
    """Apply a decay, treating log_decay=-inf as exact erasure."""

    if log_decay.shape != state.log_mass.shape[:-1]:
        raise ValueError("log decay must have shape [B,H]")
    _validate_log_barycenter(
        state.mean,
        state.log_mass,
        name="state",
    )
    if not bool(
        (
            torch.isneginf(log_decay)
            | (torch.isfinite(log_decay) & (log_decay <= 0.0))
        ).all()
    ):
        raise ValueError("log decay must be nonpositive finite or -inf")
    survives = torch.isfinite(state.log_mass) & torch.isfinite(
        log_decay[..., None]
    )
    safe_decay = torch.where(
        torch.isfinite(log_decay),
        log_decay,
        torch.zeros_like(log_decay),
    )
    log_mass = torch.where(
        survives,
        state.log_mass + safe_decay[..., None],
        torch.full_like(state.log_mass, -torch.inf),
    )
    mean = torch.where(
        survives[..., None],
        state.mean,
        torch.zeros_like(state.mean),
    )
    return LogArkState(mean, log_mass)


def normalized_log_feature_gla_reference(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    *,
    scale: float,
    initial_state: LogArkState | None = None,
) -> LogFeatureReferenceOutput:
    """Evaluate exact normalized causal GLA from log features in FP64.

    Shapes are ``q_log[B,T,HQ,D]``, ``k_log[B,T,HS,D]``,
    ``value[B,T,HS,V]``, ``raw_gate[B,T,HS]``, and ``route[B,T,HS]``.
    ``raw_gate`` contains incremental log decays.  A value of ``-inf`` is an
    exact-zero decay and structurally removes all preceding state mass.
    """

    if q_log.ndim != 4 or k_log.ndim != 4 or value.ndim != 4:
        raise ValueError("q_log, k_log, and value must have rank four")
    B, T, HQ, D = q_log.shape
    if k_log.shape[:2] != (B, T) or k_log.shape[-1] != D:
        raise ValueError("q_log and k_log must share batch, time, and feature dimensions")
    HS = k_log.shape[2]
    V = value.shape[-1]
    if value.shape[:3] != (B, T, HS):
        raise ValueError("value must share [B,T,HS] with k_log")
    if raw_gate.shape != (B, T, HS):
        raise ValueError("raw_gate must have shape [B,T,HS]")
    if route.shape == (B, T, HS, 1):
        route = route[..., 0]
    if route.shape != (B, T, HS):
        raise ValueError("route must have shape [B,T,HS]")
    if HQ % HS != 0:
        raise ValueError("query heads must be divisible by state heads")
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError("scale must be finite and positive")
    if route.dtype != torch.bool:
        if not bool(((route == 0) | (route == 1)).all()):
            raise ValueError("route must be a hard binary mask")
        route = route.to(torch.bool)

    q64 = q_log.to(torch.float64)
    k64 = k_log.to(torch.float64)
    v64 = value.to(torch.float64)
    gate64 = raw_gate.to(torch.float64)
    if not bool(_valid_log_coordinate(q64).all()):
        raise ValueError("q_log must contain only finite values or -inf")
    if not bool(_valid_log_coordinate(k64).all()):
        raise ValueError("k_log must contain only finite values or -inf")
    valid_gate = torch.isneginf(gate64) | (
        torch.isfinite(gate64) & (gate64 <= 0.0)
    )
    if not bool(valid_gate.all()):
        raise ValueError(
            "raw_gate must contain only nonpositive finite values or -inf"
        )
    if not bool(torch.isfinite(v64).all()):
        raise ValueError("value must be finite")

    if initial_state is None:
        state = LogArkState(
            torch.zeros((B, HS, D, V), device=q_log.device, dtype=torch.float64),
            torch.full(
                (B, HS, D),
                -torch.inf,
                device=q_log.device,
                dtype=torch.float64,
            ),
        )
    else:
        if initial_state.mean.shape != (B, HS, D, V):
            raise ValueError("initial mean has the wrong shape")
        if initial_state.log_mass.shape != (B, HS, D):
            raise ValueError("initial log mass has the wrong shape")
        state = LogArkState(
            initial_state.mean.to(torch.float64),
            initial_state.log_mass.to(torch.float64),
        )
        _validate_log_barycenter(
            state.mean,
            state.log_mass,
            name="initial state",
        )

    group = HQ // HS
    outputs: list[torch.Tensor] = []
    output_logs: list[torch.Tensor] = []
    log_scale = math.log(float(scale))

    for token in range(T):
        state = decay_log_barycenter(state, gate64[:, token])
        key_present = route[:, token, :, None] & torch.isfinite(k64[:, token])
        key_log = torch.where(
            key_present,
            k64[:, token],
            torch.full_like(k64[:, token], -torch.inf),
        )
        key_mean = v64[:, token, :, None, :].expand(B, HS, D, V)
        key_mean = torch.where(
            key_present[..., None],
            key_mean,
            torch.zeros_like(key_mean),
        )
        state = merge_log_barycenters(
            state.mean,
            state.log_mass,
            key_mean,
            key_log,
        )

        query_log = q64[:, token]
        state_log = state.log_mass.repeat_interleave(group, dim=1)
        state_mean = state.mean.repeat_interleave(group, dim=1)
        leaf_present = torch.isfinite(query_log) & torch.isfinite(state_log)
        safe_leaf = torch.where(
            leaf_present,
            query_log + state_log,
            torch.zeros_like(query_log),
        )
        row_present = leaf_present.any(dim=-1)
        maximum = torch.max(
            torch.where(
                leaf_present,
                safe_leaf,
                torch.full_like(safe_leaf, -torch.inf),
            ),
            dim=-1,
        ).values
        safe_maximum = torch.where(
            row_present,
            maximum,
            torch.zeros_like(maximum),
        )
        exponent = torch.where(
            leaf_present,
            safe_leaf - safe_maximum[..., None],
            torch.zeros_like(safe_leaf),
        )
        weight = torch.where(
            leaf_present,
            _exp_nonpositive(exponent),
            torch.zeros_like(safe_leaf),
        )
        mass = torch.sum(weight, dim=-1)
        safe_mass = torch.where(row_present, mass, torch.ones_like(mass))
        probability = weight / safe_mass[..., None]
        output = torch.einsum("bhd,bhdv->bhv", probability, state_mean)
        output = torch.where(
            row_present[..., None],
            output,
            torch.zeros_like(output),
        )
        output_log = torch.where(
            row_present,
            safe_maximum + torch.log(safe_mass) + log_scale,
            torch.full_like(safe_maximum, -torch.inf),
        )
        outputs.append(output)
        output_logs.append(output_log)

    return LogFeatureReferenceOutput(
        torch.stack(outputs, dim=1),
        torch.stack(output_logs, dim=1),
        state,
    )


__all__ = [
    "LogFeatureReferenceOutput",
    "decay_log_barycenter",
    "merge_log_barycenters",
    "normalized_log_feature_gla_reference",
]
