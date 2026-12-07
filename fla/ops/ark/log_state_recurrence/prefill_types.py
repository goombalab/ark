"""Named internal prefill results; custom-op boundaries flatten tensor fields."""
from typing import NamedTuple
import torch
from fla.ops.ark.state import LogArkState


class GradientNeeds(NamedTuple):
    """Recurrent/blend gradient requests shared by its backward stages."""
    q_log: bool = True
    k_log: bool = True
    value: bool = True
    gate: bool = True
    attention_mean: bool = True
    attention_log: bool = True


class PrefillWorkspaces(NamedTuple):
    """State fields may be absent when multi-chunk backward reconstructs them."""
    boundary_mean: torch.Tensor | None
    boundary_log_mass: torch.Tensor | None
    local_mean: torch.Tensor | None
    local_log_mass: torch.Tensor | None
    decay_prefix: torch.Tensor
    decay_epoch: torch.Tensor
    chunk_decay: torch.Tensor


class PrefillResult(NamedTuple):
    output: torch.Tensor | None
    linear_mean: torch.Tensor | None
    linear_log: torch.Tensor | None
    route: torch.Tensor
    final_state: LogArkState | None
    auxiliaries: PrefillWorkspaces | None


class BackwardWorkspaces(NamedTuple):
    """Prepared derivative operands.

    Summary probabilities are empty only for a single chunk, where no later
    chunk depends on its state. Readout weights are always populated.
    """
    states: PrefillWorkspaces
    row_shift: torch.Tensor
    row_denominator: torch.Tensor
    summary_probability: torch.Tensor
    prefix_low: torch.Tensor
    readout_weights: torch.Tensor

    # Backward-only shared allocation: boundary readout weights, query/key
    # factors, pair scales, key prefix factors, and per-chunk key maxima.
    # Region layout is defined by _readout_arena_views; no inference state.
    readout_arena: torch.Tensor

    # [batch, chunk, query_head, 4] flags for 16-query row groups:
    # 0 = compensated reconstruction, 1 = safe diagonal factorization,
    # 2 = shared chunk scaling. Used by reconstruction and gradient stages.
    readout_scale_flags: torch.Tensor
    packed_pair_exceptions: tuple[torch.Tensor, torch.Tensor] | None = None
