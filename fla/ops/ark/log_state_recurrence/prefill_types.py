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


class KeyScales(NamedTuple):
    weights: torch.Tensor
    maxima: torch.Tensor
    groups: torch.Tensor
    counts: torch.Tensor


class BackwardWorkspaces(NamedTuple):
    """Prepared derivative operands.

    Summary probabilities are empty only for a single chunk, where no later
    chunk depends on its state. Readout weights are always populated.
    """
    states: PrefillWorkspaces
    row_shift: torch.Tensor
    row_denominator: torch.Tensor
    summary_probability: torch.Tensor
    readout_weights: torch.Tensor
    boundary_weights: torch.Tensor
    pair_scale: torch.Tensor
    keys: KeyScales
