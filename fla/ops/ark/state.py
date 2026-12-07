"""Typed recurrent-state contracts for Ark's log-state algorithm."""

from __future__ import annotations

from typing import NamedTuple

import torch


class LogArkState(NamedTuple):
    """Normalized mean and logarithmic mass; the mean is not in log space."""

    mean: torch.Tensor
    log_mass: torch.Tensor


ArkState = LogArkState


__all__ = ["ArkState", "LogArkState"]
