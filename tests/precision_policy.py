"""Precision contracts for strict log-feature Ark prefill oracle tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, cast

import torch


PrecisionKind = Literal[
    "forward",
    "state",
    "log",
    "backward",
]
PrecisionName = Literal[
    "fixed-budget",
    "baseline-budget",
    "fp32",
    "fp64",
]
Message = str | Callable[[str], str] | None


@dataclass(frozen=True)
class Tolerance:
    """Elementwise ``atol + rtol * abs(reference)`` criterion."""

    rtol: float
    atol: float

    def assert_close(
        self,
        actual: torch.Tensor,
        expected: torch.Tensor,
        *,
        baseline: torch.Tensor | None = None,
        msg: Message = None,
    ) -> None:
        del baseline
        torch.testing.assert_close(
            actual,
            expected,
            rtol=self.rtol,
            atol=self.atol,
            msg=msg,
        )


@dataclass(frozen=True)
class NormalizedRMSTolerance:
    """Global normalized-RMS error contract."""

    max_ratio: float
    epsilon: float = 1e-8

    def assert_close(
        self,
        actual: torch.Tensor,
        expected: torch.Tensor,
        *,
        baseline: torch.Tensor | None = None,
        msg: Message = None,
    ) -> None:
        del baseline
        if actual.shape != expected.shape:
            raise AssertionError(
                f"shape mismatch: actual={tuple(actual.shape)}, "
                f"expected={tuple(expected.shape)}"
            )
        actual64 = actual.detach().double()
        expected64 = expected.detach().double()
        if not bool(torch.isfinite(actual64).all()):
            raise AssertionError("actual contains a non-finite value")
        if not bool(torch.isfinite(expected64).all()):
            raise AssertionError("reference contains a non-finite value")
        error = actual64 - expected64
        error_rms = error.square().mean().sqrt()
        reference_rms = expected64.square().mean().sqrt()
        ratio = error_rms / (reference_rms + self.epsilon)
        if float(ratio.item()) < self.max_ratio:
            return
        detail = (
            "normalized RMS error is too large: "
            f"ratio={float(ratio.item()):.9e}, "
            f"limit={self.max_ratio:.9e}, "
            f"error_rms={float(error_rms.item()):.9e}, "
            f"reference_rms={float(reference_rms.item()):.9e}"
        )
        if callable(msg):
            detail = msg(detail)
        elif msg is not None:
            detail = msg
        raise AssertionError(detail)


@dataclass(frozen=True)
class RelativeErrorBudget:
    """Maximum-error budget relative to a named low-precision baseline."""

    multiplier: float

    def assert_close(
        self,
        actual: torch.Tensor,
        expected: torch.Tensor,
        *,
        baseline: torch.Tensor | None = None,
        msg: Message = None,
    ) -> None:
        if baseline is None:
            raise AssertionError(
                "baseline-budget precision requires a low-precision baseline"
            )
        if actual.shape != expected.shape or baseline.shape != expected.shape:
            raise AssertionError(
                "shape mismatch: "
                f"actual={tuple(actual.shape)}, "
                f"baseline={tuple(baseline.shape)}, "
                f"expected={tuple(expected.shape)}"
            )
        actual64 = actual.detach().double()
        baseline64 = baseline.detach().double()
        expected64 = expected.detach().double()
        for name, tensor in (
            ("actual", actual64),
            ("baseline", baseline64),
            ("reference", expected64),
        ):
            if not bool(torch.isfinite(tensor).all()):
                raise AssertionError(f"{name} contains a non-finite value")
        actual_error = (actual64 - expected64).abs().max()
        baseline_error = (baseline64 - expected64).abs().max()
        limit = self.multiplier * baseline_error
        if float(actual_error.item()) <= float(limit.item()):
            return
        detail = (
            "baseline-relative maximum error is too large: "
            f"actual_error={float(actual_error.item()):.9e}, "
            f"baseline_error={float(baseline_error.item()):.9e}, "
            f"multiplier={self.multiplier:.9e}, "
            f"limit={float(limit.item()):.9e}"
        )
        if callable(msg):
            detail = msg(detail)
        elif msg is not None:
            detail = msg
        raise AssertionError(detail)


PrecisionCriterion = Tolerance | NormalizedRMSTolerance | RelativeErrorBudget


@dataclass(frozen=True)
class PrecisionPolicy:
    """Named pass/fail contract selected once for a pytest invocation."""

    name: PrecisionName
    forward: PrecisionCriterion
    state: PrecisionCriterion
    log: PrecisionCriterion
    backward: PrecisionCriterion

    def criterion(self, kind: PrecisionKind) -> PrecisionCriterion:
        return getattr(self, kind)

    def requires_baseline(self, kind: PrecisionKind) -> bool:
        return isinstance(self.criterion(kind), RelativeErrorBudget)

    def assert_close(
        self,
        actual: torch.Tensor,
        expected: torch.Tensor,
        *,
        kind: PrecisionKind,
        baseline: torch.Tensor | None = None,
        msg: Message = None,
    ) -> None:
        if kind == "log":
            if actual.shape != expected.shape:
                raise AssertionError("log-mass shape mismatch")
            absent = torch.isneginf(expected)
            for name, tensor in (("actual", actual), ("reference", expected)):
                if not torch.equal(torch.isneginf(tensor), absent):
                    raise AssertionError(f"{name} log-mass absence mask differs")
                if not bool(torch.isfinite(tensor[~absent]).all()):
                    raise AssertionError(f"{name} log mass contains NaN or positive infinity")
            actual, expected = actual[~absent].double(), expected[~absent].double()
            if actual.numel() == 0:
                return
        self.criterion(kind).assert_close(
            actual,
            expected,
            baseline=baseline,
            msg=msg,
        )


_FP32_LOG_TOLERANCE = Tolerance(rtol=2e-5, atol=2e-5)
# Both budgets use the FP32 LSE tolerance from FA's combine tests for log mass.
# This is separate from the selected output/gradient error budgets.
_FA_LOG_TOLERANCE = Tolerance(rtol=1e-5, atol=1e-5)


PRECISION_POLICIES: dict[PrecisionName, PrecisionPolicy] = {
    # This is the fixed normalized-RMS contract commonly used by FLA tests.
    "fixed-budget": PrecisionPolicy(
        name="fixed-budget",
        forward=NormalizedRMSTolerance(max_ratio=5e-3),
        state=_FP32_LOG_TOLERANCE,
        log=_FA_LOG_TOLERANCE,
        backward=NormalizedRMSTolerance(max_ratio=5e-3),
    ),
    # FlashAttention compares attention outputs and gradients with a
    # low-precision eager baseline. Persistent Ark state has no FA analogue.
    "baseline-budget": PrecisionPolicy(
        name="baseline-budget",
        forward=RelativeErrorBudget(multiplier=2.0),
        state=_FP32_LOG_TOLERANCE,
        log=_FA_LOG_TOLERANCE,
        backward=RelativeErrorBudget(multiplier=2.0),
    ),
    "fp32": PrecisionPolicy(
        name="fp32",
        forward=Tolerance(rtol=2e-5, atol=2e-5),
        state=Tolerance(rtol=2e-5, atol=2e-5),
        log=_FP32_LOG_TOLERANCE,
        backward=Tolerance(rtol=5e-5, atol=5e-5),
    ),
    "fp64": PrecisionPolicy(
        name="fp64",
        forward=Tolerance(rtol=2e-12, atol=2e-12),
        state=Tolerance(rtol=2e-12, atol=2e-12),
        log=Tolerance(rtol=2e-12, atol=2e-12),
        backward=Tolerance(rtol=2e-11, atol=2e-11),
    ),
}


def get_precision_policy(name: str) -> PrecisionPolicy:
    try:
        return PRECISION_POLICIES[cast(PrecisionName, name)]
    except KeyError as error:
        choices = ", ".join(PRECISION_POLICIES)
        raise ValueError(
            f"unknown precision policy {name!r}; expected one of: {choices}"
        ) from error


__all__ = [
    "PRECISION_POLICIES",
    "NormalizedRMSTolerance",
    "PrecisionCriterion",
    "PrecisionKind",
    "PrecisionName",
    "PrecisionPolicy",
    "RelativeErrorBudget",
    "Tolerance",
    "get_precision_policy",
]
