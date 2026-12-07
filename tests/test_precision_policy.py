"""Precision policy coverage."""

from __future__ import annotations

import pytest
import torch

from tests.ops.recurrent_storage import state_comparison_value
from tests.precision_policy import (
    NormalizedRMSTolerance,
    PRECISION_POLICIES,
    PrecisionKind,
    PrecisionPolicy,
    RelativeErrorBudget,
    Tolerance,
    get_precision_policy,
)

# The storage comparison must allow quantization, not arbitrary state errors.

def test_bf16_midpoint_keeps_arithmetic_error():
    actual = torch.tensor([1.0], dtype=torch.bfloat16)
    reference = torch.tensor([1.00390625 + 1e-7], dtype=torch.float64)
    compared = state_comparison_value(actual, reference)
    torch.testing.assert_close(reference - compared, torch.tensor([1e-7], dtype=torch.float64))


def test_bf16_wrong_stored_value_still_fails():
    actual = torch.tensor([1.0078125], dtype=torch.bfloat16)
    reference = torch.tensor([1.0], dtype=torch.float64)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(state_comparison_value(actual, reference), reference, rtol=2e-5, atol=2e-5)


def test_fp32_comparison_is_unchanged():
    actual = torch.tensor([1.0, -2.0], dtype=torch.float32)
    reference = actual.double() + 1e-4
    torch.testing.assert_close(state_comparison_value(actual, reference), actual.double(), rtol=0, atol=0)


def test_bf16_nonfinite_results_are_not_hidden():
    actual = torch.tensor([torch.inf, -torch.inf, torch.nan], dtype=torch.bfloat16)
    compared = state_comparison_value(actual, torch.zeros(3, dtype=torch.float64))
    torch.testing.assert_close(compared, actual.double(), equal_nan=True)


def test_bf16_finite_extrema_have_bounded_intervals():
    maximum = torch.finfo(torch.bfloat16).max
    actual = torch.tensor([maximum, -maximum], dtype=torch.bfloat16)
    reference = actual.double() * 2
    compared = state_comparison_value(actual, reference)
    assert torch.isfinite(compared).all()
    assert (compared.abs() < reference.abs()).all()


@pytest.mark.parametrize(
    "kind",
    ["forward", "state", "log", "backward"],
)
def test_elementwise_precision_contracts_are_strictly_nested(
    kind: PrecisionKind,
):
    fp32 = PRECISION_POLICIES["fp32"].criterion(kind)
    fp64 = PRECISION_POLICIES["fp64"].criterion(kind)

    assert isinstance(fp32, Tolerance)
    assert isinstance(fp64, Tolerance)
    assert fp64.rtol < fp32.rtol
    assert fp64.atol < fp32.atol


def test_fixed_budget_contract_uses_normalized_rms_and_separate_fp32_log_state():
    fixed_budget = PRECISION_POLICIES["fixed-budget"]

    assert fixed_budget.forward == NormalizedRMSTolerance(max_ratio=5e-3)
    assert fixed_budget.backward == NormalizedRMSTolerance(max_ratio=5e-3)
    assert fixed_budget.state == PRECISION_POLICIES["fp32"].state
    assert fixed_budget.log == Tolerance(rtol=1e-5, atol=1e-5)


def test_fixed_budget_normalized_rms_is_not_an_elementwise_alias():
    elementwise = Tolerance(rtol=6e-2, atol=4e-2)
    expected = torch.ones(10_000, dtype=torch.float64)

    localized_outlier = expected.clone()
    localized_outlier[0] += 0.2
    get_precision_policy("fixed-budget").assert_close(
        localized_outlier,
        expected,
        kind="forward",
    )
    with pytest.raises(AssertionError):
        elementwise.assert_close(localized_outlier, expected)

    global_error = expected + 0.006
    elementwise.assert_close(global_error, expected)
    with pytest.raises(AssertionError, match="normalized RMS error"):
        get_precision_policy("fixed-budget").assert_close(
            global_error,
            expected,
            kind="forward",
        )


def test_fixed_budget_contract_has_no_absolute_error_escape_hatch():
    expected = torch.zeros(100, dtype=torch.float64)
    actual = torch.full_like(expected, 0.9e-6)

    with pytest.raises(AssertionError, match="normalized RMS error"):
        get_precision_policy("fixed-budget").assert_close(
            actual,
            expected,
            kind="forward",
        )


def test_baseline_budget_contract_uses_twice_baseline_error_and_separate_state():
    baseline_budget = PRECISION_POLICIES["baseline-budget"]

    assert baseline_budget.forward == RelativeErrorBudget(multiplier=2.0)
    assert baseline_budget.backward == RelativeErrorBudget(multiplier=2.0)
    assert baseline_budget.state == PRECISION_POLICIES["fp32"].state
    assert baseline_budget.log == Tolerance(rtol=1e-5, atol=1e-5)

    reference = torch.zeros(4, dtype=torch.float64)
    baseline = torch.tensor([0.1, 0.0, 0.0, 0.0], dtype=torch.float64)
    at_budget = torch.tensor([0.2, 0.0, 0.0, 0.0], dtype=torch.float64)
    baseline_budget.assert_close(
        at_budget,
        reference,
        baseline=baseline,
        kind="forward",
    )

    over_budget = torch.tensor([0.200001, 0.0, 0.0, 0.0])
    with pytest.raises(AssertionError, match="baseline-relative maximum error"):
        baseline_budget.assert_close(
            over_budget,
            reference,
            baseline=baseline,
            kind="forward",
        )
    with pytest.raises(AssertionError, match="requires a low-precision baseline"):
        baseline_budget.assert_close(
            at_budget,
            reference,
            kind="forward",
        )


def test_elementwise_contracts_produce_distinct_pass_fail_results():
    expected = torch.tensor([1.0], dtype=torch.float64)

    outside_fp32 = torch.tensor([1.01], dtype=torch.float64)
    with pytest.raises(AssertionError):
        get_precision_policy("fp32").assert_close(
            outside_fp32,
            expected,
            kind="forward",
        )

    fp32_only = torch.tensor([1.00001], dtype=torch.float64)
    get_precision_policy("fp32").assert_close(
        fp32_only,
        expected,
        kind="forward",
    )
    with pytest.raises(AssertionError):
        get_precision_policy("fp64").assert_close(
            fp32_only,
            expected,
            kind="forward",
        )


def test_precision_fixture_matches_selected_cli_contract(
    precision_policy: PrecisionPolicy,
):
    assert precision_policy is PRECISION_POLICIES[precision_policy.name]


@pytest.mark.parametrize("policy_name", ["baseline-budget", "fixed-budget"])
def test_log_mass_uses_shared_fa_tolerance_and_exact_absence(policy_name):
    policy = get_precision_policy(policy_name)
    expected = torch.tensor([-torch.inf, 0.0, 10.0], dtype=torch.float64)
    policy.assert_close(torch.tensor([-torch.inf, 0.9e-5, 10.0001], dtype=torch.float64), expected, kind="log")
    for actual in (
        torch.tensor([-torch.inf, 1.1e-5, 10.0], dtype=torch.float64),
        torch.tensor([-torch.inf, 0.0, 10.00012], dtype=torch.float64),
        torch.tensor([-1000.0, 0.0, 10.0], dtype=torch.float64),
        torch.tensor([-torch.inf, torch.inf, 10.0], dtype=torch.float64),
        torch.tensor([-torch.inf, torch.nan, 10.0], dtype=torch.float64),
    ):
        with pytest.raises(AssertionError):
            policy.assert_close(actual, expected, kind="log")
    absent = torch.full((2,), -torch.inf, dtype=torch.float64)
    policy.assert_close(absent, absent, kind="log")


def test_removed_precision_policy_is_rejected():
    with pytest.raises(ValueError, match="unknown precision policy 'reduced-storage'"):
        get_precision_policy("reduced-storage")
