"""Shared fixtures for the supported Ark log-state prefill."""

import pytest


@pytest.fixture
def log_prefill():
    from fla.ops.ark.log_state_recurrence import normalized_ark_log_feature_prefill

    return normalized_ark_log_feature_prefill
