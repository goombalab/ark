"""Opt-in fixtures shared by model comparisons."""
import pytest
import torch


@pytest.fixture
def deterministic_comparison(monkeypatch):
    # Independent trajectories must not differ solely because embedding
    # backward accumulates duplicate-token contributions in a different order.
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
