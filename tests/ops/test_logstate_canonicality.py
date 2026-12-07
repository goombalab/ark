"""Canonical log-state predicates across numerical extremes, layouts, and empty states."""
import pytest
import torch
from fla.ops.ark.cache_update import log_state_is_canonical


def reference(mean, logs):
    return bool(torch.isfinite(mean).all()
                & (torch.isfinite(logs) | torch.isneginf(logs)).all()
                & torch.where(torch.isneginf(logs)[..., None], mean == 0,
                              torch.ones_like(mean, dtype=torch.bool)).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(1, 1, 1, 1), (2, 3, 17, 33), (1, 4, 128, 128)])
def test_fused_canonical_predicate_repeated_calls_and_extremes(dtype, shape):
    mean = torch.randn(shape, device="cuda", dtype=dtype)
    logs = torch.randn(shape[:-1], device="cuda", dtype=dtype)
    assert log_state_is_canonical(mean, logs)
    # The last element exercises the partial tile; earlier lanes stay finite.
    for log_value in [0., -float("inf"), float("inf"), float("nan")]:
        logs.flatten()[-1] = log_value
        for mean_value in [0., 1., float("inf"), -float("inf"), float("nan")]:
            mean[..., -1, :] = mean_value
            assert log_state_is_canonical(mean, logs) == reference(mean, logs)
    mean.zero_(); logs.fill_(-float("inf"))
    assert log_state_is_canonical(mean, logs)


@pytest.mark.parametrize("shape", [(1, 2, 3, 5), (1, 2, 0, 5), (1, 2, 3, 0)])
def test_logstate_canonicality_matches_reference_for_cpu_and_empty_inputs(shape, state_dtype):
    mean = torch.zeros(shape, dtype=state_dtype)
    logs = torch.full(shape[:-1], -float("inf"), dtype=state_dtype)
    assert log_state_is_canonical(mean, logs) == reference(mean, logs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_logstate_canonicality_validates_noncontiguous_inputs(state_dtype):
    mean = torch.zeros((1, 2, 3, 10), device="cuda", dtype=state_dtype)[..., ::2]
    logs = torch.full((1, 2, 6), -float("inf"), device="cuda", dtype=state_dtype)[..., ::2]
    assert log_state_is_canonical(mean, logs)
    mean[0, 1, 2, -1] = 1
    assert not log_state_is_canonical(mean, logs)
