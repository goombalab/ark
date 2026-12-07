"""Public Ark prefill forward precision coverage."""

# Accuracy tests must use the precision_policy fixture selected by --precision.
# Validate multiple policies with separate pytest runs, not loops or parameters.
import pytest
import torch
from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill
from tests.ops.ark_prefill_test_utils import _check_prefill_against_independent_oracle


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "sequence,coordinates,geometry",
    [
        (64, "ordinary", (8, 16, 4, 64, 64)),
        (1024, "ordinary", (1, 16, 4, 64, 64)),
        (1024, "ordinary", (8, 16, 4, 64, 64)),
        (64, "ordinary", (1, 16, 4, 128, 128)),
        (128, "ordinary", (1, 16, 4, 128, 128)),
        (64, "ordinary", (8, 16, 4, 128, 128)),
        (70, "extreme-log", (1, 4, 2, 16, 16)),
        (65, "ordinary", (1, 4, 2, 33, 17)),
    ],
)
@torch.inference_mode()
def test_prefill_forward(
    monkeypatch, precision_policy, sequence, coordinates, geometry
):
    monkeypatch.setenv("ARK_EXPERIMENTAL_MATRIX_PREFILL", "1")
    _check_prefill_against_independent_oracle(
        normalized_ark_log_feature_prefill,
        precision_policy,
        sequence,
        coordinates,
        geometry,
        check_backward=False,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["resets", "empty", "strong-decay"])
@pytest.mark.parametrize("coordinates", ["ordinary", "extreme-log"])
@torch.inference_mode()
def test_direct_normalization_edges(monkeypatch, precision_policy, mode, coordinates):
    monkeypatch.setenv("ARK_EXPERIMENTAL_MATRIX_PREFILL", "1")
    _check_prefill_against_independent_oracle(
        normalized_ark_log_feature_prefill,
        precision_policy,
        129,
        coordinates,
        (1, 4, 2, 33, 17),
        check_backward=False,
        mode=mode,
    )
