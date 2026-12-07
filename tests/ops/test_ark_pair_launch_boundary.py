"""Independent-reference coverage around the D128 backward launch boundary."""

import pytest
import torch

from tests.ops.test_ark_matrix_training import run_case


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


# Accuracy tests must use the precision_policy fixture selected by --precision.
# Validate multiple policies with separate pytest runs, not loops or parameters.
@pytest.mark.parametrize(
    "T,mode",
    [
        (959, "normal"),
        (961, "reset"),
        (1025, "extreme"),
        (1025, "absent"),
        (1025, "empty"),
        (1025, "constant"),
    ],
)
@pytest.mark.parametrize("value_dtype", [torch.bfloat16, torch.float32])
def test_pair_launch_boundary(T, mode, value_dtype, precision_policy):
    # Inputs are padded to a multiple of 64: 959 remains below the 1024-token
    # dispatch boundary, while 961 enters it. Check all six input gradients.
    run_case(T, 2, 1, 128, 128, mode, precision_policy, value_dtype=value_dtype)
