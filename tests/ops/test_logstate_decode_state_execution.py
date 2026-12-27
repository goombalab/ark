"""Log-state decode state execution, reuse, and scheduling boundaries."""

from contextlib import nullcontext

import pytest
import torch
from tests.ops.ark_decode_test_helpers import _check_reuse_oracle
from tests.ops.ark_decode_test_helpers import check_actual_policy


@pytest.mark.parametrize('shape', [
    # Shared-update dispatch boundary for both measured model head widths.
    (31, 20, 128, 128), (32, 20, 128, 128), (33, 20, 128, 128),
    (31, 16, 64, 64), (32, 16, 64, 64), (33, 16, 64, 64),
    (103, 20, 128, 128), (104, 20, 128, 128),
    (127, 20, 128, 128), (128, 20, 128, 128), (129, 20, 129, 129),
    (128, 16, 65, 65), (128, 20, 63, 64), (128, 20, 64, 63),
    (128, 20, 64, 64),
])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('strided',[False,True])
@pytest.mark.parametrize('scan_only',[False,True])
def test_decode_reuse_boundary(shape,dtype,strided,scan_only, state_dtype, precision_policy):
    _check_reuse_oracle(*shape,strided,'1+elu',dtype,129,scan_only, state_dtype=state_dtype, precision_policy=precision_policy)


@pytest.mark.parametrize('batch', [31, 32, 33])
@pytest.mark.parametrize('heads,width', [(20, 128), (16, 64)])
@pytest.mark.parametrize('strided', [False, True])
def test_decode_shared_update_half_boundary(batch, heads, width, strided, state_dtype, precision_policy):
    _check_reuse_oracle(
        batch, heads, width, width, strided, '1+elu', torch.float16, 5, False, state_dtype=state_dtype, precision_policy=precision_policy,
    )


@pytest.mark.parametrize("key_dim", [1, 127, 128, 129, 255, 256, 257])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_log_transition_tile_boundary(key_dim, dtype, precision_policy, monkeypatch, state_dtype):
    # Partial value/query tiles and NaN-filled destination buffers exercise
    # every required write as well as the FP64 state/output reference.
    check_actual_policy("common", (1, 4, key_dim, 33), dtype, precision_policy, monkeypatch, state_dtype=state_dtype)


BOUNDARY_SHAPES = sorted(set(
    [(b, 16, 64, 64) for b in (31, 32, 33, 191, 192, 193)]
    + [(b, 20, 128, 128) for b in (15, 16, 17, 79, 80, 81)]
    + [(8, 16, k, 64) for k in (31, 32, 33, 63, 64, 65, 127, 128, 129)]
    + [(8, 16, 64, v) for v in (63, 64, 65, 127, 128, 129)]
    + [(160, 16, k, 64) for k in (63, 64, 65)]
    + [(64, h, k, v) for h in (16, 20, 24, 28, 32)
       for k, v in ((32, 64), (64, 64), (64, 128), (65, 65))]
    + [(192, 32, 65, 65), (160, 16, 128, 64), (160, 20, 64, 64)]
    + [(8, h, 64, 64) for h in (32, 36)]
))


POLICY_CASES = [
    pytest.param(shape, dtype, inference, id=f"{shape}-{dtype}-inference{inference}")
    for inference, shapes, dtypes in (
        (True, [
            (1, 16, 64, 64), (8, 16, 64, 64), (8, 20, 128, 128),
            (32, 20, 128, 128), (64, 20, 128, 128), (64, 20, 129, 128),
            (1, 4, 17, 19), (7, 16, 63, 65), (16, 16, 64, 64),
            (1, 4, 1, 1), (1, 68, 17, 129), (1, 4, 257, 257),
        ], (torch.bfloat16, torch.float32)),
        (False, BOUNDARY_SHAPES, (torch.float16, torch.bfloat16, torch.float32)),
    )
    for shape in shapes
    for dtype in dtypes
]


@pytest.mark.parametrize("shape,dtype,inference", POLICY_CASES)
def test_logstate_decode_state_updates_match_oracle_across_schedules(shape, dtype, inference, precision_policy, monkeypatch, state_dtype):
    # Preserve each original context. Both use the FP64 oracle and NaN-filled
    # destinations, including every shape shared by the two old matrices.
    context = torch.inference_mode() if inference else nullcontext()
    with context:
        check_actual_policy("common", shape, dtype, precision_policy, monkeypatch, state_dtype)


@pytest.mark.parametrize('batch,heads,key_dim,value_dim', [(127,16,64,64),(128,16,64,64),(129,16,65,65),(128,12,64,64),(128,20,64,64),(128,20,63,64),(128,20,64,63)])
@pytest.mark.parametrize('strided', [False, True])
@pytest.mark.parametrize('feature_map', ['exp','1+elu','relu'])
@pytest.mark.parametrize('dtype', [torch.float32,torch.bfloat16])
def test_state_staging_boundary_oracle(
    batch, heads, key_dim, value_dim, strided, feature_map, dtype,
    state_dtype, precision_policy):
    _check_reuse_oracle(
        batch, heads, key_dim, value_dim, strided, feature_map, dtype,
        history=5, scan_only=False, state_dtype=state_dtype, precision_policy=precision_policy,
    )
