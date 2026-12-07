"""Regression for upstream #733: chunk-state offsets beyond signed int32."""
import os

import pytest
import torch
import triton

from fla.ops.gla.chunk import chunk_gla_fwd_kernel_o


@pytest.mark.skipif(os.getenv('FLA_TEST_LARGE_OFFSETS') != '1', reason='Requires approximately 25 GB of GPU memory')
@pytest.mark.parametrize('bk', [32, 64])
@pytest.mark.parametrize('bv', [64, 128])
@pytest.mark.parametrize('warps', [2, 4, 8])
def test_gla_large_state_offsets(bk, bv, warps):
    # The state history has 2,684,354,560 elements. Q/V still fit int32.
    b, t, h, k, v, bt = 8, 65536, 20, 128, 128, 64
    q = torch.ones((b, t, h, k), device='cuda', dtype=torch.bfloat16)
    values = torch.zeros_like(q)
    gates = torch.zeros_like(q, dtype=torch.float32)
    state = torch.full((b, t // bt, h, k, v), 2., device='cuda', dtype=torch.bfloat16)
    attention = torch.zeros((b, t, h, bt), device='cuda', dtype=torch.float32)
    output = torch.full_like(values, float('nan'))
    kernel = chunk_gla_fwd_kernel_o
    while not isinstance(kernel, triton.runtime.jit.JITFunction):
        kernel = kernel.fn
    kernel[(triton.cdiv(v, bv), t // bt, b * h)](
        q, values, gates, state, output, attention, None, None, 1., t,
        H=h, K=k, V=v, BT=bt, BK=bk, BV=bv, IS_VARLEN=False, num_warps=warps,
    )
    # Independent exact oracle: sum_k 1 * 2 = 256, no local V contribution.
    assert bool((output == 256).all()), 'Incorrect or unwritten output at a large state offset'
