"""Reproducible reductions coverage."""

from pathlib import Path
import os
import subprocess
import sys

import pytest
import torch

from fla.ops.utils.cumsum import chunk_global_cumsum_scalar


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('head_first', [False, True])
@pytest.mark.parametrize('varlen', [False, True])
def test_scalar_cumsum_reference(dtype, reverse, head_first, varlen, precision_policy):
    torch.manual_seed(31)
    x = torch.randn(1 if varlen else 2, 259, 4, device='cuda', dtype=dtype)
    bounds = [0, 1, 128, 259] if varlen else [0, 259]
    cu = torch.tensor(bounds, device='cuda', dtype=torch.int64) if varlen else None
    layout = x.transpose(1, 2).contiguous() if head_first else x
    if varlen and head_first:
        # Packed head-first storage is sequence-major, then head-major within
        # each variable-length sequence, not a transpose of the whole stream.
        layout = torch.cat([x[:, a:b].transpose(1, 2).contiguous().flatten()
                            for a, b in zip(bounds, bounds[1:])]).view(1, 4, 259)
    actual = chunk_global_cumsum_scalar(layout, reverse=reverse, cu_seqlens=cu,
                                         scale=.125, head_first=head_first)
    if varlen and head_first:
        flat = actual.flatten()
        actual = torch.cat([flat[a*4:b*4].view(1, 4, b-a).transpose(1, 2)
                            for a, b in zip(bounds, bounds[1:])], dim=1)
    elif head_first:
        actual = actual.transpose(1, 2)
    expected, baseline = torch.empty_like(x, dtype=torch.float64), torch.empty_like(x, dtype=torch.float32)
    for start, end in zip(bounds, bounds[1:]):
        for out, dt in ((expected, torch.float64), (baseline, torch.float32)):
            piece = x[:, start:end].to(dt)
            summed = piece.flip(1).cumsum(1).flip(1) if reverse else piece.cumsum(1)
            out[:, start:end] = summed * .125
    precision_policy.assert_close(actual.double(), expected, kind='forward', baseline=baseline.double())


@pytest.mark.parametrize('debug', ['0', '1'])
def test_fresh_process_reproducibility(tmp_path, debug):
    root = Path(__file__).resolve().parents[2]
    for attempt in range(3):
        env = dict(os.environ, DEBUG_MODE=debug, TRITON_CACHE_DIR=str(tmp_path / f'cache-{attempt}'))
        subprocess.run([sys.executable, str(Path(__file__).with_name('reproducible_reductions_worker.py')),
                        str(tmp_path / f'out-{attempt}.pt')], env=env, cwd=root, check=True, timeout=900)
    reference = torch.load(tmp_path / 'out-0.pt', weights_only=True)
    for attempt in (1, 2):
        actual = torch.load(tmp_path / f'out-{attempt}.pt', weights_only=True)
        assert actual.keys() == reference.keys()
        for name in reference:
            torch.testing.assert_close(actual[name], reference[name], rtol=0, atol=0, msg=name)


@pytest.mark.parametrize('length', [0, 1, 255, 256, 257, 65537])
def test_decay_cumsum_boundaries(length, precision_policy):
    torch.manual_seed(92)
    x = -torch.rand(2, length, 4, device='cuda')
    actual = chunk_global_cumsum_scalar(x)
    # Decay prefixes are FP32 log-state metadata, with the existing log policy.
    precision_policy.assert_close(actual.double(), x.double().cumsum(1), kind='log')


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('reverse', [False, True])
def test_cumsum_backward_reference(dtype, reverse, precision_policy):
    from fla.ops.utils.cumsum import ChunkGlobalCumsumFunction
    torch.manual_seed(93)
    x = torch.randn(2, 259, 4, device='cuda', dtype=dtype, requires_grad=True)
    output = ChunkGlobalCumsumFunction.apply(x, reverse, None, .125, False, torch.float32)
    dy = torch.randn_like(output)
    actual, = torch.autograd.grad(output, x, dy)
    def reference(dtype):
        g = dy.to(dtype)
        return (g.cumsum(1) if reverse else g.flip(1).cumsum(1).flip(1)) * .125
    precision_policy.assert_close(actual.double(), reference(torch.float64), kind='backward',
                                  baseline=reference(torch.float32).to(x.dtype).double())
