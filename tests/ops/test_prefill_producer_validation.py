"""Fused checks agree with the canonical invariant on actual stored values."""

import pytest
import torch
from fla.ops.ark.log_state_recurrence.chunk_fwd import chunk_log_state_fwd_kernel_h
from fla.ops.ark.log_state_recurrence.chunk_summary import chunk_log_state_fwd_kernel_summary


def canonical(log, mean=None):
    valid = ((log == log) & (log != float("inf"))).all()
    if mean is not None:
        valid &= ((log[..., None] != -float("inf")) | (mean == 0)).all()
    return bool(valid)


@pytest.mark.parametrize(
    "log_value,mean_value",
    [
        (0.0, 0.0),
        (-float("inf"), 0.0),
        (-float("inf"), 1.0),
        (float("inf"), 0.0),
        (float("nan"), 0.0),
        (0.0, float("nan")),
        (-float("inf"), float("nan")),
        (-3e38, 3e38),
        (3e38, -3e38),
    ],
)
def test_scan_checks_local_boundary_and_final(log_value, mean_value):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    b, chunks, h, d, v = 1, 3, 2, 3, 5
    local_mean = torch.randn(b, chunks, h, d, v, device="cuda")
    local_log = torch.randn(b, chunks, h, d, device="cuda")
    local_log[0, 1, 1, 2] = log_value
    local_mean[0, 1, 1, 2, -1] = mean_value
    decay = torch.tensor([0.0, -float("inf"), -1.0] * h, device="cuda").reshape(
        b, chunks, h
    )
    boundary_mean = torch.empty_like(local_mean)
    boundary_log = torch.empty_like(local_log)
    final_mean = torch.empty(b, h, d, v, device="cuda")
    final_log = torch.empty(b, h, d, device="cuda")
    flag = torch.ones((), device="cuda", dtype=torch.int32)
    chunk_log_state_fwd_kernel_h[(d, 1, b * h)](
        local_mean,
        local_log,
        decay,
        boundary_mean,
        boundary_log,
        final_mean,
        final_log,
        flag,
        chunks * 64,
        H=h,
        D=d,
        V=v,
        BT=64,
        BV=128,
        num_warps=4,
    )
    expected = (
        canonical(local_log, local_mean)
        and canonical(boundary_log, boundary_mean)
        and canonical(final_log, final_mean)
    )
    assert bool(flag.item()) == expected


@pytest.mark.parametrize(
    "which,bad,message",
    [(0, float("inf"), "log features"), (1, float("nan"), "log features"),
     (2, float("inf"), "value must be finite"),
     (3, 1.0, "raw_gate"), (4, 0.5, "hard binary mask")],
)
def test_shared_input_flags_preserve_errors(monkeypatch, which, bad, message):
    monkeypatch.setenv("DEBUG_MODE", "1")
    from fla.ops.ark.log_state_recurrence.validation import _validate_log_feature_inputs

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    inputs = [torch.zeros(1, 64, 1, 3, device="cuda") for _ in range(3)]
    inputs += [torch.zeros(1, 64, 1, device="cuda") for _ in range(2)]
    inputs[which].flatten()[-1] = bad
    with pytest.raises(ValueError, match=message):
        _validate_log_feature_inputs(*inputs, synchronous=True)
    inputs[which].zero_()
    flag = _validate_log_feature_inputs(*inputs, synchronous=True)
    assert flag.shape == torch.Size([]) and flag.item() == 1


def require_free_gib(size):
    if torch.cuda.mem_get_info()[0] < size * 1024**3:
        pytest.skip(f'requires {size} GiB free GPU memory')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_summary_launch_beyond_65535_chunks(precision_policy):
    require_free_gib(2)
    batch, length, heads, key_dim, value_dim = 65536, 64, 1, 3, 5
    key = torch.zeros(batch, length, heads, key_dim, device='cuda')
    value = torch.ones(batch, length, heads, value_dim, device='cuda')
    route = torch.ones(batch, length, heads, device='cuda', dtype=torch.bool)
    prefix = torch.zeros(batch, length, heads, device='cuda')
    epoch = torch.zeros(batch, length, heads, device='cuda', dtype=torch.int64)
    mean = torch.full((batch, 1, heads, key_dim, value_dim), float('nan'), device='cuda')
    log_mass = torch.full((batch, 1, heads, key_dim), float('nan'), device='cuda')
    chunk_log_state_fwd_kernel_summary[(batch,)](
        key, value, route, epoch, mean, log_mass, length,
        H=heads, D=key_dim, V=value_dim, BT=64, BD=16, BV=128,
        raw_gate=prefix, num_warps=4,
    )
    assert bool((mean == 1).all())
    expected = torch.full_like(log_mass, __import__("math").log(64))
    precision_policy.assert_close(log_mass, expected, kind="log")
    torch.testing.assert_close(log_mass, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("bad_input", [None, 0, 1, 2, 3, 4])
@pytest.mark.parametrize("offset", [0, 1024, 3072])
def test_input_validation_flags_preserve_failures_across_blocks(bad_input, offset):
    from fla.ops.ark.log_state_recurrence.validation import _log_feature_input_flags_kernel

    # Include a partial last block and valid absent log coordinates/resets.
    inputs = [torch.zeros(3073, device="cuda") for _ in range(5)]
    inputs[0][17] = -torch.inf
    inputs[1][17] = -torch.inf
    inputs[3][17] = -torch.inf
    if bad_input is not None:
        inputs[bad_input][offset] = [torch.nan, torch.inf, -torch.inf, 0.25, 0.5][
            bad_input
        ]
    flags = torch.ones(5, device="cuda", dtype=torch.int32)
    _log_feature_input_flags_kernel[(4,)](
        *inputs,
        flags,
        *[x.numel() for x in inputs],
        BLOCK=1024,
        num_warps=4,
    )
    expected = [1] * 5
    if bad_input is not None:
        # q/k share the log-valid flag. Slot four belongs to the later
        # canonical-state check and must remain initialized to one here.
        flag_index = 0 if bad_input <= 1 else bad_input - 1
        expected[flag_index] = 0
    assert flags.tolist() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("bad_input", [None, 0, 1, 2, 3, 4, 5])
def test_gradient_finite_flag_preserves_late_block_failure(bad_input):
    from fla.ops.ark.log_state_recurrence.validation import _all_finite_six_kernel

    inputs = [torch.zeros(3073, device="cuda") for _ in range(6)]
    if bad_input is not None:
        inputs[bad_input][-1] = torch.nan if bad_input % 2 else -torch.inf
    flag = torch.ones((), device="cuda", dtype=torch.int32)
    _all_finite_six_kernel[(4,)](
        *inputs,
        flag,
        *[x.numel() for x in inputs],
        BLOCK=1024,
        num_warps=4,
    )
    assert flag.item() == int(bad_input is None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("failure", [None, "log", "absent-mean"])
def test_canonical_validation_flag_accumulates_failures(failure):
    from tests.ops.ark_prefill_test_utils import (
        _absent_mean_zero_four_kernel,
        _canonical_log_five_kernel,
    )

    logs = [torch.full((3073,), -torch.inf, device="cuda") for _ in range(5)]
    means = [torch.zeros(3073, device="cuda") for _ in range(4)]
    if failure == "log":
        logs[4][-1] = torch.inf
    elif failure == "absent-mean":
        means[3][-1] = 1.0
    flag = torch.ones((), device="cuda", dtype=torch.int32)
    _canonical_log_five_kernel[(4,)](
        *logs,
        flag,
        *[x.numel() for x in logs],
        BLOCK=1024,
        num_warps=4,
    )
    # A later successful check must never clear a previous failure.
    _absent_mean_zero_four_kernel[(4,)](
        *means,
        *logs[:4],
        flag,
        *[x.numel() for x in means],
        V=1,
        BLOCK=1024,
        num_warps=4,
    )
    assert flag.item() == int(failure is None)
