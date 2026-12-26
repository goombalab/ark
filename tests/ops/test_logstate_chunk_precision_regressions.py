"""Precision regressions for the current Ark chunked log-state prefill.

These tests replace checks that targeted retired FP64-boundary kernels formerly
colocated with the raw num/den implementation.  They exercise the live
log-feature core and public Ark prefill API against the independent
token-by-token FP64 reference.
"""

from __future__ import annotations

import math

import pytest
import torch

from tests.ops.ark_log_feature_reference import (
    normalized_log_feature_gla_reference,
)
from fla.ops.ark.log_state_recurrence.chunk import (normalized_ark_log_feature_prefill)
from fla.ops.ark.log_state_recurrence.chunk_fwd import (chunk_log_state_gla_fwd)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Ark log-state prefill requires CUDA"
)


def _fp64_reference(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    *,
    scale: float,
):
    """Run the independent recurrence on exact stored values, on CPU."""

    return normalized_log_feature_gla_reference(
        q_log.detach().cpu().double(),
        k_log.detach().cpu().double(),
        value.detach().cpu().double(),
        raw_gate.detach().cpu().double(),
        route.detach().cpu(),
        scale=float(scale),
    )


def _absent_packed_attention(
    *,
    batch: int,
    tokens: int,
    heads: int,
    value_dim: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.zeros(
        (batch, tokens, heads, value_dim), device="cuda", dtype=dtype
    )
    log_mass = torch.full(
        (batch, tokens, heads),
        -torch.inf,
        device="cuda",
        dtype=torch.float32,
    )
    return mean, log_mass


def _assert_log_close(
    precision_policy,
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float,
) -> None:
    actual64 = actual.detach().cpu().double()
    expected64 = expected.detach().cpu().double()
    precision_policy.assert_close(actual64, expected64, kind="log")
    assert torch.equal(torch.isfinite(actual64), torch.isfinite(expected64))
    present = torch.isfinite(expected64)
    torch.testing.assert_close(
        actual64[present], expected64[present], rtol=0.0, atol=atol
    )


@pytest.mark.parametrize("storage_dtype", [torch.bfloat16, torch.float32])
def test_logstate_prefill_bf16_fp32_outputs_and_state_match_fp64(precision_policy,
    storage_dtype: torch.dtype,
) -> None:
    """Supported BF16/FP32 output and canonical FP32 state track exact FP64."""

    generator = torch.Generator().manual_seed(20260806)
    B, T, HS, HQ, D, V = 1, 128, 2, 4, 32, 32
    scale = D**-0.5
    q_log = (
        -2.0
        + 1.25
        * torch.randn((B, T, HQ, D), generator=generator, dtype=torch.float32)
    ).to(storage_dtype)
    k_log = (
        -2.0
        + 1.25
        * torch.randn((B, T, HS, D), generator=generator, dtype=torch.float32)
    ).to(storage_dtype)
    value = torch.randn(
        (B, T, HS, V), generator=generator, dtype=torch.float32
    ).to(storage_dtype)
    raw_gate = -0.04 * torch.rand(
        (B, T, HS), generator=generator, dtype=torch.float32
    )
    raw_gate[:, 0] = 0.0
    token = torch.arange(T).reshape(1, T, 1)
    head = torch.arange(HS).reshape(1, 1, HS)
    route = ((token + 2 * head) % 3 != 0)
    route[:, 0] = True
    route[:, 63:65] = True

    reference = _fp64_reference(
        q_log, k_log, value, raw_gate, route, scale=scale
    )
    q_log = q_log.cuda()
    k_log = k_log.cuda()
    value = value.cuda()
    raw_gate = raw_gate.cuda()
    route = route.cuda()
    attention_mean, attention_log = _absent_packed_attention(
        batch=B,
        tokens=T,
        heads=HQ,
        value_dim=V,
        dtype=storage_dtype,
    )
    output, final_state = normalized_ark_log_feature_prefill(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=scale,
        output_final_state=True,
    )

    from tests.ark_low_precision_baseline import eager_log_feature_prefill
    low = eager_log_feature_prefill(q_log, k_log, value, raw_gate, route, attention_mean, attention_log, scale=scale)
    precision_policy.assert_close(output.cpu().double(), reference.mean, baseline=low.cpu(), kind="forward")
    assert output.dtype == storage_dtype
    assert final_state.mean.dtype == torch.float32
    assert final_state.log_mass.dtype == torch.float32
    assert torch.isfinite(output).all()
    assert torch.isfinite(final_state.mean).all()
    assert torch.isfinite(final_state.log_mass).all()
    output_atol = 1.5e-2 if storage_dtype == torch.bfloat16 else 2.0e-5
    output_rtol = 2.0e-2 if storage_dtype == torch.bfloat16 else 2.0e-5
    torch.testing.assert_close(
        output.detach().cpu().double(),
        reference.mean,
        rtol=output_rtol,
        atol=output_atol,
    )
    precision_policy.assert_close(final_state.mean.detach().cpu().double(), reference.final_state.mean, kind="state")
    torch.testing.assert_close(
        final_state.mean.detach().cpu().double(),
        reference.final_state.mean,
        rtol=4.0e-4,
        atol=4.0e-4,
    )
    _assert_log_close(precision_policy,
        final_state.log_mass,
        reference.final_state.log_mass,
        atol=8.0e-5,
    )


def test_deep_empty_chunks_preserve_subnormal_log_history(precision_policy) -> None:
    """Eight empty chunks cannot erase a live FP32-subnormal source."""

    B, T, H, D, V = 1, 512, 1, 4, 4
    subnormal = torch.tensor(2.0**-140, dtype=torch.float32)
    assert 0.0 < subnormal < torch.finfo(torch.float32).tiny
    source_log = float(torch.log(subnormal).item())
    source_value = torch.tensor([1.5, -2.0, 0.25, 4.0], dtype=torch.bfloat16)
    q_log = torch.zeros((B, T, H, D), dtype=torch.float32)
    k_log = torch.full_like(q_log, -torch.inf)
    k_log[:, 0, :, :2] = source_log
    value = source_value.reshape(1, 1, 1, V).expand(B, T, H, V).contiguous()
    raw_gate = torch.full((B, T, H), -4.0, dtype=torch.float32)
    raw_gate[:, 0] = 0.0
    route = torch.zeros((B, T, H), dtype=torch.bool)
    route[:, 0] = True
    reference = _fp64_reference(
        q_log, k_log, value, raw_gate, route, scale=1.0
    )

    q_log = q_log.cuda()
    k_log = k_log.cuda()
    value = value.cuda().requires_grad_(True)
    raw_gate = raw_gate.cuda()
    route = route.cuda()
    result = chunk_log_state_gla_fwd(
        q_log, k_log, value, raw_gate, route, scale=1.0
    )
    linear_mean = result.linear_mean
    linear_log = result.linear_log
    internal_state = result.final_state
    auxiliaries = result.auxiliaries
    attention_mean, attention_log = _absent_packed_attention(
        batch=B,
        tokens=T,
        heads=H,
        value_dim=V,
        dtype=value.dtype,
    )
    public_output, public_state = normalized_ark_log_feature_prefill(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=1.0,
        output_final_state=True,
    )
    boundary_mean, boundary_log, local_mean, local_log = auxiliaries[:4]

    assert torch.isneginf(local_log[:, 1:]).all()
    assert torch.count_nonzero(local_mean[:, 1:]) == 0
    assert torch.isfinite(boundary_log[:, 1:, ..., :2]).all()
    assert torch.isneginf(boundary_log[..., 2:]).all()
    assert torch.count_nonzero(boundary_mean[..., 2:, :]) == 0
    assert torch.isfinite(internal_state.log_mass[..., :2]).all()
    assert bool((internal_state.log_mass[..., :2] < -2000.0).all())
    assert torch.isneginf(internal_state.log_mass[..., 2:]).all()
    assert torch.count_nonzero(internal_state.mean[..., 2:, :]) == 0
    assert torch.isfinite(linear_log).all()
    assert bool((linear_log[:, -1] < -2000.0).all())
    precision_policy.assert_close(linear_mean.detach().cpu().double(), reference.mean, kind="state")
    torch.testing.assert_close(
        linear_mean.detach().cpu().double(),
        reference.mean,
        rtol=2.0e-5,
        atol=2.0e-5,
    )
    _assert_log_close(precision_policy, linear_log, reference.log_mass, atol=5.0e-4)
    precision_policy.assert_close(internal_state.mean.detach().cpu().double(), reference.final_state.mean, kind="state")
    torch.testing.assert_close(
        internal_state.mean.detach().cpu().double(),
        reference.final_state.mean,
        rtol=2.0e-5,
        atol=2.0e-5,
    )
    _assert_log_close(precision_policy,
        internal_state.log_mass,
        reference.final_state.log_mass,
        atol=5.0e-4,
    )
    torch.testing.assert_close(
        public_output,
        linear_mean.to(public_output.dtype),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        public_state.mean, internal_state.mean, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        public_state.log_mass,
        internal_state.log_mass,
        rtol=0.0,
        atol=0.0,
    )
    public_output[0, -1, 0, 0].backward()
    assert value.grad is not None
    assert value.grad[0, 0, 0, 0].item() == 1.0
    assert torch.count_nonzero(value.grad).item() == 1


def test_chunk_two_history_only_row_keeps_extreme_finite_log_mass(precision_policy) -> None:
    """Chunk two begins from history even when its first source row is empty."""

    B, T, H, D, V = 1, 128, 1, 4, 4
    scale = 0.25
    source = torch.tensor(2.0**-80, dtype=torch.float32)
    assert source >= torch.finfo(torch.float32).tiny
    source_log = float(torch.log(source).item())
    source_value = torch.tensor([1.5, -2.0, 0.25, 4.0], dtype=torch.bfloat16)
    q_log = torch.zeros((B, T, H, D), dtype=torch.float32)
    k_log = torch.full_like(q_log, -torch.inf)
    k_log[:, 0, :, 0] = source_log
    value = source_value.reshape(1, 1, 1, V).expand(B, T, H, V).contiguous()
    raw_gate = torch.full((B, T, H), -20.0, dtype=torch.float32)
    raw_gate[:, 0] = 0.0
    route = torch.zeros((B, T, H), dtype=torch.bool)
    route[:, 0] = True
    reference = _fp64_reference(
        q_log, k_log, value, raw_gate, route, scale=scale
    )

    q_log = q_log.cuda()
    k_log = k_log.cuda()
    value = value.cuda().requires_grad_(True)
    raw_gate = raw_gate.cuda()
    route = route.cuda()
    result = chunk_log_state_gla_fwd(
        q_log, k_log, value, raw_gate, route, scale=scale
    )
    linear_mean = result.linear_mean
    linear_log = result.linear_log
    internal_state = result.final_state
    auxiliaries = result.auxiliaries
    attention_mean, attention_log = _absent_packed_attention(
        batch=B,
        tokens=T,
        heads=H,
        value_dim=V,
        dtype=value.dtype,
    )
    public_output, public_state = normalized_ark_log_feature_prefill(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=scale,
        output_final_state=True,
    )
    boundary_mean, boundary_log, local_mean, local_log = auxiliaries[:4]
    token = 64
    chunk_size = T // local_mean.shape[1]
    boundary_index = token // chunk_size

    assert not bool(route[0, token, 0])
    assert torch.isneginf(k_log[0, token]).all()
    assert torch.isneginf(local_log[0, boundary_index]).all()
    assert torch.count_nonzero(local_mean[0, boundary_index]) == 0
    assert torch.isfinite(boundary_log[0, boundary_index, 0, 0])
    assert torch.isfinite(linear_log[0, token, 0])
    assert linear_log[0, token, 0] < -1200.0
    expected_boundary_log = source_log - 20.0 * 63
    expected_token_log = source_log - 20.0 * 64 + math.log(scale)
    precision_policy.assert_close(boundary_log[0, boundary_index, 0, 0].double(), torch.tensor(expected_boundary_log, device='cuda', dtype=torch.float64), kind="log")
    torch.testing.assert_close(
        boundary_log[0, boundary_index, 0, 0].double(),
        torch.tensor(expected_boundary_log, device="cuda", dtype=torch.float64),
        rtol=0.0,
        atol=2.0e-4,
    )
    precision_policy.assert_close(linear_log[0, token, 0].double(), torch.tensor(expected_token_log, device='cuda', dtype=torch.float64), kind="log")
    torch.testing.assert_close(
        linear_log[0, token, 0].double(),
        torch.tensor(expected_token_log, device="cuda", dtype=torch.float64),
        rtol=0.0,
        atol=2.0e-4,
    )
    _assert_log_close(precision_policy, linear_log, reference.log_mass, atol=5.0e-4)
    torch.testing.assert_close(
        linear_mean[0, token],
        source_value.cuda().to(linear_mean.dtype).reshape(1, V),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        public_output[0, token],
        source_value.cuda().reshape(1, V),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        public_output.detach().cpu().double(),
        reference.mean,
        rtol=0.0,
        atol=0.0,
    )
    _assert_log_close(precision_policy,
        internal_state.log_mass,
        reference.final_state.log_mass,
        atol=5.0e-4,
    )
    torch.testing.assert_close(
        public_state.mean, internal_state.mean, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        public_state.log_mass,
        internal_state.log_mass,
        rtol=0.0,
        atol=0.0,
    )
    public_output[0, token, 0, 0].backward()
    assert value.grad is not None
    assert value.grad[0, 0, 0, 0].item() == 1.0
    assert torch.count_nonzero(value.grad).item() == 1


def test_task_shape_chunk_state_and_output_match_analytic_fp64(precision_policy) -> None:
    for log_dtype in (torch.float32, torch.bfloat16):
        _check_task_shape(precision_policy, log_dtype)


def _check_task_shape(precision_policy, log_dtype):
    """The live 8K/D128/V128 GQA path retains H/O numerical coverage.

    The retired kernel test depended on a private capture and mixed numerical,
    timing, and register assertions.  This replacement is not opt-in or
    performance-gated; on CUDA it checks the current chunk state and output
    against a closed-form FP64 prefix mean/log-mass oracle at the same
    production geometry.
    """

    B, T, HS, HQ, D, V = 1, 8192, 4, 32, 128, 128
    group = HQ // HS
    scale = D**-0.5
    q_log = torch.zeros((B, T, HQ, D), device="cuda", dtype=log_dtype)
    k_log = torch.zeros((B, T, HS, D), device="cuda", dtype=log_dtype)
    token = torch.arange(T, device="cuda", dtype=torch.float32)
    head = torch.arange(HS, device="cuda", dtype=torch.float32)
    lane = torch.arange(V, device="cuda", dtype=torch.float32)
    value = (
        ((token % 31.0) - 15.0)[None, :, None, None] / 16.0
        + head[None, None, :, None] / 8.0
        + ((lane % 13.0) - 6.0)[None, None, None, :] / 32.0
    ).to(torch.bfloat16)
    raw_gate = torch.zeros((B, T, HS), device="cuda", dtype=torch.float32)
    route = torch.ones((B, T, HS), device="cuda", dtype=torch.bool)

    result = chunk_log_state_gla_fwd(
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        scale=scale,
    )
    output_mean = result.linear_mean
    output_log = result.linear_log
    final_state = result.final_state
    auxiliaries = result.auxiliaries
    boundary_mean, boundary_log, local_mean, local_log = auxiliaries[:4]
    assert output_mean.shape == (B, T, HQ, V)
    chunks = boundary_mean.shape[1]
    assert T % chunks == 0
    chunk_size = T // chunks
    assert boundary_mean.shape == (B, chunks, HS, D, V)

    value64 = value.detach().cpu().double()
    prefix_mean64 = torch.cumsum(value64, dim=1) / torch.arange(
        1, T + 1, dtype=torch.float64
    ).reshape(1, T, 1, 1)
    sample_tokens = torch.tensor(
        [0, 1, 31, 63, 64, 127, 1023, 4095, T - 1],
        dtype=torch.long,
    )
    expected_output = prefix_mean64[:, sample_tokens].repeat_interleave(
        group, dim=2
    )
    # With uniform mass the eager result is a prefix mean, rounded on output.
    prefix32 = value.float().cumsum(1) / torch.arange(
        1, T + 1, device=value.device, dtype=torch.float32
    ).view(1, T, 1, 1)
    low = prefix32[:, sample_tokens.cuda()].repeat_interleave(group, dim=2).to(value.dtype)
    precision_policy.assert_close(output_mean[:, sample_tokens.cuda()].detach().cpu().double(),
                                  expected_output, baseline=low.cpu().double(), kind="forward")
    torch.testing.assert_close(
        output_mean[:, sample_tokens.cuda()].detach().cpu().double(),
        expected_output,
        rtol=2.0e-3,
        atol=3.0e-3,
    )
    expected_output_log = torch.log(
        (sample_tokens.double() + 1.0) * D * scale
    ).reshape(1, -1, 1).expand(B, -1, HQ)
    precision_policy.assert_close(output_log[:, sample_tokens.cuda()].detach().cpu().double(), expected_output_log, kind="log")
    torch.testing.assert_close(
        output_log[:, sample_tokens.cuda()].detach().cpu().double(),
        expected_output_log,
        rtol=0.0,
        atol=8.0e-5,
    )

    feature_samples = torch.tensor([0, D // 2, D - 1], dtype=torch.long)
    local_expected = value64.reshape(B, chunks, chunk_size, HS, V).mean(dim=2)
    precision_policy.assert_close(local_mean[..., feature_samples.cuda(), :].detach().cpu().double(), local_expected[..., None, :].expand(-1, -1, -1, 3, -1), kind="state")
    torch.testing.assert_close(
        local_mean[..., feature_samples.cuda(), :].detach().cpu().double(),
        local_expected[..., None, :].expand(-1, -1, -1, 3, -1),
        rtol=4.0e-4,
        atol=4.0e-4,
    )
    precision_policy.assert_close(local_log[..., feature_samples.cuda()].detach().cpu().double(), torch.full((B, chunks, HS, 3), math.log(float(chunk_size)), dtype=torch.float64), kind="log")
    torch.testing.assert_close(
        local_log[..., feature_samples.cuda()].detach().cpu().double(),
        torch.full((B, chunks, HS, 3), math.log(float(chunk_size)), dtype=torch.float64),
        rtol=0.0,
        atol=3.0e-5,
    )

    boundary_expected = torch.zeros((B, chunks, HS, V), dtype=torch.float64)
    boundary_expected[:, 1:] = prefix_mean64[:, chunk_size - 1:-1:chunk_size]
    precision_policy.assert_close(boundary_mean[..., feature_samples.cuda(), :].detach().cpu().double(), boundary_expected[..., None, :].expand(-1, -1, -1, 3, -1), kind="state")
    torch.testing.assert_close(
        boundary_mean[..., feature_samples.cuda(), :].detach().cpu().double(),
        boundary_expected[..., None, :].expand(-1, -1, -1, 3, -1),
        rtol=4.0e-4,
        atol=4.0e-4,
    )
    assert torch.isneginf(boundary_log[:, 0]).all()
    expected_boundary_log = torch.log(
        torch.arange(1, chunks, dtype=torch.float64) * chunk_size
    ).reshape(1, chunks - 1, 1, 1).expand(B, -1, HS, 3)
    precision_policy.assert_close(boundary_log[:, 1:, :, feature_samples.cuda()].detach().cpu().double(), expected_boundary_log, kind="log")
    torch.testing.assert_close(
        boundary_log[:, 1:, :, feature_samples.cuda()]
        .detach()
        .cpu()
        .double(),
        expected_boundary_log,
        rtol=0.0,
        atol=8.0e-5,
    )
    precision_policy.assert_close(final_state.mean[..., feature_samples.cuda(), :].detach().cpu().double(), prefix_mean64[:, -1, :, None, :].expand(-1, -1, 3, -1), kind="state")
    torch.testing.assert_close(
        final_state.mean[..., feature_samples.cuda(), :]
        .detach()
        .cpu()
        .double(),
        prefix_mean64[:, -1, :, None, :].expand(-1, -1, 3, -1),
        rtol=4.0e-4,
        atol=4.0e-4,
    )
    precision_policy.assert_close(final_state.log_mass[..., feature_samples.cuda()].detach().cpu().double(), torch.full((B, HS, 3), math.log(float(T)), dtype=torch.float64), kind="log")
    torch.testing.assert_close(
        final_state.log_mass[..., feature_samples.cuda()]
        .detach()
        .cpu()
        .double(),
        torch.full((B, HS, 3), math.log(float(T)), dtype=torch.float64),
        rtol=0.0,
        atol=8.0e-5,
    )


@pytest.mark.parametrize("future", [16, 63])
def test_bf16_readout_scale_is_causal(future, precision_policy):
    """A later large value cannot erase the only visible BF16 contribution."""
    q = torch.zeros((1, 64, 1, 64), device="cuda", dtype=torch.bfloat16)
    gate = torch.zeros(q.shape[:-1], device=q.device)
    route = torch.ones_like(gate, dtype=torch.bool)
    value = torch.zeros_like(q)
    value[:, 0] = 1e-30

    def readout():
        return normalized_ark_log_feature_prefill(
            q, q, value, gate, route, q, torch.full_like(gate, -torch.inf), scale=1.,
        )

    before = readout()
    value[:, future] = 1e38
    after = readout()
    torch.testing.assert_close(after[:, :future], before[:, :future], rtol=0, atol=0)
    torch.testing.assert_close(after[:, 0], value[:, 0], rtol=0, atol=0)
    assert torch.equal(after[:, 0], value[:, 0])
