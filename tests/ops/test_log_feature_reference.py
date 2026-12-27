"""FP64 reference self-checks and CUDA recurrent-prefill conformance tests.

Keep log-feature reference coverage here, including the former oracle tests;
"oracle" and "reference" refer to the same independent FP64 implementation.
"""

from __future__ import annotations

import math

import pytest
import torch

from fla.modules.activations import one_plus_elu_log_feature
from fla.ops.ark.log_state_recurrence.chunk_fwd import chunk_log_state_gla_fwd
from tests.precision_policy import PrecisionPolicy
from tests.ark_low_precision_baseline import low_precision_log_feature_reference
from tests.ops.ark_log_feature_reference import (
    decay_log_barycenter,
    merge_log_barycenters,
    normalized_log_feature_gla_reference,
)
from fla.ops.ark.state import LogArkState


def _dense_log_feature_reference(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent quadratic FP64 reference for finite incremental decays."""

    q = q_log.double()
    k = k_log.double()
    v = value.double()
    gate = raw_gate.double()
    B, T, HQ, D = q.shape
    HS = k.shape[2]
    G = HQ // HS
    q_grouped = q.reshape(B, T, HS, G, D)
    k_by_head = k.permute(0, 2, 1, 3)
    pair_log = torch.logsumexp(
        q_grouped[:, :, :, :, None, :]
        + k_by_head[:, None, :, None, :, :],
        dim=-1,
    )

    global_gate = torch.cumsum(gate, dim=1)
    target_gate = global_gate[:, :, :, None, None]
    source_gate = global_gate.permute(0, 2, 1)[:, None, :, None, :]
    token = torch.arange(T)
    causal = token[:, None] >= token[None, :]
    present = torch.broadcast_to(
        causal[None, :, None, None, :]
        & route.permute(0, 2, 1)[:, None, :, None, :],
        pair_log.shape,
    )
    log_weight = pair_log + target_gate - source_gate + math.log(float(scale))
    safe_log_weight = torch.where(
        present,
        log_weight,
        torch.zeros_like(log_weight),
    )
    row_present = present.any(dim=-1)
    maximum = torch.max(
        torch.where(
            present,
            safe_log_weight,
            torch.full_like(safe_log_weight, -torch.inf),
        ),
        dim=-1,
    ).values
    safe_maximum = torch.where(
        row_present,
        maximum,
        torch.zeros_like(maximum),
    )
    weight = torch.where(
        present,
        torch.exp(safe_log_weight - safe_maximum[..., None]),
        torch.zeros_like(safe_log_weight),
    )
    mass = weight.sum(dim=-1)
    safe_mass = torch.where(row_present, mass, torch.ones_like(mass))
    probability = weight / safe_mass[..., None]
    routed_value = v * route[..., None]
    mean = torch.einsum(
        "bthgs,bshv->bthgv",
        probability,
        routed_value,
    ).reshape(B, T, HQ, value.shape[-1])
    mean = torch.where(
        row_present.reshape(B, T, HQ, 1),
        mean,
        torch.zeros_like(mean),
    )
    log_mass = torch.where(
        row_present,
        safe_maximum + torch.log(safe_mass),
        torch.full_like(safe_maximum, -torch.inf),
    ).reshape(B, T, HQ)
    return mean, log_mass


def _mean_center_cotangent(
    output_mean: torch.Tensor,
    grad_mean: torch.Tensor,
    grad_log_mass: torch.Tensor,
) -> torch.Tensor:
    """Convert canonical mean/log cotangents to the centered mean term."""

    return grad_log_mass.float() - torch.sum(
        grad_mean.float() * output_mean.float(),
        dim=-1,
        dtype=torch.float32,
    )


def _exclusive_cumsum(value: torch.Tensor) -> torch.Tensor:
    """Return a shifted prefix without inclusive-minus-self cancellation."""

    if value.shape[-1] == 0:
        return torch.cumsum(value, dim=-1)
    return torch.cat(
        (
            torch.zeros_like(value[..., :1]),
            torch.cumsum(value[..., :-1], dim=-1),
        ),
        dim=-1,
    )


def test_exclusive_cumsum_retains_prefix_before_large_current_term():
    summary_gate = torch.tensor(
        [1.0, float(2**25), -float(2**25)],
        dtype=torch.float32,
    )
    actual = _exclusive_cumsum(summary_gate)
    expected = torch.tensor(
        [0.0, 1.0, float(2**25)],
        dtype=torch.float32,
    )

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    inclusive_minus_self = torch.cumsum(summary_gate, dim=-1) - summary_gate
    assert inclusive_minus_self[1].item() == 0.0


def test_reference_forward_and_vjp_match_independent_dense_reference():
    generator = torch.Generator().manual_seed(7001)
    B, T, HS, G, D, V = 2, 7, 2, 2, 5, 4
    HQ = HS * G
    q = torch.randn(
        (B, T, HQ, D), generator=generator, dtype=torch.float64
    ).requires_grad_(True)
    k = torch.randn(
        (B, T, HS, D), generator=generator, dtype=torch.float64
    ).requires_grad_(True)
    value = torch.randn(
        (B, T, HS, V), generator=generator, dtype=torch.float64
    ).requires_grad_(True)
    gate = (
        -torch.rand((B, T, HS), generator=generator, dtype=torch.float64)
    ).requires_grad_(True)
    route = torch.rand((B, T, HS), generator=generator) > 0.35
    route[:, 0] = True
    upstream_mean = torch.randn(
        (B, T, HQ, V), generator=generator, dtype=torch.float64
    )
    upstream_log = torch.randn(
        (B, T, HQ), generator=generator, dtype=torch.float64
    )

    recurrent = normalized_log_feature_gla_reference(
        q,
        k,
        value,
        gate,
        route,
        scale=0.25,
    )
    dense_mean, dense_log = _dense_log_feature_reference(
        q,
        k,
        value,
        gate,
        route,
        scale=0.25,
    )
    torch.testing.assert_close(recurrent.mean, dense_mean, rtol=2e-13, atol=2e-13)
    torch.testing.assert_close(
        recurrent.log_mass, dense_log, rtol=2e-13, atol=2e-13
    )

    recurrent_loss = (
        torch.sum(recurrent.mean * upstream_mean)
        + torch.sum(recurrent.log_mass * upstream_log)
    )
    recurrent_gradients = torch.autograd.grad(
        recurrent_loss,
        (q, k, value, gate),
        retain_graph=True,
    )
    dense_loss = (
        torch.sum(dense_mean * upstream_mean)
        + torch.sum(dense_log * upstream_log)
    )
    dense_gradients = torch.autograd.grad(dense_loss, (q, k, value, gate))
    for actual, expected in zip(recurrent_gradients, dense_gradients):
        torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)


def test_reference_exact_log_tie_vjp_matches_dense_fp64():
    """Equal log masses retain the nonzero 1/2, 1/2 weight derivative."""

    q = torch.tensor(
        [[[[2.0**-100, 2.0**-120]], [[2.0**-100, 2.0**-120]]]],
        dtype=torch.float64,
    )
    k = torch.ones_like(q).requires_grad_(True)
    value = torch.tensor([[[[0.0]], [[2.0**-79]]]], dtype=torch.float64)
    gate = torch.zeros((1, 2, 1), dtype=torch.float64)
    route = torch.ones((1, 2, 1), dtype=torch.bool)
    q_log = torch.log(q).requires_grad_(True)
    k_log = torch.log(k)

    recurrent = normalized_log_feature_gla_reference(
        q_log,
        k_log,
        value,
        gate,
        route,
        scale=1.0,
    )
    dense_mean, _ = _dense_log_feature_reference(
        q_log,
        k_log,
        value,
        gate,
        route,
        scale=1.0,
    )
    recurrent_gradients = torch.autograd.grad(
        recurrent.mean[0, 1, 0, 0], (q_log, k), retain_graph=True
    )
    dense_gradients = torch.autograd.grad(
        dense_mean[0, 1, 0, 0], (q_log, k)
    )

    assert bool((dense_gradients[1][0, :2, 0] != 0.0).all())
    for actual, expected in zip(recurrent_gradients, dense_gradients):
        torch.testing.assert_close(actual, expected, rtol=2e-12, atol=0.0)


def test_disjoint_log_extrema_keep_the_whole_branch_live():
    q = torch.full((1, 2, 1, 128), -1000.0, dtype=torch.float64)
    k = torch.full((1, 2, 1, 128), -1000.0, dtype=torch.float64)
    q[:, :, :, 3] = 0.0
    k[:, :, :, 71] = 0.0
    value = torch.tensor([[[[2.0, -3.0]], [[5.0, 7.0]]]], dtype=torch.float64)
    gate = torch.zeros((1, 2, 1), dtype=torch.float64)
    route = torch.tensor([[[True], [False]]])

    result = normalized_log_feature_gla_reference(
        q,
        k,
        value,
        gate,
        route,
        scale=1.0,
    )
    assert torch.isfinite(result.log_mass).all()
    torch.testing.assert_close(
        result.mean,
        value[:, :1].expand_as(result.mean),
        rtol=0.0,
        atol=0.0,
    )


def test_exact_zero_decay_structurally_erases_old_mass():
    q = torch.zeros((1, 3, 1, 2), dtype=torch.float64)
    k = torch.zeros((1, 3, 1, 2), dtype=torch.float64)
    value = torch.tensor(
        [[[[1.0]], [[20.0]], [[3.0]]]],
        dtype=torch.float64,
    )
    gate = torch.tensor([[[0.0], [-torch.inf], [0.0]]], dtype=torch.float64)
    route = torch.tensor([[[True], [False], [True]]])

    result = normalized_log_feature_gla_reference(
        q,
        k,
        value,
        gate,
        route,
        scale=1.0,
    )
    assert torch.isneginf(result.log_mass[:, 1]).all()
    torch.testing.assert_close(
        result.mean[:, 1],
        torch.zeros_like(result.mean[:, 1]),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        result.mean[:, 2],
        torch.full_like(result.mean[:, 2], 3.0),
        rtol=0.0,
        atol=0.0,
    )


def test_state_contract_has_only_mu_and_ell_and_rejects_invalid_ell(monkeypatch):
    monkeypatch.setenv("DEBUG_MODE", "1")
    assert LogArkState._fields == ("mean", "log_mass")

    mean = torch.zeros((1, 1, 2, 1), dtype=torch.float64)
    canonical_absent = torch.full((1, 1, 2), -torch.inf, dtype=torch.float64)
    merged = merge_log_barycenters(
        mean,
        canonical_absent,
        mean,
        canonical_absent,
    )
    assert len(merged) == 2
    assert all(tensor.dtype != torch.bool for tensor in merged)
    assert torch.isneginf(merged.log_mass).all()
    assert torch.count_nonzero(merged.mean) == 0

    for invalid in (torch.nan, torch.inf):
        invalid_ell = canonical_absent.clone()
        invalid_ell[..., 0] = invalid
        with pytest.raises(ValueError, match="finite values or -inf"):
            merge_log_barycenters(
                mean,
                invalid_ell,
                mean,
                canonical_absent,
            )


def test_segment_barycenter_composition_is_associative():
    generator = torch.Generator().manual_seed(7002)
    shape = (2, 3, 5)
    mean_a = torch.randn((*shape, 4), generator=generator, dtype=torch.float64)
    mean_b = torch.randn((*shape, 4), generator=generator, dtype=torch.float64)
    mean_c = torch.randn((*shape, 4), generator=generator, dtype=torch.float64)
    log_a = torch.randn(shape, generator=generator, dtype=torch.float64)
    log_b = torch.randn(shape, generator=generator, dtype=torch.float64)
    log_c = torch.randn(shape, generator=generator, dtype=torch.float64)
    log_a[0, 0, ::2] = -torch.inf
    log_b[1, 1, 1::2] = -torch.inf
    log_c[0, 2] = -torch.inf
    mean_a = torch.where(
        torch.isneginf(log_a)[..., None],
        torch.zeros_like(mean_a),
        mean_a,
    )
    mean_b = torch.where(
        torch.isneginf(log_b)[..., None],
        torch.zeros_like(mean_b),
        mean_b,
    )
    mean_c = torch.where(
        torch.isneginf(log_c)[..., None],
        torch.zeros_like(mean_c),
        mean_c,
    )

    ab = merge_log_barycenters(mean_a, log_a, mean_b, log_b)
    left = merge_log_barycenters(ab.mean, ab.log_mass, mean_c, log_c)
    bc = merge_log_barycenters(mean_b, log_b, mean_c, log_c)
    right = merge_log_barycenters(mean_a, log_a, bc.mean, bc.log_mass)

    torch.testing.assert_close(left.log_mass, right.log_mass, rtol=1e-15, atol=1e-15)
    torch.testing.assert_close(left.mean, right.mean, rtol=2e-15, atol=2e-15)


def test_variable_segment_partitions_preserve_the_exact_final_state():
    generator = torch.Generator().manual_seed(7010)
    B, T, H, D, V = 2, 13, 2, 5, 4
    q = torch.randn((B, T, H, D), generator=generator, dtype=torch.float64)
    k = torch.randn((B, T, H, D), generator=generator, dtype=torch.float64)
    value = torch.randn(
        (B, T, H, V), generator=generator, dtype=torch.float64
    )
    gate = -torch.rand((B, T, H), generator=generator, dtype=torch.float64)
    gate[0, 5, 0] = -torch.inf
    gate[1, 9, 1] = -torch.inf
    route = torch.rand((B, T, H), generator=generator) > 0.4
    full = normalized_log_feature_gla_reference(
        q,
        k,
        value,
        gate,
        route,
        scale=1.0,
    ).final_state
    empty = LogArkState(
        torch.zeros((B, H, D, V), dtype=torch.float64),
        torch.full((B, H, D), -torch.inf, dtype=torch.float64),
    )

    for widths in ((13,), (1,) * 13, (2, 3, 1, 7), (5, 4, 4)):
        state = empty
        start = 0
        for width in widths:
            end = start + width
            local = normalized_log_feature_gla_reference(
                q[:, start:end],
                k[:, start:end],
                value[:, start:end],
                gate[:, start:end],
                route[:, start:end],
                scale=1.0,
            ).final_state
            segment_gate = gate[:, start:end]
            segment_decay = torch.where(
                torch.isneginf(segment_gate).any(dim=1),
                torch.full(
                    (B, H),
                    -torch.inf,
                    dtype=torch.float64,
                ),
                segment_gate.sum(dim=1),
            )
            state = decay_log_barycenter(state, segment_decay)
            state = merge_log_barycenters(
                state.mean,
                state.log_mass,
                local.mean,
                local.log_mass,
            )
            start = end
        assert start == T
        torch.testing.assert_close(
            state.log_mass,
            full.log_mass,
            rtol=2e-15,
            atol=2e-15,
        )
        torch.testing.assert_close(
            state.mean,
            full.mean,
            rtol=3e-15,
            atol=3e-15,
        )


def test_one_plus_elu_log_feature_stays_promoted():
    value = torch.tensor(
        [-1000.0, -1.0, 0.0, 1.0, 1000.0],
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    log_feature = one_plus_elu_log_feature(value)
    assert log_feature.dtype == torch.float32
    gradient, = torch.autograd.grad(log_feature.float().sum(), value)
    assert gradient.dtype == torch.bfloat16
    assert torch.isfinite(log_feature).all()
    assert torch.isfinite(gradient).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel test")
def test_chunk_forward_carries_extreme_log_mass_through_empty_chunks(precision_policy):
    """A live state remains present far below materialized FP32 mass."""

    B, T, H, D, V = 1, 512, 1, 4, 4
    q_log = torch.zeros((B, T, H, D), device="cuda", dtype=torch.float32)
    k_log = torch.full_like(q_log, -torch.inf)
    k_log[:, 0, :, :2] = 0.0
    value = torch.linspace(
        -2.0, 2.0, V, device="cuda", dtype=torch.float32
    ).reshape(1, 1, 1, V).expand(B, T, H, V).contiguous()
    value = value.to(torch.bfloat16)
    gate = torch.full(
        (B, T, H), -4.0, device="cuda", dtype=torch.float32
    )
    gate[:, 0] = 0.0
    route = torch.zeros((B, T, H), device="cuda", dtype=torch.bool)
    route[:, 0] = True

    result = chunk_log_state_gla_fwd(
        q_log,
        k_log,
        value,
        gate,
        route,
        scale=1.0,
    )
    final_state = result.final_state
    auxiliaries = result.auxiliaries
    expected = normalized_log_feature_gla_reference(
        q_log.double(),
        k_log.double(),
        value.double(),
        gate.double(),
        route,
        scale=1.0,
    )
    boundary_mean, boundary_log = auxiliaries[:2]
    present = torch.zeros((D,), device="cuda", dtype=torch.bool)
    present[:2] = True

    assert final_state.mean.dtype == torch.float32
    assert final_state.log_mass.dtype == torch.float32
    assert torch.isfinite(final_state.log_mass[..., present]).all()
    assert bool((final_state.log_mass[..., present] < -2000.0).all())
    assert torch.isneginf(final_state.log_mass[..., ~present]).all()
    assert torch.isfinite(boundary_log[:, 1:, ..., present]).all()
    assert torch.isneginf(boundary_log[..., ~present]).all()
    assert torch.equal(
        boundary_mean[..., ~present, :],
        torch.zeros_like(boundary_mean[..., ~present, :]),
    )
    assert torch.equal(
        final_state.mean[..., ~present, :],
        torch.zeros_like(final_state.mean[..., ~present, :]),
    )
    precision_policy.assert_close(final_state.mean.double(), expected.final_state.mean, kind="state")
    precision_policy.assert_close(final_state.log_mass.double(), expected.final_state.log_mass, kind="log")
    torch.testing.assert_close(
        final_state.mean.double(),
        expected.final_state.mean,
        rtol=2e-5,
        atol=2e-5,
    )
    torch.testing.assert_close(
        final_state.log_mass[..., present].double(),
        expected.final_state.log_mass[..., present],
        rtol=2e-5,
        atol=2e-5,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel test")
@pytest.mark.parametrize("value_dtype", [torch.bfloat16, torch.float32])
def test_chunk_forward_matches_fp64_reference_and_canonical_state(
    precision_policy: PrecisionPolicy, value_dtype: torch.dtype,
):
    generator = torch.Generator().manual_seed(7003)
    B, T, HS, G, D, V = 1, 64, 2, 2, 8, 8
    q = torch.randn(
        (B, T, HS * G, D), generator=generator, dtype=torch.float32
    ).cuda()
    k = torch.randn(
        (B, T, HS, D), generator=generator, dtype=torch.float32
    ).cuda()
    value = torch.randn(
        (B, T, HS, V), generator=generator, dtype=torch.float32
    ).cuda()
    value = value.to(value_dtype)
    gate = (
        -torch.rand((B, T, HS), generator=generator, dtype=torch.float32)
    ).cuda()
    route = (torch.rand((B, T, HS), generator=generator) > 0.4).cuda()
    route[:, 0] = True

    result = chunk_log_state_gla_fwd(
        q,
        k,
        value,
        gate,
        route,
        scale=0.25,
    )
    mean = result.linear_mean
    log_mass = result.linear_log
    final_state = result.final_state
    auxiliaries = result.auxiliaries
    expected = normalized_log_feature_gla_reference(
        q,
        k,
        value,
        gate,
        route,
        scale=0.25,
    )
    baseline = None
    if precision_policy.requires_baseline("forward"):
        baseline, _ = low_precision_log_feature_reference(
            q,
            k,
            value,
            gate,
            route,
            torch.zeros_like(mean),
            torch.full_like(log_mass, -torch.inf),
            None,
            scale=0.25,
        )
    precision_policy.assert_close(
        mean.double(),
        expected.mean,
        kind="forward",
        baseline=baseline,
    )
    precision_policy.assert_close(
        log_mass.double(),
        expected.log_mass,
        kind="log",
    )
    precision_policy.assert_close(
        final_state.mean.double(),
        expected.final_state.mean,
        kind="state",
    )
    precision_policy.assert_close(
        final_state.log_mass.double(),
        expected.final_state.log_mass,
        kind="log",
    )
    assert len(final_state) == 2
    assert all(tensor.dtype != torch.bool for tensor in auxiliaries)
    for state_mean, state_log in (
        (final_state.mean, final_state.log_mass),
        (auxiliaries[0], auxiliaries[1]),
        (auxiliaries[2], auxiliaries[3]),
    ):
        assert ((torch.isfinite(state_log)) | torch.isneginf(state_log)).all()
        assert torch.count_nonzero(state_mean[torch.isneginf(state_log)]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel test")
def test_chunk_forward_storage_contract_uses_fp32_decay_prefix():
    q = torch.zeros((1, 64, 1, 4), device="cuda", dtype=torch.float32)
    k = torch.zeros_like(q)
    value = torch.zeros((1, 64, 1, 2), device="cuda", dtype=torch.float32)
    value = value.to(torch.bfloat16)
    gate = torch.zeros((1, 64, 1), device="cuda", dtype=torch.float32)
    route = torch.ones((1, 64, 1), device="cuda", dtype=torch.bool)

    result = chunk_log_state_gla_fwd(
        q,
        k,
        value,
        gate,
        route,
        scale=1.0,
    )
    mean = result.linear_mean
    log_mass = result.linear_log
    final_state = result.final_state
    auxiliaries = result.auxiliaries

    fp32_tensors = (
        ("mean", mean),
        ("log_mass", log_mass),
        ("final_state.mean", final_state.mean),
        ("final_state.log_mass", final_state.log_mass),
        ("auxiliaries[3]", auxiliaries[3]),
        ("auxiliaries[-1]", auxiliaries[-1]),
    )
    # Compiled execution must describe the same FP32 workspace as eager forward.
    from fla.ops.ark.log_state_recurrence.chunk import chunk_log_state_fwd_op
    torch.library.opcheck(
        chunk_log_state_fwd_op,
        (q, k, value, gate, route, torch.zeros_like(mean), torch.zeros_like(log_mass), 1.0, None, False, True),
        test_utils=("test_schema", "test_faketensor"),
    )
    assert auxiliaries[4].dtype == torch.float32
    for name, tensor in fp32_tensors:
        assert tensor.dtype == torch.float32, f"{name}: {tensor.dtype}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel test")
def test_chunk_forward_exact_zero_decay_erases_without_presence_state(precision_policy):
    q = torch.zeros((1, 64, 1, 4), device="cuda", dtype=torch.float32)
    k = torch.zeros_like(q)
    value = torch.arange(
        1, 65, device="cuda", dtype=torch.float32
    ).reshape(1, 64, 1, 1)
    value = value.to(torch.bfloat16)
    gate = torch.zeros((1, 64, 1), device="cuda", dtype=torch.float32)
    gate[:, 32] = -torch.inf
    route = torch.zeros((1, 64, 1), device="cuda", dtype=torch.bool)
    route[:, 0] = True
    route[:, 40] = True

    result = chunk_log_state_gla_fwd(
        q,
        k,
        value,
        gate,
        route,
        scale=1.0,
    )
    mean = result.linear_mean
    log_mass = result.linear_log
    final_state = result.final_state
    expected = normalized_log_feature_gla_reference(
        q,
        k,
        value,
        gate,
        route,
        scale=1.0,
    )
    torch.testing.assert_close(
        mean.double(),
        expected.mean,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        log_mass.double(),
        expected.log_mass.float().double(),
        rtol=0.0,
        atol=0.0,
    )
    precision_policy.assert_close(final_state.mean.double(), expected.final_state.mean, kind="state")
    precision_policy.assert_close(final_state.log_mass.double(), expected.final_state.log_mass, kind="log")
    torch.testing.assert_close(
        final_state.mean.double(),
        expected.final_state.mean,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        final_state.log_mass.double(),
        expected.final_state.log_mass,
        rtol=0.0,
        atol=0.0,
    )
    assert len(final_state) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel test")
@pytest.mark.parametrize(
    ("sequence_length", "tail_token", "log_gap", "coordinate"),
    [
        (64, 1, 40.0, "token"),
        (128, 64, 20.0, "final"),
    ],
)
def test_two_branch_log_merges_retain_sub_ulp_tail(
    sequence_length: int,
    tail_token: int,
    log_gap: float,
    coordinate: str,
    precision_policy,
):
    q = torch.zeros(
        (1, sequence_length, 1, 1),
        device="cuda",
        dtype=torch.float32,
    )
    k = torch.full_like(q, -torch.inf)
    k[:, 0] = 0.0
    k[:, tail_token] = -log_gap
    value = torch.zeros(
        (1, sequence_length, 1, 1),
        device="cuda",
        dtype=torch.float32,
    )
    value = value.to(torch.bfloat16)
    gate = torch.zeros(
        (1, sequence_length, 1),
        device="cuda",
        dtype=torch.float32,
    )
    route = torch.zeros(
        (1, sequence_length, 1),
        device="cuda",
        dtype=torch.bool,
    )
    route[:, 0] = True
    route[:, tail_token] = True

    result = chunk_log_state_gla_fwd(
        q,
        k,
        value,
        gate,
        route,
        scale=1.0,
    )
    output_log_mass = result.linear_log
    final_state = result.final_state
    expected = torch.log1p(
        torch.exp(
            torch.tensor(-log_gap, device="cuda", dtype=torch.float64)
        )
    )
    if coordinate == "token":
        actual = output_log_mass[0, tail_token, 0]
    else:
        actual = final_state.log_mass[0, 0, 0]

    precision_policy.assert_close(actual.double(), expected, kind="log")
    assert actual.item() > 0.0
    torch.testing.assert_close(
        actual.double(),
        expected,
        rtol=2.0e-6,
        atol=0.0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel test")
def test_chunk_forward_d128_disjoint_extrema_never_erase_branch():
    q = torch.full(
        (1, 64, 1, 128), -1000.0, device="cuda", dtype=torch.float32
    )
    k = torch.full_like(q, -1000.0)
    q[..., 3] = 0.0
    k[..., 71] = 0.0
    value = torch.randn(
        (1, 64, 1, 8),
        generator=torch.Generator().manual_seed(7004),
        dtype=torch.float32,
    ).cuda()
    value = value.to(torch.bfloat16)
    gate = torch.zeros((1, 64, 1), device="cuda", dtype=torch.float32)
    route = torch.zeros((1, 64, 1), device="cuda", dtype=torch.bool)
    route[:, 0] = True

    result = chunk_log_state_gla_fwd(
        q,
        k,
        value,
        gate,
        route,
        scale=1.0,
    )
    mean = result.linear_mean
    log_mass = result.linear_log
    final_state = result.final_state
    assert torch.isfinite(log_mass).all()
    assert torch.isfinite(final_state.log_mass).all()
    torch.testing.assert_close(
        mean.double(),
        value[:, :1].expand_as(mean).double(),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel test")
@pytest.mark.parametrize(
    ("sequence_length", "reset_token"),
    [
        (4096, None),
        (65536, None),
        (65536, 32768),
    ],
)
def test_chunk_forward_long_context_log_state_matches_fp64_formula(
    sequence_length: int,
    reset_token: int | None,
    precision_policy: PrecisionPolicy,
):
    """Long cross-chunk accumulation and a structural reset stay accurate."""

    B, H, D, V = 1, 1, 4, 2
    gate_value = -1.0e-4
    scale = D**-0.5
    q = torch.zeros(
        (B, sequence_length, H, D),
        device="cuda",
        dtype=torch.float32,
    )
    k = torch.zeros_like(q)
    value = torch.ones(
        (B, sequence_length, H, V),
        device="cuda",
        dtype=torch.float32,
    )
    value = value.to(torch.bfloat16)
    gate = torch.full(
        (B, sequence_length, H),
        gate_value,
        device="cuda",
        dtype=torch.float32,
    )
    if reset_token is not None:
        gate[:, reset_token] = -torch.inf
    route = torch.ones(
        (B, sequence_length, H),
        device="cuda",
        dtype=torch.bool,
    )

    result = chunk_log_state_gla_fwd(
        q,
        k,
        value,
        gate,
        route,
        scale=scale,
    )
    mean = result.linear_mean
    log_mass = result.linear_log
    final_state = result.final_state
    surviving_length = (
        sequence_length
        if reset_token is None
        else sequence_length - reset_token
    )
    gate64 = torch.tensor(
        gate_value,
        device="cuda",
        dtype=torch.float32,
    ).double()
    expected_feature_log = (
        torch.log(-torch.expm1(gate64 * surviving_length))
        - torch.log(-torch.expm1(gate64))
    )
    expected_final_log = expected_feature_log.expand_as(
        final_state.log_mass
    ).double()
    precision_policy.assert_close(
        final_state.log_mass.double(),
        expected_final_log,
        kind="log",
    )
    precision_policy.assert_close(
        final_state.mean.double(),
        torch.ones_like(final_state.mean, dtype=torch.float64),
        kind="state",
    )
    expected_output_log = (
        expected_feature_log + math.log(D) + math.log(scale)
    ).expand_as(log_mass[:, -1]).double()
    precision_policy.assert_close(
        log_mass[:, -1].double(),
        expected_output_log,
        kind="log",
    )
    precision_policy.assert_close(
        mean[:, (0, -1)].double(),
        torch.ones_like(mean[:, (0, -1)], dtype=torch.float64),
        kind="state",
    )
    if reset_token is not None:
        expected_reset_log = torch.full_like(
            log_mass[:, reset_token].double(),
            math.log(D) + math.log(scale),
        )
        precision_policy.assert_close(
            log_mass[:, reset_token].double(),
            expected_reset_log,
            kind="log",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel test")
@pytest.mark.parametrize("invalid", [torch.nan, torch.inf])
def test_chunk_forward_rejects_invalid_log_coordinates(invalid: float, monkeypatch):
    monkeypatch.setenv("DEBUG_MODE", "1")
    q = torch.zeros((1, 64, 1, 4), device="cuda", dtype=torch.float32)
    k = torch.zeros_like(q)
    q[0, 3, 0, 2] = invalid
    value = torch.zeros((1, 64, 1, 4), device="cuda", dtype=torch.float32)
    value = value.to(torch.bfloat16)
    gate = torch.zeros((1, 64, 1), device="cuda", dtype=torch.float32)
    route = torch.ones((1, 64, 1), device="cuda", dtype=torch.bool)
    with pytest.raises(ValueError, match="finite values or -inf"):
        chunk_log_state_gla_fwd(
            q,
            k,
            value,
            gate,
            route,
            scale=1.0,
        )
