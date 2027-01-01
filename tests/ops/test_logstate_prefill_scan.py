"""Logstate prefill scan."""

from __future__ import annotations

import pytest
import torch
import triton
from fla.ops.ark.log_state_recurrence.chunk_fwd import vector_state_scan_kernel
from fla.ops.ark.log_state_recurrence.chunk_fwd import chunk_log_state_fwd_decay
from fla.ops.ark.log_state_recurrence.chunk_summary import chunk_log_state_fwd_kernel_summary
from fla.ops.ark.log_state_recurrence import chunk_fwd as cf
from fla.ops.ark.log_state_recurrence import chunk_fwd
from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill


CHUNK_SIZE = 64


def _nonnegative_to_log(feature: torch.Tensor) -> torch.Tensor:
    feature32 = feature.float()
    assert torch.isfinite(feature32).all()
    assert (feature32 >= 0.0).all()
    present = feature32 > 0.0
    safe = torch.where(present, feature32, torch.ones_like(feature32))
    return torch.where(present, torch.log(safe), -torch.inf)


def _merge_barycenters(
    mean_a: torch.Tensor,
    log_a: torch.Tensor,
    mean_b: torch.Tensor,
    log_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    present_a = torch.isfinite(log_a)
    present_b = torch.isfinite(log_b)
    both = present_a & present_b
    safe_a = torch.where(present_a, log_a, torch.zeros_like(log_a))
    safe_b = torch.where(present_b, log_b, torch.zeros_like(log_b))
    a_is_dominant = safe_a >= safe_b
    dominant_log = torch.where(a_is_dominant, safe_a, safe_b)
    other_log = torch.where(a_is_dominant, safe_b, safe_a)
    small_weight = torch.where(
        both,
        torch.exp(other_log - dominant_log),
        torch.zeros_like(dominant_log),
    )
    small_probability = small_weight / (1.0 + small_weight)
    dominant_mean = torch.where(a_is_dominant[..., None], mean_a, mean_b)
    other_mean = torch.where(a_is_dominant[..., None], mean_b, mean_a)
    merged_mean = dominant_mean + small_probability[..., None] * (
        other_mean - dominant_mean
    )
    merged_mean = torch.where(
        (present_a & ~present_b)[..., None], mean_a, merged_mean
    )
    merged_mean = torch.where(
        (present_b & ~present_a)[..., None], mean_b, merged_mean
    )
    present = present_a | present_b
    merged_mean = torch.where(
        present[..., None], merged_mean, torch.zeros_like(merged_mean)
    )
    merged_log = torch.where(
        both,
        dominant_log + torch.log1p(small_weight),
        torch.where(
            present_a,
            log_a,
            torch.where(present_b, log_b, torch.full_like(log_a, -torch.inf)),
        ),
    )
    return merged_mean, merged_log


@torch.no_grad()
def _fp64_oracle(
    k_log: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    *,
    chunk_size: int = CHUNK_SIZE,
):
    """Independent FP64 chunk oracle over the exact stored log features."""

    key64 = k_log.double()
    value64 = value.double()
    gate64 = raw_gate.double()
    route = route.bool()
    B, T, H, D = key64.shape
    V = value.shape[-1]
    state_mean = torch.zeros((B, H, D, V), device=value.device, dtype=torch.float64)
    state_log = torch.full(
        (B, H, D), -torch.inf, device=value.device, dtype=torch.float64
    )
    boundary_means = []
    boundary_logs = []
    local_means = []
    local_logs = []

    for start in range(0, T, chunk_size):
        end = start + chunk_size
        boundary_means.append(state_mean.clone())
        boundary_logs.append(state_log.clone())

        key = key64[:, start:end]
        chunk_value = value64[:, start:end]
        gate = gate64[:, start:end]
        routed = route[:, start:end]
        gate_finite = torch.isfinite(gate)
        epoch = torch.cumsum((~gate_finite).to(torch.int64), dim=1)
        prefix = torch.cumsum(
            torch.where(gate_finite, gate, torch.zeros_like(gate)), dim=1
        )
        end_epoch = epoch[:, -1]
        end_prefix = prefix[:, -1]
        leaf_present = (
            routed[..., None]
            & torch.isfinite(key)
            & (epoch[..., None] == end_epoch[:, None, :, None])
        )
        leaf_log = torch.where(
            leaf_present,
            key + end_prefix[:, None, :, None] - prefix[..., None],
            -torch.inf,
        )
        row_present = leaf_present.any(dim=1)
        row_max = leaf_log.amax(dim=1)
        safe_row_max = torch.where(row_present, row_max, torch.zeros_like(row_max))
        weight = torch.where(
            leaf_present,
            torch.exp(leaf_log - safe_row_max[:, None]),
            torch.zeros_like(leaf_log),
        )
        mass = weight.sum(dim=1)
        safe_mass = torch.where(row_present, mass, torch.ones_like(mass))
        local_mean = torch.einsum("bthd,bthv->bhdv", weight, chunk_value)
        local_mean = local_mean / safe_mass[..., None]
        local_mean = torch.where(
            row_present[..., None], local_mean, torch.zeros_like(local_mean)
        )
        local_log = torch.where(
            row_present,
            safe_row_max + torch.log(safe_mass),
            -torch.inf,
        )
        local_means.append(local_mean)
        local_logs.append(local_log)

        chunk_survives = gate_finite.all(dim=1)
        old_present = torch.isfinite(state_log) & chunk_survives[..., None]
        decayed_log = torch.where(
            old_present,
            state_log + prefix[:, -1, :, None],
            -torch.inf,
        )
        decayed_mean = torch.where(
            old_present[..., None], state_mean, torch.zeros_like(state_mean)
        )
        state_mean, state_log = _merge_barycenters(
            decayed_mean, decayed_log, local_mean, local_log
        )

    return (
        torch.stack(boundary_means, dim=1),
        torch.stack(boundary_logs, dim=1),
        torch.stack(local_means, dim=1),
        torch.stack(local_logs, dim=1),
        state_mean,
        state_log,
    )


def _launch_state_kernels(
    k_log: torch.Tensor,
    value: torch.Tensor,
    route: torch.Tensor,
    raw_gate: torch.Tensor,
    prepared_decay: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    state: tuple[torch.Tensor, ...],
) -> None:
    B, T, H, D = k_log.shape
    V = value.shape[-1]
    chunks = T // CHUNK_SIZE
    decay_prefix, decay_epoch, chunk_decay = prepared_decay
    boundary_mean, boundary_log, local_mean, local_log, final_mean, final_log = state
    chunk_log_state_fwd_kernel_summary[
        (triton.cdiv(D, 16) * triton.cdiv(V, 128) * B * H * chunks,)
    ](
        k_log,
        value,
        route,
        decay_epoch,
        local_mean,
        local_log,
        T,
        H=H,
        D=D,
        V=V,
        BT=CHUNK_SIZE,
        BD=16,
        BV=128,
        raw_gate=raw_gate,
        num_warps=4,
    )
    vector_state_scan_kernel[
        (D, triton.cdiv(V, 128), B * H)
    ](
        local_mean,
        local_log,
        chunk_decay,
        boundary_mean,
        boundary_log,
        final_mean,
        final_log,
        torch.ones((), device=k_log.device, dtype=torch.int32),
        T,
        H=H,
        D=D,
        V=V,
        BT=CHUNK_SIZE, BD=1,
        BV=128,
        num_warps=4,
    )


@torch.no_grad()
def _run_state_schedule(
    k_log: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    k_log = k_log.contiguous()
    value = value.contiguous()
    raw_gate = raw_gate.float().contiguous()
    route = route.bool().contiguous()
    B, T, H, D = k_log.shape
    V = value.shape[-1]
    chunks = T // CHUNK_SIZE
    prepared_decay = chunk_log_state_fwd_decay(raw_gate)
    state = (
        torch.empty((B, chunks, H, D, V), device="cuda", dtype=torch.float32),
        torch.empty((B, chunks, H, D), device="cuda", dtype=torch.float32),
        torch.empty((B, chunks, H, D, V), device="cuda", dtype=torch.float32),
        torch.empty((B, chunks, H, D), device="cuda", dtype=torch.float32),
        torch.empty((B, H, D, V), device="cuda", dtype=torch.float32),
        torch.empty((B, H, D), device="cuda", dtype=torch.float32),
    )
    _launch_state_kernels(k_log, value, route, raw_gate, prepared_decay, state)
    return state, prepared_decay


def _assert_log_close(actual: torch.Tensor, expected: torch.Tensor, *, atol: float):
    assert torch.equal(torch.isfinite(actual), torch.isfinite(expected))
    present = torch.isfinite(expected)
    torch.testing.assert_close(
        actual[present], expected[present], rtol=2e-5, atol=atol, check_dtype=False
    )


def _assert_state_close(actual, expected, precision_policy, *, mean_atol=4e-5, log_atol=2e-5):
    for index in (0, 2, 4):
        precision_policy.assert_close(actual[index].double(), expected[index].double(), kind="state")
        torch.testing.assert_close(
            actual[index],
            expected[index],
            rtol=4e-5,
            atol=mean_atol,
            check_dtype=False,
        )
    for index in (1, 3, 5):
        precision_policy.assert_close(actual[index].double(), expected[index].double(), kind="log")
        _assert_log_close(actual[index], expected[index], atol=log_atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@pytest.mark.parametrize("storage_dtype", [torch.bfloat16, torch.float16])
def test_fused_schedule_matches_fp64_ordinary(storage_dtype, precision_policy):
    torch.manual_seed(20260720)
    B, T, H, D, V = 1, 128, 2, 32, 32
    k = (0.05 + torch.rand(B, T, H, D, device="cuda")).to(storage_dtype)
    k_log = _nonnegative_to_log(k)
    value = torch.randn(B, T, H, V, device="cuda").to(storage_dtype)
    raw_gate = -0.25 * torch.rand(B, T, H, device="cuda")
    route = torch.ones((B, T, H), device="cuda", dtype=torch.bool)

    actual, _ = _run_state_schedule(k_log, value, raw_gate, route)
    oracle = _fp64_oracle(k_log, value, raw_gate, route)
    _assert_state_close(actual, oracle, precision_policy, mean_atol=8e-5, log_atol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
def test_fused_schedule_preserves_subnormal_mass_through_empty_chunks(precision_policy):
    B, T, H, D, V = 1, 512, 1, 16, 16
    subnormal = torch.tensor(2.0**-140, device="cuda", dtype=torch.float32)
    assert 0.0 < subnormal < torch.finfo(torch.float32).tiny
    k_log = torch.full((B, T, H, D), -torch.inf, device="cuda")
    k_log[:, 0, :, :8] = torch.log(subnormal)
    value = torch.linspace(-2.0, 2.0, V, device="cuda").reshape(1, 1, 1, V)
    value = value.expand(B, T, H, V).contiguous()
    raw_gate = torch.full((B, T, H), -4.0, device="cuda")
    route = torch.zeros((B, T, H), device="cuda", dtype=torch.bool)
    route[:, 0] = True

    actual, _ = _run_state_schedule(k_log, value, raw_gate, route)
    oracle = _fp64_oracle(k_log, value, raw_gate, route)
    _assert_state_close(actual, oracle, precision_policy)
    assert torch.isfinite(actual[5][..., :8]).all()
    assert (actual[5][..., :8] < -2000.0).all()
    assert torch.isneginf(actual[5][..., 8:]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@pytest.mark.parametrize("chunks", [1, 3])
@pytest.mark.parametrize("value_dim", [17, 128])
@torch.no_grad()
def test_boundary_scan_can_omit_final_state(chunks, value_dim):
    """Backward-only scans retain identical boundaries without final exports."""
    torch.manual_seed(733)
    b, h, d = 2, 2, 7
    mean = torch.randn(b, chunks, h, d, value_dim, device="cuda")
    mass = torch.randn(b, chunks, h, d, device="cuda")
    mass[:, 0, :, 0] = -torch.inf
    mean[:, 0, :, 0] = 0
    decay = -torch.rand(b, chunks, h, device="cuda")
    decay[:, -1] = -torch.inf
    saved_inputs = tuple(x.clone() for x in (mean, mass, decay))
    outputs = []
    for export in (True, False):
        boundary_mean, boundary_log = torch.empty_like(mean), torch.empty_like(mass)
        final_mean = torch.empty(b, h, d, value_dim, device="cuda") if export else None
        final_log = torch.empty(b, h, d, device="cuda") if export else None
        vector_state_scan_kernel[(d, 1, b * h)](
            mean, mass, decay, boundary_mean, boundary_log,
            final_mean, final_log, None, chunks * CHUNK_SIZE,
            H=h, D=d, V=value_dim, BT=CHUNK_SIZE, BD=1,
            BV=triton.next_power_of_2(value_dim), num_warps=4,
        )
        outputs.append((boundary_mean, boundary_log))
    for a, expected in zip(outputs[1], outputs[0]):
        torch.testing.assert_close(a, expected, rtol=0, atol=0)
    for a, expected in zip((mean, mass, decay), saved_inputs):
        torch.testing.assert_close(a, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(1,64,1),(3,192,5),(8,256,4),(8,4096,4),(128,4096,4)])
def test_decay_prefixes_match_fp32_dyadic_scan(shape, precision_policy):
    torch.manual_seed(72)
    # Use an FP64 reference for the FP32 scan over a wide range of magnitudes.
    exponents = torch.randint(-20, 21, (*shape, 2), device="cuda")
    gate = -torch.exp2(exponents.float())[..., 0]  # noncontiguous input
    gate[:, ::13, :] = -torch.inf
    prefix, epoch, decay = cf.chunk_log_state_fwd_decay(gate)
    B, T, H = shape
    resets = torch.isneginf(gate).reshape(B, T // 64, 64, H)
    finite = gate.double().reshape(B, T // 64, 64, H).masked_fill(resets, 0.)
    expected = finite.cumsum(2)
    precision_policy.assert_close(prefix, expected.reshape(shape).float(), kind="log")
    torch.testing.assert_close(prefix, expected.reshape(shape).float(), atol=0, rtol=1e-6)
    torch.testing.assert_close(epoch, resets.long().cumsum(2).reshape(shape), atol=0, rtol=0)
    expected_decay = expected[:, :, -1].float().masked_fill(resets.any(2), -torch.inf)
    precision_policy.assert_close(decay, expected_decay, kind="log")
    torch.testing.assert_close(decay, expected_decay, atol=0, rtol=1e-6)
    assert prefix.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("sequence", [1, 63, 64, 65, 256, 512, 1024])
def test_chunk_epochs_match_independent_reset_scan(
    monkeypatch, sequence
):
    local_decay = chunk_fwd._chunk_log_state_fwd_decay

    def reference_decay(gate, **kwargs):
        prefix, _, decay = local_decay(gate, **kwargs)
        chunk_size = kwargs.get("chunk_size", 64)
        # Matrix kernels require chunk-relative epochs, not absolute reset IDs.
        # Construct these independently from a global int64 prefix scan.
        resets = torch.isneginf(gate).long()
        global_epoch = resets.cumsum(1)
        before = (global_epoch - resets)[:, ::chunk_size]
        local_epoch = global_epoch - before.repeat_interleave(chunk_size, dim=1)
        return prefix, local_epoch, decay

    torch.manual_seed(892)
    batch, heads, state_heads, features, values = 1, 4, 2, 17, 19
    args = [
        torch.randn(batch, sequence, heads, features, device="cuda"),
        torch.randn(batch, sequence, state_heads, features, device="cuda"),
        torch.randn(batch, sequence, state_heads, values, device="cuda", dtype=torch.bfloat16),
        -torch.rand(batch, sequence, state_heads, device="cuda"),
        torch.rand(batch, sequence, state_heads, device="cuda") > 0.3,
        torch.randn(batch, sequence, heads, values, device="cuda"),
        torch.randn(batch, sequence, heads, device="cuda"),
    ]
    args[3][:, ::63, :] = -torch.inf
    args[1][:, ::31, :, 0] = -torch.inf
    upstream = torch.randn(batch, sequence, heads, values, device="cuda")
    reference = None
    for decay in (reference_decay, local_decay):
        monkeypatch.setattr(chunk_fwd, "_chunk_log_state_fwd_decay", decay)
        inputs = [x.clone().requires_grad_(x.is_floating_point()) for x in args]
        output, state = normalized_ark_log_feature_prefill(
            *inputs, scale=0.125, strict_positive=False, output_final_state=True
        )
        gradients = torch.autograd.grad(
            output, [x for x in inputs if x.is_floating_point()], upstream
        )
        result = (output, *state, *gradients)
        if reference is None:
            reference = tuple(x.detach().clone() for x in result)
        else:
            for expected, actual in zip(reference, result):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "batch,length",
    [
        (1, 64), (1, 256), (4, 256), (8, 256),
        (1, 2048), (4, 512), (1, 1024), (8, 1024),
    ],
)
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("value_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("reset", [False, True])
@torch.inference_mode()
def test_summary_launches_preserve_normalized_state(
    batch, length, dim, value_dtype, reset,
):
    torch.manual_seed(73421)
    heads = 4
    chunks = length // 64
    key = torch.randn(batch, length, heads, dim, device="cuda")
    value = torch.randn_like(key, dtype=value_dtype)
    route = torch.rand(batch, length, heads, device="cuda") > 0.2
    route[:, :64, 0] = False  # Exercise a structurally empty feature row.
    gate = -torch.rand(batch, length, heads, device="cuda") / 4
    if reset:
        gate[:, 31::64] = -torch.inf
    prefix, epoch, _ = cf.chunk_log_state_fwd_decay(gate)

    expected = None
    for value_tile, warps in [(32, 4), (64, 4), (64, 2)]:
        # Poison outputs to check that every required element is written.
        mean = torch.full((batch, chunks, heads, dim, dim), torch.nan, device="cuda")
        log_mass = torch.full((batch, chunks, heads, dim), torch.nan, device="cuda")
        chunk_log_state_fwd_kernel_summary[
            (batch * heads * chunks * triton.cdiv(dim, 16) * triton.cdiv(dim, value_tile),)
        ](
            key, value, route, epoch, mean, log_mass, length,
            H=heads, D=dim, V=dim, BT=64, BD=16, BV=value_tile,
            raw_gate=gate,
            num_warps=warps,
        )
        assert not mean.isnan().any()
        assert not log_mass.isnan().any()
        if expected is None:
            expected = mean, log_mass
        else:
            for actual, reference in zip((mean, log_mass), expected):
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("dtype", [torch.float32])
def test_parallel_decay_matches_reference_and_reset_epochs(dtype, precision_policy):
    generator = torch.Generator().manual_seed(721)
    gate = -torch.rand((2, 4096, 3), generator=generator, dtype=dtype)
    gate[:, [0, 63, 64, 127, 2048, 4095], :] = -float("inf")
    actual_prefix, actual_epoch, actual_decay = chunk_log_state_fwd_decay(gate.cuda())
    raw = gate.reshape(2, 64, 64, 3)
    resets = torch.isneginf(raw)
    expected = raw.double().masked_fill(resets, 0.).cumsum(2)
    precision_policy.assert_close(
        actual_prefix.cpu(), expected.reshape_as(gate).float(), kind="log"
    )
    torch.testing.assert_close(
        actual_epoch.cpu(), resets.long().cumsum(2).reshape_as(gate), atol=0, rtol=0
    )
    expected_decay = expected[:, :, -1].float().masked_fill(resets.any(2), -torch.inf)
    precision_policy.assert_close(actual_decay.cpu(), expected_decay, kind="log")
    torch.testing.assert_close(actual_decay.cpu(), expected_decay, atol=0, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("merge", ["attention", "state"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("sign", [-1, 1])
@torch.inference_mode()
def test_prefill_opposite_extreme_means(merge, dtype, sign, precision_policy):
    # Query 1 sees a retained key at 0 and a linear key at 1. Each has
    # unit mass. The second chunk adds one equally weighted linear key.
    q = torch.zeros((1, 128, 1, 16), device="cuda", dtype=dtype)
    gate = torch.zeros(q.shape[:-1], device=q.device, dtype=torch.float32)
    route = torch.zeros_like(gate, dtype=torch.bool)
    route[:, 1] = route[:, 64] = True
    attention = torch.full_like(q, -sign * 2.0**127)
    value = attention.clone()
    value[:, 1] = -attention[:, 1]
    attention_log = (~route).float().cumsum(1).log()
    output, state = normalized_ark_log_feature_prefill(
        q, q, value, gate, route, attention, attention_log,
        scale=1 / q.shape[-1], output_final_state=True,
    )
    # Weight before adding so the FP32 reference cannot overflow.
    pair = value[:, :2] if merge == "attention" else value[:, [1, 64]]
    expected = (pair.float() * 0.5).sum(1)
    actual = output[:, 1] if merge == "attention" else state.mean
    if merge == "state":
        expected = expected.unsqueeze(-2).expand_as(actual)
    torch.testing.assert_close(actual.float(), expected, rtol=0, atol=0)
