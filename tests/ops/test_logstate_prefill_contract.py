"""Logstate prefill contract."""

from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl
from fla.ops.ark.log_state_recurrence.chunk_bwd_kernels import _blend_gradient_rows
from fla.utils import host_cdiv
from fla.ops.ark.log_state_recurrence import normalized_ark_log_feature_prefill as reference_prefill
from tests.ops.ark_prefill_test_utils import RUNTIME_GEOMETRIES
from tests.ops.ark_prefill_test_utils import _run
from tests.ops.ark_prefill_test_utils import _assert_close
from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill
from fla.ops.ark.log_state_recurrence import chunk_fwd
import math
from tests.ops.ark_log_feature_reference import structural_zero_log_prefill
from tests.ops.ark_prefill_test_utils import _check_prefill_against_independent_oracle


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    "log_dtype",
    [torch.bfloat16, torch.float16, torch.float32],
    ids=["bf16", "fp16", "fp32"],
)
@pytest.mark.parametrize("sequence", [64, 70])
def test_log_input_dtypes_preserved(
    monkeypatch,
    log_dtype,
    sequence,
):
    """Exercise dtype preservation through grouped heads, padding, and the VJP."""
    monkeypatch.setenv("DEBUG_MODE", "1")
    geometry = (1, sequence, 4, 2, 31, 16, 64)
    reference = _run(reference_prefill, geometry, log_dtype=log_dtype)
    assert reference["grad_q"].dtype == log_dtype
    assert reference["grad_k"].dtype == log_dtype
    assert reference["output"].dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    "log_dtype",
    [torch.bfloat16, torch.float16, torch.float32],
    ids=["bf16", "fp16", "fp32"],
)
def test_log_inputs_preserve_sub_bf16_precision(log_prefill, log_dtype, precision_policy):
    """A BF16 downcast changes the scalar attention weight and its derivative."""

    def scalar(value, dtype):
        return torch.tensor([[[[value]]]], device="cuda", dtype=dtype)

    # FP16/FP32 retain this 0.25 log-weight; BF16 rounds both logs to +/-64.
    q_log = scalar(64.125, log_dtype).requires_grad_()
    k_log = scalar(-63.875, log_dtype).requires_grad_()
    value = scalar(1.0, torch.bfloat16).requires_grad_()
    gate = scalar(-0.25, torch.float32).squeeze(-1).requires_grad_()
    attention_mean = scalar(0.0, torch.float32).requires_grad_()
    attention_log = scalar(0.0, torch.float32).squeeze(-1).requires_grad_()
    output, state = log_prefill(
        q_log,
        k_log,
        value,
        gate,
        torch.ones_like(gate, dtype=torch.bool),
        attention_mean,
        attention_log,
        scale=1.0,
        output_final_state=True,
    )
    output.sum().backward()

    weight = torch.sigmoid(q_log.detach().double() + k_log.detach().double())
    derivative = weight * (1.0 - weight)
    eager_weight = (q_log.detach().float() + k_log.detach().float()).sigmoid()
    eager_derivative = eager_weight * (1 - eager_weight)
    precision_policy.assert_close(output.double(), weight, baseline=eager_weight.to(value.dtype), kind="forward")
    for actual, ref, low in (
        (q_log.grad, derivative, eager_derivative),
        (k_log.grad, derivative, eager_derivative),
        (value.grad, weight, eager_weight),
        (attention_mean.grad, 1 - weight, 1 - eager_weight),
        (attention_log.grad, -derivative.squeeze(-1), -eager_derivative.squeeze(-1)),
    ):
        precision_policy.assert_close(actual.double(), ref, baseline=low.to(actual.dtype), kind="backward")
    assert torch.count_nonzero(gate.grad) == 0
    torch.testing.assert_close(output, weight.to(torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(
        state.log_mass,
        k_log.detach()[:, 0].float(),
        rtol=0,
        atol=0,
    )
    tolerance = {torch.bfloat16: 1e-2, torch.float16: 1e-3, torch.float32: 1e-4}[
        log_dtype
    ]
    for tensor in (q_log, k_log):
        assert tensor.grad.dtype == log_dtype
        torch.testing.assert_close(
            tensor.grad.double(),
            derivative,
            rtol=tolerance,
            atol=1e-6,
        )
    torch.testing.assert_close(value.grad, weight.to(torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(gate.grad, torch.zeros_like(gate), rtol=0, atol=1e-7)
    torch.testing.assert_close(
        attention_mean.grad.double(),
        1.0 - weight,
        rtol=1e-4,
        atol=1e-6,
    )
    torch.testing.assert_close(
        attention_log.grad.double(),
        -derivative.squeeze(-1),
        rtol=1e-4,
        atol=1e-6,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    "geometry",
    RUNTIME_GEOMETRIES,
    ids=(
        "b1-t64-hq4-hs2-d16-v16",
        "b1-t64-hq8-hs4-d64-v64-one-tile",
        "b2-t128-hq8-hs4-d32-v32",
        "b4-t64-hq4-hs2-d16-v16",
        "b8-t64-hq4-hs2-d16-v16",
        "b3-t70-hq6-hs2-d31-v96",
        "b1-t4160-hq2-hs1-d8-v8",
    ),
)
def test_log_prefill_stream_consistency_across_shapes(
    geometry,
):
    device_index = torch.cuda.current_device()

    reference = _run(reference_prefill, geometry)

    non_default_stream = torch.cuda.Stream(device=device_index)
    streamed = _run(reference_prefill, geometry, stream=non_default_stream)
    _assert_close(streamed, reference)
    for name in reference:
        assert torch.equal(streamed[name], reference[name]), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    "structural_case",
    (
        "alpha-zero-beta-one",
        "alpha-zero-beta-zero",
        "mid-chunk-resets",
        "tiny-old-mass",
    ),
)
def test_log_prefill_stream_consistency_at_structural_zeros(
    structural_case,
):
    geometry = (1, 64, 4, 2, 16, 16, 64)
    reference = _run(
        reference_prefill,
        geometry,
        structural_case=structural_case,
    )
    streamed = _run(
        reference_prefill,
        geometry,
        structural_case=structural_case,
        stream=torch.cuda.Stream(),
    )
    _assert_close(streamed, reference)
    for name in reference:
        assert torch.equal(streamed[name], reference[name]), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("sequence", [16, 70])
@pytest.mark.parametrize("coordinates", ["ordinary", "extreme-log"])
def test_logstate_prefill_forward_and_gradients_match_independent_oracle(
    log_prefill,
    precision_policy,
    sequence,
    coordinates,
    ark_execution,
):
    """One accuracy contract, using the actual supplied inputs in both references."""
    _check_prefill_against_independent_oracle(
        log_prefill, precision_policy, sequence, coordinates, execution=ark_execution
    )


def _inputs(device='cpu', dtype=torch.bfloat16):
    q = torch.zeros(1, 1, 2, 7, device=device)
    k = torch.zeros(1, 1, 1, 7, device=device)
    v = torch.ones(1, 1, 1, 9, device=device, dtype=dtype)
    g = torch.zeros(1, 1, 1, device=device)
    r = torch.ones_like(g, dtype=torch.bool)
    tm = torch.zeros(1, 1, 2, 9, device=device)
    mass = torch.full((1, 1, 2), -torch.inf, device=device)
    return [q, k, v, g, r, tm, mass]


@pytest.mark.parametrize('debug', ['0', '1'])
@pytest.mark.parametrize('dtype', [torch.float16, torch.float64])
def test_unsupported_value_dtype_is_hard_error(monkeypatch, debug, dtype):
    monkeypatch.setenv('DEBUG_MODE', debug)
    with pytest.raises(TypeError, match='requires BF16 or FP32 values'):
        normalized_ark_log_feature_prefill(*_inputs(dtype=dtype), scale=1.)


@pytest.mark.parametrize('debug', ['0', '1'])
@pytest.mark.parametrize('value_dtype', [torch.bfloat16, torch.float32])
def test_cpu_is_hard_error(monkeypatch, debug, value_dtype):
    monkeypatch.setenv('DEBUG_MODE', debug)
    with pytest.raises(RuntimeError, match='SM90 CUDA'):
        normalized_ark_log_feature_prefill(*_inputs(dtype=value_dtype), scale=1.)


def test_fp64_log_coordinates_rejected_before_conversion():
    args = _inputs()
    args[0] = args[0].double()
    with pytest.raises(TypeError, match='log features'):
        normalized_ark_log_feature_prefill(*args, scale=1.)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_unsupported_architecture_rejected_before_launch(monkeypatch):
    monkeypatch.setattr(chunk_fwd, '_readout_sm_budget', lambda _: 0)
    with pytest.raises(RuntimeError, match='SM90 CUDA'):
        normalized_ark_log_feature_prefill(*_inputs('cuda'), scale=1.)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('log_dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('value_dtype', [
    torch.bfloat16,
    pytest.param(torch.float32, marks=pytest.mark.xfail(reason="FP32 values are outside the production mixed-precision regime")),
])
def test_public_matrix_forward_backward_and_compile(log_dtype, value_dtype):
    args = _inputs('cuda', dtype=value_dtype)
    args[:2] = [x.to(log_dtype) for x in args[:2]]
    args = [x.requires_grad_(x.is_floating_point()) for x in args]
    def run(*xs):
        return normalized_ark_log_feature_prefill(*xs, scale=1., strict_positive=False)
    expected = run(*args)
    grads = torch.autograd.grad(expected.sum(), [x for x in args if x.requires_grad])
    compiled = torch.compile(run, fullgraph=True)
    actual = compiled(*args)
    assert actual.dtype == value_dtype
    got = torch.autograd.grad(actual.sum(), [x for x in args if x.requires_grad])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, torch.ones_like(actual), rtol=0, atol=0)
    for a, b in zip(got, grads):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('coordinates', ['ordinary', 'extreme-log'])
@pytest.mark.parametrize('geometry', [
    (1, 2, 2, 128, 64), (1, 4, 2, 128, 64), (1, 6, 2, 31, 96),
    (1, 7, 1, 128, 64), (1, 8, 1, 128, 64), (1, 9, 1, 128, 64),
    (1, 8, 1, 127, 64), (1, 8, 1, 129, 64),
    (1, 8, 1, 128, 63), (1, 8, 1, 128, 65),
])
def test_logstate_prefill_and_matrix_adapter_match_oracle_across_shapes(precision_policy, coordinates, geometry):
    from tests.ops.ark_prefill_test_utils import matrix_prefill_with_recomputed_state
    # This geometry was public-only; the other nine existed in both suites.
    additional = (() if geometry == (1, 4, 2, 128, 64)
                  else (matrix_prefill_with_recomputed_state,))
    _check_prefill_against_independent_oracle(
        normalized_ark_log_feature_prefill,
        precision_policy, 70, coordinates, geometry=geometry,
        additional_prefills=additional,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
def test_fused_logstate_autograd_keeps_cancellation_finite():
    B, T, HS, HQ, K, V = 1, 128, 1, 2, 16, 16
    generator = torch.Generator().manual_seed(22529)
    q = (0.1 + torch.rand((B, T, HQ, K), generator=generator)).to(
        device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    k = (0.1 + torch.rand((B, T, HS, K), generator=generator)).to(
        device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    v = torch.randn((B, T, HS, V), generator=generator).to(
        device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    raw_gate = (-0.05 * torch.rand((B, T, HS), generator=generator)).cuda()
    raw_gate.requires_grad_()
    route = torch.rand((B, T, HS), generator=generator).cuda() > 0.35
    # Keep the attention branch present everywhere so rows preceding the first
    # routed linear source remain valid blend rows.
    attention_mean = torch.randn((B, T, HQ, V), generator=generator).to(
        device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    attention_log = torch.randn((B, T, HQ), generator=generator).cuda()
    attention_log.requires_grad_()
    upstream = torch.randn((B, T, HQ, V), generator=generator).to(
        device="cuda", dtype=torch.bfloat16
    )
    scale = 0.25

    output = structural_zero_log_prefill(
        q,
        k,
        v,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=scale,
    )
    output.backward(upstream)
    actual = (q.grad, k.grad, v.grad, raw_gate.grad, attention_mean.grad, attention_log.grad)

    assert torch.isfinite(output).all()
    for got in actual:
        assert got is not None and torch.isfinite(got).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
@pytest.mark.parametrize("storage_dtype", [torch.bfloat16])
def test_fused_logstate_validates_gradient_after_storage_cast(
    monkeypatch, storage_dtype
):
    B, T, H, K, V = 1, 64, 1, 4, 4
    q = torch.ones(
        (B, T, H, K), device="cuda", dtype=storage_dtype, requires_grad=True
    )
    k = torch.ones_like(q, requires_grad=True)
    v = torch.ones(
        (B, T, H, V), device="cuda", dtype=storage_dtype, requires_grad=True
    )
    raw_gate = torch.zeros(
        (B, T, H), device="cuda", dtype=torch.float32, requires_grad=True
    )
    route = torch.ones((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = torch.zeros(
        (B, T, H, V), device="cuda", dtype=storage_dtype, requires_grad=True
    )
    attention_log = torch.zeros(
        (B, T, H), device="cuda", dtype=torch.float32, requires_grad=True
    )

    def finite_fp32_but_storage_overflow(*args, **kwargs):
        huge = torch.finfo(torch.float32).max
        return (
            torch.zeros_like(kwargs["q_log"], dtype=torch.float32),
            torch.zeros_like(args[0], dtype=torch.float32),
            torch.full_like(args[1], huge, dtype=torch.float32),
            torch.zeros_like(kwargs["raw_gate"]),
        )

    monkeypatch.setattr(
        "fla.ops.ark.log_state_recurrence.chunk.chunk_log_state_gla_bwd",
        finite_fp32_but_storage_overflow,
    )
    captured = {}

    def capture_async_validation(values, message):
        captured["values"] = values
        captured["message"] = message
        return values

    monkeypatch.setattr(
        "fla.ops.ark.log_state_recurrence.chunk._assert_finite_tensors_async",
        capture_async_validation,
    )
    output = structural_zero_log_prefill(
        q,
        k,
        v,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=0.5,
    )
    output.sum().backward()

    values = captured["values"]
    assert "non-finite storage gradient" in captured["message"]
    assert values[0].dtype == torch.float32
    assert values[1].dtype == torch.float32
    assert values[2].dtype == storage_dtype
    assert torch.isfinite(values[0]).all()
    assert torch.isinf(values[2]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
@pytest.mark.parametrize("requires_grad", [False, True])
def test_fused_logstate_rejects_nonfinite_bf16_storage_output(monkeypatch, requires_grad):
    monkeypatch.setenv("DEBUG_MODE", "1")
    B, T, H, K, V = 1, 64, 1, 4, 4
    q = torch.ones((B, T, H, K), device="cuda", dtype=torch.bfloat16)
    q.requires_grad_(requires_grad)
    k = torch.ones_like(q)
    v = torch.zeros((B, T, H, V), device="cuda", dtype=torch.bfloat16)
    raw_gate = torch.zeros((B, T, H), device="cuda", dtype=torch.float32)
    route = torch.zeros((B, T, H), device="cuda", dtype=torch.bool)
    # Finite in FP32 but above BF16's maximum.
    attention_mean = torch.full(
        (B, T, H, V),
        torch.finfo(torch.float32).max,
        device="cuda",
        dtype=torch.float32,
    )
    attention_log = torch.zeros((B, T, H), device="cuda", dtype=torch.float32)

    def synchronous_validation(values, message):
        if not all(bool(torch.isfinite(value).all()) for value in values):
            raise RuntimeError(message)
        return values

    monkeypatch.setattr(
        "fla.ops.ark.log_state_recurrence.chunk._assert_finite_tensors_async",
        synchronous_validation,
    )
    with pytest.raises(RuntimeError, match="non-finite storage output"):
        structural_zero_log_prefill(
            q,
            k,
            v,
            raw_gate,
            route,
            attention_mean,
            attention_log,
            scale=0.5,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
@pytest.mark.parametrize(
    ("feature_dtype", "value_dtype"),
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
    ],
)
def test_fused_logstate_routed_gqa_matches_independent_fp64_autograd(
    precision_policy,
    feature_dtype,
    value_dtype,
):
    B, T, HS, HQ, K, V = 1, 128, 2, 4, 4, 4
    generator = torch.Generator().manual_seed(22531)
    q = (0.1 + torch.rand((B, T, HQ, K), generator=generator)).to(
        device="cuda", dtype=feature_dtype
    ).requires_grad_()
    k = (0.1 + torch.rand((B, T, HS, K), generator=generator)).to(
        device="cuda", dtype=feature_dtype
    ).requires_grad_()
    v = torch.randn((B, T, HS, V), generator=generator).to(
        device="cuda", dtype=value_dtype
    ).requires_grad_()
    raw_gate = (-0.05 * torch.rand((B, T, HS), generator=generator)).cuda()
    raw_gate.requires_grad_()
    route = torch.rand((B, T, HS), generator=generator).cuda() > 0.4
    route[:, 0] = True
    attention_mean = torch.randn((B, T, HQ, V), generator=generator).to(
        device="cuda", dtype=value_dtype
    ).requires_grad_()
    attention_log = torch.randn((B, T, HQ), generator=generator).cuda()
    attention_log.requires_grad_()
    upstream = torch.randn((B, T, HQ, V), generator=generator).to(
        device="cuda", dtype=value_dtype
    )
    scale = 0.25

    output = structural_zero_log_prefill(
        q, k, v, raw_gate, route, attention_mean, attention_log, scale=scale
    )
    output.backward(upstream)
    actual = (q.grad, k.grad, v.grad, raw_gate.grad, attention_mean.grad, attention_log.grad)

    q64 = q.detach().double().requires_grad_(True)
    k64 = k.detach().double().requires_grad_(True)
    v64 = v.detach().double().requires_grad_(True)
    gate64 = raw_gate.detach().double().requires_grad_(True)
    attention_mean64 = attention_mean.detach().double().requires_grad_(True)
    attention_log64 = attention_log.detach().double().requires_grad_(True)
    route64 = route.double()
    grouped_q = q64.reshape(B, T, HS, HQ // HS, K)
    routed_k = k64 * route64[..., None]
    routed_v = v64 * route64[..., None]
    score = torch.einsum("btsgk,busk->btsgu", grouped_q, routed_k)
    index = torch.arange(T, device="cuda")
    causal = index[:, None] >= index[None, :]
    present = causal[None, :, None, None, :] & (score > 0)
    safe_score = torch.where(present, score, torch.ones_like(score))
    global_gate = torch.cumsum(gate64, dim=1)
    log_weight = (
        torch.log(safe_score)
        + global_gate[:, :, :, None, None]
        - global_gate.permute(0, 2, 1)[:, None, :, None, :]
        + math.log(scale)
    )
    log_weight = torch.where(
        present, log_weight, torch.full_like(log_weight, -torch.inf)
    )
    linear_log = torch.logsumexp(log_weight, dim=-1)
    probability = torch.where(
        present,
        torch.exp(log_weight - linear_log[..., None]),
        torch.zeros_like(log_weight),
    )
    linear_mean = torch.einsum(
        "btsgu,busv->btsgv", probability, routed_v
    ).reshape(B, T, HQ, V)
    linear_log = linear_log.reshape(B, T, HQ)
    total_log = torch.logaddexp(linear_log, attention_log64)
    reference = (
        torch.exp(linear_log - total_log)[..., None] * linear_mean
        + torch.exp(attention_log64 - total_log)[..., None] * attention_mean64
    )
    torch.sum(reference * upstream.double()).backward()
    expected = (q64.grad, k64.grad, v64.grad, gate64.grad, attention_mean64.grad, attention_log64.grad)

    from tests.ark_low_precision_baseline import eager_log_feature_prefill
    low_inputs = tuple(x.detach().requires_grad_() for x in (q, k, v, raw_gate, attention_mean, attention_log))
    low = eager_log_feature_prefill(low_inputs[0].float().log(), low_inputs[1].float().log(),
                                   *low_inputs[2:4], route, *low_inputs[4:], scale=scale)
    low_grads = torch.autograd.grad(low, low_inputs, upstream)
    precision_policy.assert_close(output.double(), reference, baseline=low, kind="forward")
    for got, want, base in zip(actual, expected, low_grads):
        precision_policy.assert_close(got.double(), want, baseline=base, kind="backward")
    torch.testing.assert_close(output.double(), reference, rtol=2e-2, atol=2e-2)
    assert torch.equal(k.grad[~route], torch.zeros_like(k.grad[~route]))
    assert torch.equal(v.grad[~route], torch.zeros_like(v.grad[~route]))
    tolerances = (
        (2e-2, 2e-2),
        (2e-2, 2e-2),
        (2e-2, 2e-2),
        (1e-2, 1e-2),
        (2e-2, 2e-2),
        (1e-2, 1e-2),
    )
    for got, want, (rtol, atol) in zip(actual, expected, tolerances):
        assert got is not None and torch.isfinite(got).all()
        torch.testing.assert_close(got.double(), want, rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
def test_fused_logstate_mixed_fp32_features_bf16_values():
    B, T, H, K, V = 1, 64, 1, 4, 4
    q = torch.ones(
        (B, T, H, K), device="cuda", dtype=torch.float32, requires_grad=True
    )
    k = torch.ones_like(q, requires_grad=True)
    v = torch.randn(
        (B, T, H, V), device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    raw_gate = torch.zeros(
        (B, T, H), device="cuda", dtype=torch.float32, requires_grad=True
    )
    route = torch.ones((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = torch.randn(
        (B, T, H, V), device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    attention_log = torch.zeros(
        (B, T, H), device="cuda", dtype=torch.float32, requires_grad=True
    )

    output = structural_zero_log_prefill(
        q,
        k,
        v,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale=0.5,
    )
    assert output.dtype == torch.bfloat16
    output.float().square().mean().backward()
    tensors = (
        output,
        q.grad,
        k.grad,
        v.grad,
        raw_gate.grad,
        attention_mean.grad,
        attention_log.grad,
    )
    assert all(value is not None and torch.isfinite(value).all() for value in tensors)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('sequence', [1, 70, 193])
@pytest.mark.parametrize('coordinates', ['ordinary', 'extreme-log'])
@pytest.mark.parametrize("value_dtype", [
    pytest.param(torch.float32, marks=pytest.mark.xfail(
        reason="FP32 value inputs are outside the BF16 production path", strict=False,
    )),
    torch.bfloat16,
])
def test_logstate_prefill_fp32_forward_and_gradients_match_independent_oracle(precision_policy, sequence, coordinates, value_dtype):
    from tests.ops.ark_prefill_test_utils import _check_prefill_against_independent_oracle
    _check_prefill_against_independent_oracle(
        normalized_ark_log_feature_prefill,
        precision_policy, sequence, coordinates, geometry=(1, 4, 2, 31, 17),
        value_dtype=value_dtype,
    )



@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('mode', ['reset', 'constant', 'empty', 'absent', 'extreme'])
@pytest.mark.parametrize("value_dtype", [
    pytest.param(torch.float32, marks=pytest.mark.xfail(
        reason="FP32 value inputs are outside the BF16 production path", strict=False,
    )),
    torch.bfloat16,
])
def test_fp32_matrix_edge_values_and_gradients(precision_policy, mode, value_dtype):
    from tests.ops.test_ark_matrix_training import run_case
    run_case(129, 4, 2, 128, 128, mode, precision_policy,
             value_dtype=value_dtype)



@triton.jit(do_not_specialize=["N", "T"])
def _matrix_blend_vjp_kernel(
    TL,
    SHIFT,
    DEN,
    GO,
    LU,
    TU,
    TR,
    V: tl.constexpr,
    BV: tl.constexpr,
    LS: tl.constexpr,
    N,
    BQ: tl.constexpr,
    Exponent=None, T=1,HQ:tl.constexpr=1,HS:tl.constexpr=1,
):
    row = tl.program_id(0).to(tl.int64) * BQ + tl.arange(0, BQ)
    d = tl.arange(0, BV)
    den, shift = tl.load(DEN + row, row < N, 0.0), tl.load(SHIFT + row, row < N, 0.0)
    _blend_gradient_rows(TL,GO,LU,TU,TR,Exponent,row,den,shift,V,BV,LS,N,T,HQ,HS)


def matrix_blend_vjp(attention_log, shift, den, grad, scale, need_linear=True, need_attention=True, need_log=True, value_exponent=None):
    """Return recurrent-mean, attention-mean and attention-log cotangents.

    Recurrent score centering is fused into the matrix backward kernels.
    """
    lu = torch.empty_like(grad,dtype=torch.float32 if value_exponent is not None else grad.dtype) if need_linear else None
    tu = torch.empty_like(grad,dtype=torch.float32 if value_exponent is not None else grad.dtype) if need_attention else None
    tr_ = torch.empty_like(shift) if need_log else None
    dim = grad.shape[-1]
    rows = max(1, 256 // triton.next_power_of_2(dim))
    _matrix_blend_vjp_kernel[(host_cdiv(shift.numel(), rows),)](
        attention_log,
        shift,
        den,
        grad,
        lu,
        tu,
        tr_,
        dim,
        triton.next_power_of_2(dim),
        math.log(scale),
        shift.numel(),
        rows,
        num_warps=4, Exponent=value_exponent,T=grad.shape[1] if value_exponent is not None else 1,HQ=grad.shape[2] if value_exponent is not None else 1,HS=value_exponent.numel()//grad.shape[0] if value_exponent is not None else 1,
    )
    return lu, tu, tr_


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("scale", [0.125, 1.0, 8.0])
def test_blend_backward_preserves_log_offsets_and_tiny_mass(scale, precision_policy):
    shift = torch.tensor([-1000., 1000., 87.4, 0., 0., 0.], device="cuda")
    tall = torch.tensor([-1001., 999., -0.35, 90., -float("inf"), 0.], device="cuda")
    den = torch.tensor([2., 2., 1.6, 2., 1., 0.], device="cuda")
    grad = torch.tensor([1., -2., 4., -0.5], device="cuda").expand(6, 4).contiguous()
    actual = matrix_blend_vjp(tall, shift, den, grad, scale)[:2]

    def reference(dtype):
        left = shift.to(dtype) + den.to(dtype).log() + torch.tensor(scale, device="cuda", dtype=dtype).log()
        weights = torch.stack((left, tall.to(dtype)), -1).softmax(-1)
        return tuple(weights[:, i, None] * grad.to(dtype) for i in range(2))

    expected, baseline = reference(torch.float64), reference(torch.float32)
    for value, oracle, low in zip(actual, expected, baseline):
        precision_policy.assert_close(value.double(), oracle, baseline=low.double(), kind="backward")
        # Tiny positive branch mass must not become an identically zero VJP.
        assert torch.all(value[oracle.abs() > torch.finfo(torch.float32).tiny] != 0)
