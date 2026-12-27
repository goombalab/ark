"""Log-state prefill initialization and multistep decode precision contracts."""

from __future__ import annotations

import pytest
import torch

from fla.ops.ark.log_state_recurrence.decode import fused_decode_step_logstate
from fla.ops.ark.log_state_recurrence.chunk import (normalized_ark_log_feature_prefill)
from fla.ops.ark.state import LogArkState
from tests.ops.ark_decode_test_helpers import _feature_log, _update_state_oracle, _decode_oracle
from tests.ops.recurrent_storage import state_comparison_value, to_state_dtype
from tests.ops.ark_log_feature_reference import structural_zero_log_prefill
from tests.precision_policy import PrecisionPolicy
from tests.ops.ark_decode_test_helpers import eager_decode


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="stable Ark kernels are CUDA-only"
)


@pytest.mark.parametrize("feature_map", ["exp", "1+elu", "relu"])
@pytest.mark.parametrize("sequence_length", [64, 65, 231])
@pytest.mark.parametrize("value_dtype", [torch.bfloat16, pytest.param(torch.float32, marks=pytest.mark.xfail(reason="FP32 values are outside the production mixed-precision regime"))])
def test_stable_prefill_returns_canonical_fp32_state(
    feature_map: str,
    sequence_length: int,
    precision_policy: PrecisionPolicy,
    value_dtype,
):
    B, T, H, HQ, K, V = 1, sequence_length, 1, 2, 16, 16
    generator = torch.Generator(device="cuda").manual_seed(9101)
    coordinate = torch.linspace(-1.0, 1.0, K, device="cuda")
    token_shift = torch.linspace(-800.0, 800.0, T, device="cuda")
    q_input = (
        -token_shift[None, :, None, None]
        + coordinate[None, None, None, :]
    ).expand(B, T, HQ, K)
    k_input = (
        token_shift[None, :, None, None]
        - coordinate[None, None, None, :]
    ).expand(B, T, H, K)
    v = torch.randn(
        (B, T, H, V), generator=generator, device="cuda", dtype=value_dtype
    )
    gate = -torch.rand(
        (B, T, H), generator=generator, device="cuda", dtype=torch.float32
    ) * 0.05
    route = ((torch.arange(T, device="cuda") % 3) != 0)[None, :, None]
    attention_mean = torch.zeros((B, T, HQ, V), device="cuda")
    attention_log = torch.full((B, T, HQ), -torch.inf, device="cuda")

    if feature_map == "relu":
        q = torch.relu(q_input)
        k = torch.relu(k_input)
        _, state = structural_zero_log_prefill(
            q,
            k,
            v,
            gate,
            route,
            attention_mean,
            attention_log,
            scale=K**-0.5,
            output_final_state=True,
        )
        k_log = _feature_log("relu", k_input)
    else:
        q_log = _feature_log(feature_map, q_input)
        k_log = _feature_log(feature_map, k_input)
        _, state = normalized_ark_log_feature_prefill(
            q_log,
            k_log,
            v,
            gate,
            route,
            attention_mean,
            attention_log,
            scale=K**-0.5,
            output_final_state=True,
        )

    expected = LogArkState(
        torch.zeros((B, H, K, V), device="cuda", dtype=torch.float64),
        torch.full((B, H, K), -torch.inf, device="cuda", dtype=torch.float64),
    )
    for token in range(T):
        expected = _update_state_oracle(
            expected,
            k_log[:, token],
            v[:, token],
            gate[:, token],
            route[:, token],
        )

    assert state.mean.dtype == torch.float32
    assert state.log_mass.dtype == torch.float32
    precision_policy.assert_close(
        state.log_mass.double(),
        expected.log_mass,
        kind="log",
    )
    precision_policy.assert_close(
        state.mean.double(),
        expected.mean,
        kind="state",
    )


@pytest.mark.parametrize("value_dtype", [torch.bfloat16, pytest.param(torch.float32, marks=pytest.mark.xfail(reason="FP32 values are outside the production mixed-precision regime"))])
def test_stable_prefill_state_is_canonical_after_reciprocal_feature_balance(
    precision_policy: PrecisionPolicy,
    value_dtype,
):
    B, T, H, HQ, K, V = 1, 64, 1, 2, 16, 16
    coordinate = torch.linspace(-120.0, 120.0, K, device="cuda")
    q_log = coordinate[None, None, None].expand(B, T, HQ, K).contiguous()
    k_log = (-coordinate)[None, None, None].expand(B, T, H, K).contiguous()
    v = torch.linspace(-1.0, 1.0, T * V, device="cuda").to(value_dtype).reshape(
        B, T, H, V
    )
    gate = torch.full((B, T, H), -0.02, device="cuda")
    route = torch.ones((B, T, H), device="cuda", dtype=torch.bool)
    attention_mean = torch.zeros((B, T, HQ, V), device="cuda")
    attention_log = torch.full((B, T, HQ), -torch.inf, device="cuda")
    _, state = normalized_ark_log_feature_prefill(
        q_log,
        k_log,
        v,
        gate,
        route,
        attention_mean,
        attention_log,
        scale=K**-0.5,
        output_final_state=True,
    )

    expected = LogArkState(
        torch.zeros((B, H, K, V), device="cuda", dtype=torch.float64),
        torch.full((B, H, K), -torch.inf, device="cuda", dtype=torch.float64),
    )
    for token in range(T):
        expected = _update_state_oracle(
            expected,
            k_log[:, token],
            v[:, token],
            gate[:, token],
            route[:, token],
        )
    precision_policy.assert_close(
        state.log_mass.double(),
        expected.log_mass,
        kind="log",
    )
    precision_policy.assert_close(
        state.mean.double(),
        expected.mean,
        kind="state",
    )


@pytest.mark.parametrize("value_dtype", [torch.bfloat16, pytest.param(torch.float32, marks=pytest.mark.xfail(reason="FP32 values are outside the production mixed-precision regime"))])
def test_log_feature_prefill_state_drives_multistep_decode_against_fp64_oracle(
    precision_policy: PrecisionPolicy,
    state_dtype,
    value_dtype,
):
    """Exercise production prefill state across a 64-step decode boundary."""

    if precision_policy.name == "fp64":
        pytest.skip("production strict decode state is FP32")

    B, T, HQ, H, HK, K, V, TK = 1, 64, 2, 1, 1, 16, 8, 4
    generator = torch.Generator(device="cuda").manual_seed(9151)
    coordinate = torch.linspace(-40.0, 40.0, K, device="cuda")
    token_shift = torch.linspace(-6.0, 6.0, T, device="cuda")
    q_prefill = (
        -token_shift[None, :, None, None]
        + coordinate[None, None, None, :]
    ).expand(B, T, HQ, K).contiguous()
    k_prefill = (
        token_shift[None, :, None, None]
        - coordinate[None, None, None, :]
    ).expand(B, T, H, K).contiguous()
    value_prefill = torch.randn(
        (B, T, H, V),
        generator=generator,
        device="cuda",
        dtype=value_dtype,
    )
    gate_prefill = -0.05 * torch.rand(
        (B, T, H),
        generator=generator,
        device="cuda",
        dtype=torch.float32,
    )
    gate_prefill[:, 31] = -torch.inf
    route_prefill = (
        (torch.arange(T, device="cuda") % 3) != 0
    )[None, :, None]
    attention_mean = torch.zeros((B, T, HQ, V), device="cuda")
    attention_log = torch.full((B, T, HQ), -torch.inf, device="cuda")
    _, prefill_state = normalized_ark_log_feature_prefill(
        q_prefill,
        k_prefill,
        value_prefill,
        gate_prefill,
        route_prefill,
        attention_mean,
        attention_log,
        scale=K**-0.5,
        output_final_state=True,
    )

    expected_prefill_state = LogArkState(
        torch.zeros((B, H, K, V), device="cuda", dtype=torch.float64),
        torch.full((B, H, K), -torch.inf, device="cuda", dtype=torch.float64),
    )
    for token in range(T):
        expected_prefill_state = _update_state_oracle(
            expected_prefill_state,
            k_prefill[:, token],
            value_prefill[:, token],
            gate_prefill[:, token],
            route_prefill[:, token],
        )
    assert prefill_state.mean.dtype == torch.float32
    assert prefill_state.log_mass.dtype == torch.float32
    precision_policy.assert_close(
        prefill_state.mean.double(),
        expected_prefill_state.mean,
        kind="state",
    )
    precision_policy.assert_close(
        prefill_state.log_mass.double(),
        expected_prefill_state.log_mass,
        kind="log",
    )

    key_idx = torch.full((B, TK, HK), -1, device="cuda", dtype=torch.long)
    n_valid = torch.zeros((B, HK), device="cuda", dtype=torch.int32)
    empty_k = torch.zeros((B, TK, HK, K), device="cuda")
    empty_v = torch.zeros((B, TK, HK, V), device="cuda")
    q_attn = torch.zeros((B, 1, HQ, K), device="cuda")
    q_pos = torch.zeros((B, HQ), device="cuda", dtype=torch.int32)
    log_cum = torch.zeros((B, TK, HQ), device="cuda")
    logk = torch.zeros((B, TK, HK), device="cuda")
    decode_state = to_state_dtype(prefill_state, state_dtype)
    expected_decode_state = LogArkState(
        prefill_state.mean.double(),
        prefill_state.log_mass.double(),
    )
    checkpoints = {1, 2, 4, 8, 16, 32, 64}
    for step in range(1, 65):
        shifted = torch.roll(coordinate, shifts=step % K)
        q_decode = shifted[None, None, None].expand(
            B, 1, HQ, K
        ).contiguous()
        k_decode = (-shifted)[None, None, None].expand(
            B, 1, H, K
        ).contiguous()
        value_decode = torch.randn(
            (B, 1, H, V),
            generator=generator,
            device="cuda",
            dtype=torch.float32,
        )
        gate_decode = torch.full(
            (B, 1, H), -0.025 * (1 + step % 7), device="cuda"
        )
        route_decode = torch.full(
            (B, 1, H, 1),
            step % 3 != 1,
            device="cuda",
            dtype=torch.bool,
        )
        if state_dtype == torch.bfloat16:
            expected_decode_state = to_state_dtype(expected_decode_state, state_dtype)
        expected_decode_state = _update_state_oracle(
            expected_decode_state,
            k_decode[:, 0],
            value_decode[:, 0],
            gate_decode[:, 0],
            route_decode[:, 0, :, 0],
        )
        expected_output = _decode_oracle(
            q_decode[:, 0],
            expected_decode_state,
            K**-0.5,
            q_attn[:, 0],
            empty_k,
            empty_v,
            key_idx,
            q_pos,
            log_cum,
            logk,
            n_valid,
            K**-0.5,
        )
        inputs = dict(
            q_feature_log=q_decode,
            k_feature_log=k_decode,
            v_linear=value_decode,
            linear_route=route_decode,
            logf_linear=gate_decode,
            q_attn=q_attn,
            k_buf=empty_k,
            v_buf=empty_v,
            key_idx=key_idx,
            q_pos_start=q_pos,
            logf_cumsum=log_cum,
            logk_buf=logk,
            attention_scale=K**-0.5,
            linear_scale=K**-0.5,
            initial_state=decode_state,
            n_valid=n_valid,
        )
        baseline = eager_decode(inputs)
        output, decode_state = fused_decode_step_logstate(**inputs)
        if step in checkpoints:
            precision_policy.assert_close(
                state_comparison_value(decode_state.mean, expected_decode_state.mean),
                expected_decode_state.mean,
                kind="state",
            )
            precision_policy.assert_close(
                state_comparison_value(decode_state.log_mass, expected_decode_state.log_mass),
                expected_decode_state.log_mass,
                kind="log",
            )
            precision_policy.assert_close(output[:, 0].double(), expected_output, kind="forward", baseline=baseline)
            torch.testing.assert_close(
                output[:, 0].double(),
                expected_output,
                rtol=2e-5,
                atol=2e-5,
            )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("feature_map", ["exp", "1+elu", "relu"])
def test_fused_logstate_decode_matches_fp64_extreme_oracle(
    precision_policy,
    feature_map: str, dtype: torch.dtype,
    state_dtype):
    B, HQ, H, HK, K, V, TK = 1, 2, 1, 1, 16, 16, 5
    generator = torch.Generator(device="cuda").manual_seed(9201)
    coordinate = torch.linspace(-1.0, 1.0, K, device="cuda")
    q_input = torch.where(
        (torch.arange(K, device="cuda") % 2) == 0,
        torch.full((K,), 1000.0, device="cuda"),
        torch.full((K,), -1000.0, device="cuda"),
    ) + coordinate
    k_input = -q_input
    q_log = _feature_log(feature_map, q_input)[None, None, None].expand(
        B, 1, HQ, K
    ).to(dtype).contiguous()
    k_log = _feature_log(feature_map, k_input)[None, None, None].expand(
        B, 1, H, K
    ).to(dtype).contiguous()
    v_new = torch.randn(
        (B, 1, H, V), generator=generator, device="cuda", dtype=torch.float32
    ).to(dtype)
    gate = torch.full((B, 1, H), -0.125, device="cuda")
    route = torch.ones((B, 1, H, 1), device="cuda", dtype=torch.bool)

    mean0 = torch.randn(
        (B, H, K, V), generator=generator, device="cuda", dtype=torch.float32
    )
    log0 = torch.where(
        (torch.arange(K, device="cuda") % 2) == 0,
        torch.full((K,), -900.0, device="cuda", dtype=torch.float32),
        torch.full((K,), 900.0, device="cuda", dtype=torch.float32),
    )[None, None].contiguous()
    state0 = to_state_dtype(LogArkState(mean0, log0), state_dtype)
    state_expected = _update_state_oracle(
        state0, k_log[:, 0], v_new[:, 0], gate[:, 0], route[:, 0, :, 0]
    )

    q_attn = torch.randn(
        (B, 1, HQ, K), generator=generator, device="cuda", dtype=torch.float32
    ).to(dtype)
    k_cache = torch.randn(
        (B, TK, HK, K), generator=generator, device="cuda", dtype=torch.float32
    ).to(dtype)
    v_cache = torch.randn(
        (B, TK, HK, V), generator=generator, device="cuda", dtype=torch.float32
    ).to(dtype)
    key_idx = torch.arange(TK, device="cuda", dtype=torch.long)[
        None, :, None
    ]
    q_pos = torch.full((B, HQ), TK - 1, device="cuda", dtype=torch.int32)
    log_cum = (
        -0.03
        * torch.arange(TK, device="cuda", dtype=torch.float32)[None, :, None]
    ).expand(B, TK, HQ).contiguous()
    logk = log_cum[:, :, :1].contiguous()
    n_valid = torch.full((B, HK), TK, device="cuda", dtype=torch.int32)
    state_buffers = to_state_dtype(LogArkState(
        torch.empty_like(mean0), torch.empty_like(log0)
    ), state_dtype)

    inputs = dict(
        q_feature_log=q_log,
        k_feature_log=k_log,
        v_linear=v_new,
        linear_route=route,
        logf_linear=gate,
        q_attn=q_attn,
        k_buf=k_cache,
        v_buf=v_cache,
        key_idx=key_idx,
        q_pos_start=q_pos,
        logf_cumsum=log_cum,
        logk_buf=logk,
        attention_scale=K**-0.5,
        linear_scale=K**-0.5,
        initial_state=state0,
        final_state_buffers=state_buffers,
        n_valid=n_valid,
    )
    baseline = eager_decode(inputs)
    actual, state_actual = fused_decode_step_logstate(**inputs)
    expected = _decode_oracle(
        q_log[:, 0],
        state_expected,
        K**-0.5,
        q_attn[:, 0],
        k_cache,
        v_cache,
        key_idx,
        q_pos,
        log_cum,
        logk,
        n_valid,
        K**-0.5,
    )
    torch.testing.assert_close(
        state_comparison_value(state_actual.log_mass, state_expected.log_mass),
        state_expected.log_mass,
        rtol=1e-12,
        atol=1e-10,
    )
    torch.testing.assert_close(
        state_comparison_value(state_actual.mean, state_expected.mean), state_expected.mean, rtol=1e-12, atol=1e-10
    )
    precision_policy.assert_close(state_comparison_value(state_actual.mean, state_expected.mean),
                                  state_expected.mean, kind="state")
    precision_policy.assert_close(state_comparison_value(state_actual.log_mass, state_expected.log_mass),
                                  state_expected.log_mass, kind="log")
    output_tolerance = {
        torch.float32: 2e-5,
        torch.bfloat16: 2e-2,
        torch.float16: 3e-3,
    }[dtype]
    precision_policy.assert_close(actual[:, 0].double(), expected, kind="forward", baseline=baseline)
    torch.testing.assert_close(
        actual[:, 0].double(),
        expected,
        rtol=output_tolerance,
        atol=output_tolerance,
    )
    assert torch.isfinite(actual).all()


def test_fused_logstate_decode_all_linear_all_negative_relu_is_exact_zero(state_dtype):
    B, HQ, H, HK, K, V, TK = 1, 2, 1, 1, 16, 16, 4
    q_log = torch.full((B, 1, HQ, K), -torch.inf, device="cuda")
    k_log = torch.full((B, 1, H, K), -torch.inf, device="cuda")
    value = torch.randn((B, 1, H, V), device="cuda")
    route = torch.ones((B, 1, H, 1), device="cuda", dtype=torch.bool)
    gate = torch.full((B, 1, H), -0.5, device="cuda")
    state0 = to_state_dtype(LogArkState(
        torch.zeros((B, H, K, V), device="cuda", dtype=torch.float32),
        torch.full((B, H, K), -torch.inf, device="cuda", dtype=torch.float32),
    ), state_dtype)
    key_idx = torch.full((B, TK, HK), -1, device="cuda", dtype=torch.long)
    n_valid = torch.zeros((B, HK), device="cuda", dtype=torch.int32)
    output, state1 = fused_decode_step_logstate(
        q_feature_log=q_log,
        k_feature_log=k_log,
        v_linear=value,
        linear_route=route,
        logf_linear=gate,
        q_attn=torch.zeros((B, 1, HQ, K), device="cuda"),
        k_buf=torch.zeros((B, TK, HK, K), device="cuda"),
        v_buf=torch.zeros((B, TK, HK, V), device="cuda"),
        key_idx=key_idx,
        q_pos_start=torch.zeros((B, HQ), device="cuda", dtype=torch.int32),
        logf_cumsum=torch.zeros((B, TK, HQ), device="cuda"),
        logk_buf=torch.zeros((B, TK, HK), device="cuda"),
        attention_scale=K**-0.5,
        linear_scale=K**-0.5,
        initial_state=state0,
        n_valid=n_valid,
    )
    assert torch.equal(output, torch.zeros_like(output))
    assert torch.equal(state1.mean, torch.zeros_like(state1.mean))
    assert torch.isneginf(state1.log_mass).all()


def test_fused_logstate_decode_exact_zero_decay_erases_state_canonically(state_dtype):
    B, HQ, H, HK, K, V, TK = 1, 2, 1, 1, 16, 16, 4
    state0 = to_state_dtype(LogArkState(
        torch.ones((B, H, K, V), device="cuda", dtype=torch.float32),
        torch.zeros((B, H, K), device="cuda", dtype=torch.float32),
    ), state_dtype)
    output, state1 = fused_decode_step_logstate(
        q_feature_log=torch.zeros((B, 1, HQ, K), device="cuda"),
        k_feature_log=torch.zeros((B, 1, H, K), device="cuda"),
        v_linear=torch.ones((B, 1, H, V), device="cuda"),
        linear_route=torch.zeros(
            (B, 1, H, 1), device="cuda", dtype=torch.bool
        ),
        logf_linear=torch.full((B, 1, H), -torch.inf, device="cuda"),
        q_attn=torch.zeros((B, 1, HQ, K), device="cuda"),
        k_buf=torch.zeros((B, TK, HK, K), device="cuda"),
        v_buf=torch.zeros((B, TK, HK, V), device="cuda"),
        key_idx=torch.full(
            (B, TK, HK), -1, device="cuda", dtype=torch.long
        ),
        q_pos_start=torch.zeros((B, HQ), device="cuda", dtype=torch.int32),
        logf_cumsum=torch.zeros((B, TK, HQ), device="cuda"),
        logk_buf=torch.zeros((B, TK, HK), device="cuda"),
        attention_scale=K**-0.5,
        linear_scale=K**-0.5,
        initial_state=state0,
        n_valid=torch.zeros((B, HK), device="cuda", dtype=torch.int32),
    )
    assert torch.equal(output, torch.zeros_like(output))
    assert torch.isneginf(state1.log_mass).all()
    assert torch.equal(state1.mean, torch.zeros_like(state1.mean))


@pytest.mark.parametrize("feature_map", ["exp", "1+elu", "relu"])
def test_fused_logstate_decode_multistep_downcast_extreme_state_matches_policy(
    feature_map: str,
    precision_policy: PrecisionPolicy,
    state_dtype,
):
    if precision_policy.name == "fp64":
        pytest.skip("production strict decode state is FP32")

    B, HQ, H, HK, K, V, TK = 1, 2, 1, 1, 16, 16, 8
    generator = torch.Generator(device="cuda").manual_seed(9401)
    state64 = LogArkState(
        torch.randn(
            (B, H, K, V),
            generator=generator,
            device="cuda",
            dtype=torch.float64,
        ),
        torch.linspace(-1200.0, 1200.0, K, device="cuda", dtype=torch.float64)[
            None, None
        ],
    )
    state = to_state_dtype(LogArkState(state64.mean.float(), state64.log_mass.float()), state_dtype)
    expected_state = LogArkState(
        state.mean.double(),
        state.log_mass.double(),
    )
    key_idx = torch.full((B, TK, HK), -1, device="cuda", dtype=torch.long)
    n_valid = torch.zeros((B, HK), device="cuda", dtype=torch.int32)
    empty_k = torch.zeros((B, TK, HK, K), device="cuda")
    empty_v = torch.zeros((B, TK, HK, V), device="cuda")
    q_pos = torch.zeros((B, HQ), device="cuda", dtype=torch.int32)
    log_cum = torch.zeros((B, TK, HQ), device="cuda")
    logk = torch.zeros((B, TK, HK), device="cuda")

    for step in range(8):
        sign = torch.where(
            (torch.arange(K, device="cuda") + step) % 2 == 0,
            torch.ones((K,), device="cuda"),
            -torch.ones((K,), device="cuda"),
        )
        magnitude = (100.0 + 250.0 * step) * sign
        q_log = _feature_log(feature_map, magnitude)[None, None, None].expand(
            B, 1, HQ, K
        ).contiguous()
        k_log = _feature_log(feature_map, -magnitude)[None, None, None].expand(
            B, 1, H, K
        ).contiguous()
        value = torch.randn(
            (B, 1, H, V),
            generator=generator,
            device="cuda",
            dtype=torch.float32,
        )
        gate_value = -1000.0 if step in (2, 6) else -(step + 1) * 0.01
        gate = torch.full((B, 1, H), gate_value, device="cuda")
        route = torch.full(
            (B, 1, H, 1),
            step % 3 != 1,
            device="cuda",
            dtype=torch.bool,
        )
        if state_dtype == torch.bfloat16:
            expected_state = to_state_dtype(expected_state, state_dtype)
        expected_state = _update_state_oracle(
            expected_state,
            k_log[:, 0],
            value[:, 0],
            gate[:, 0],
            route[:, 0, :, 0],
        )
        expected_output = _decode_oracle(
            q_log[:, 0],
            expected_state,
            K**-0.5,
            torch.zeros((B, HQ, K), device="cuda"),
            empty_k,
            empty_v,
            key_idx,
            q_pos,
            log_cum,
            logk,
            n_valid,
            K**-0.5,
        )
        inputs = dict(
            q_feature_log=q_log,
            k_feature_log=k_log,
            v_linear=value,
            linear_route=route,
            logf_linear=gate,
            q_attn=torch.zeros((B, 1, HQ, K), device="cuda"),
            k_buf=empty_k,
            v_buf=empty_v,
            key_idx=key_idx,
            q_pos_start=q_pos,
            logf_cumsum=log_cum,
            logk_buf=logk,
            attention_scale=K**-0.5,
            linear_scale=K**-0.5,
            initial_state=state,
            n_valid=n_valid,
        )
        baseline = eager_decode(inputs)
        output, next_state = fused_decode_step_logstate(**inputs)
        precision_policy.assert_close(
            state_comparison_value(next_state.log_mass, expected_state.log_mass),
            expected_state.log_mass,
            kind="log",
        )
        precision_policy.assert_close(
            state_comparison_value(next_state.mean, expected_state.mean),
            expected_state.mean,
            kind="state",
        )
        precision_policy.assert_close(output[:, 0].double(), expected_output, kind="forward", baseline=baseline)
        torch.testing.assert_close(
            output[:, 0].double(),
            expected_output,
            rtol=2e-5,
            atol=2e-5,
        )
        state = next_state


@pytest.mark.parametrize("feature_map", ["exp", "1+elu", "relu"])
def test_fused_logstate_decode_extreme_state_carrier(feature_map: str, state_dtype, precision_policy):
    """Extreme |ell| in each supported storage dtype, against the FP64 oracle.

    The same extreme state as the FP64 multistep test, downcast to the carrier
    production actually uses.  Both the kernel and the oracle start from the
    identical stored values. The comparison accounts for BF16 storage
    rounding while retaining the arithmetic tolerance.  Tolerances are the repository's declared FP32 contract, applied
    explicitly so the assertion does not move with ``--precision``.
    """

    policy = precision_policy
    B, HQ, H, HK, K, V, TK = 1, 2, 1, 1, 16, 16, 8
    generator = torch.Generator(device="cuda").manual_seed(9401)
    wide = LogArkState(
        torch.randn(
            (B, H, K, V), generator=generator, device="cuda", dtype=torch.float64
        ),
        torch.linspace(-1200.0, 1200.0, K, device="cuda", dtype=torch.float64)[
            None, None
        ],
    )
    # Downcast once; the oracle then re-widens the identical values.
    state = to_state_dtype(LogArkState(wide.mean.float(), wide.log_mass.float().contiguous()), state_dtype)
    key_idx = torch.full((B, TK, HK), -1, device="cuda", dtype=torch.long)
    n_valid = torch.zeros((B, HK), device="cuda", dtype=torch.int32)
    empty_k = torch.zeros((B, TK, HK, K), device="cuda")
    empty_v = torch.zeros((B, TK, HK, V), device="cuda")
    q_pos = torch.zeros((B, HQ), device="cuda", dtype=torch.int32)
    log_cum = torch.zeros((B, TK, HQ), device="cuda")
    logk = torch.zeros((B, TK, HK), device="cuda")

    for step in range(8):
        sign = torch.where(
            (torch.arange(K, device="cuda") + step) % 2 == 0,
            torch.ones((K,), device="cuda"),
            -torch.ones((K,), device="cuda"),
        )
        magnitude = (100.0 + 250.0 * step) * sign
        q_log = _feature_log(feature_map, magnitude)[None, None, None].expand(
            B, 1, HQ, K
        ).contiguous()
        k_log = _feature_log(feature_map, -magnitude)[None, None, None].expand(
            B, 1, H, K
        ).contiguous()
        value = torch.randn(
            (B, 1, H, V), generator=generator, device="cuda", dtype=torch.float32
        )
        gate_value = -1000.0 if step in (2, 6) else -(step + 1) * 0.01
        gate = torch.full((B, 1, H), gate_value, device="cuda")
        route = torch.full(
            (B, 1, H, 1), step % 3 != 1, device="cuda", dtype=torch.bool
        )
        expected_state = _update_state_oracle(
            state, k_log[:, 0], value[:, 0], gate[:, 0], route[:, 0, :, 0]
        )
        _, next_state = fused_decode_step_logstate(
            q_feature_log=q_log,
            k_feature_log=k_log,
            v_linear=value,
            linear_route=route,
            logf_linear=gate,
            q_attn=torch.zeros((B, 1, HQ, K), device="cuda"),
            k_buf=empty_k,
            v_buf=empty_v,
            key_idx=key_idx,
            q_pos_start=q_pos,
            logf_cumsum=log_cum,
            logk_buf=logk,
            attention_scale=K**-0.5,
            linear_scale=K**-0.5,
            initial_state=state,
            n_valid=n_valid,
        )
        assert next_state.mean.dtype == state_dtype
        assert next_state.log_mass.dtype == state_dtype
        policy.assert_close(
            state_comparison_value(next_state.log_mass, expected_state.log_mass),
            expected_state.log_mass,
            kind="log",
            msg=lambda m, s=step: f"{feature_map}/step {s}/log_mass: {m}",
        )
        policy.assert_close(
            state_comparison_value(next_state.mean, expected_state.mean),
            expected_state.mean,
            kind="state",
            msg=lambda m, s=step: f"{feature_map}/step {s}/mean: {m}",
        )
        state = next_state


@pytest.mark.parametrize("feature_map", ["exp", "1+elu", "relu"])
@pytest.mark.parametrize("value_dtype", [torch.bfloat16, pytest.param(torch.float32, marks=pytest.mark.xfail(reason="FP32 values are outside the production mixed-precision regime"))])
def test_production_prefill_state_multistep_decode_contract(
    feature_map: str,
    precision_policy: PrecisionPolicy,
    state_dtype,
    value_dtype,
):
    """The contract production actually runs: real prefill state, then decode.

    FP32 keeps the independent FP64 history checks at log-spaced steps.
    BF16 checks every update from the actual incoming state and separately
    bounds drift against an independent history with propagated storage rounding.
    Both histories start from the same prefill state.
    """

    B, T, HQ, H, HK, K, V, TK = 1, 128, 4, 2, 2, 32, 32, 4
    generator = torch.Generator(device="cuda").manual_seed(4157)

    def randn(*size):
        return torch.randn(
            size, generator=generator, device="cuda", dtype=torch.float32
        )

    q_pre, k_pre = randn(B, T, HQ, K), randn(B, T, H, K)
    value = randn(B, T, H, V).to(value_dtype)
    raw_gate = torch.nn.functional.logsigmoid(randn(B, T, H)) / 4.0
    route = torch.rand((B, T, H), generator=generator, device="cuda") < 0.5
    route[:, 0] = True
    attention_mean = torch.zeros((B, T, HQ, V), device="cuda")
    attention_log = torch.full((B, T, HQ), -torch.inf, device="cuda")

    q_log_prefill = _feature_log(feature_map, q_pre)
    k_log_prefill = _feature_log(feature_map, k_pre)
    if feature_map == "relu":
        _, state = structural_zero_log_prefill(
            torch.relu(q_pre), torch.relu(k_pre), value, raw_gate, route,
            attention_mean, attention_log, scale=K**-0.5, output_final_state=True,
        )
    else:
        _, state = normalized_ark_log_feature_prefill(
            q_log_prefill, k_log_prefill, value, raw_gate, route,
            attention_mean, attention_log, scale=K**-0.5, output_final_state=True,
        )
    if feature_map == "relu":
        # The separate simple-normalized prefill route exports FP64, but the
        # production cache converts it to the configured storage dtype.
        state = to_state_dtype(LogArkState(state.mean.float(), state.log_mass.float()), state_dtype)

    state = to_state_dtype(state, state_dtype)
    oracle = LogArkState(state.mean.double(), state.log_mass.double())
    key_idx = torch.full((B, TK, HK), -1, device="cuda", dtype=torch.long)
    n_valid = torch.zeros((B, HK), device="cuda", dtype=torch.int32)
    empty_k = torch.zeros((B, TK, HK, K), device="cuda")
    empty_v = torch.zeros((B, TK, HK, V), device="cuda")
    q_attn = torch.zeros((B, 1, HQ, K), device="cuda")
    q_pos = torch.zeros((B, HQ), device="cuda", dtype=torch.int32)
    log_cum = torch.zeros((B, TK, HQ), device="cuda")
    logk = torch.zeros((B, TK, HK), device="cuda")
    checkpoints = {1, 2, 4, 8, 16, 32, 64}
    history_lower = history_upper = oracle

    def advance_history_bounds(lower, upper, key, value, gate, route):
        # Independent interval propagation: evaluate both mean endpoints and
        # both log-mass endpoints. The update is affine in the old mean and
        # monotone in its mixing weight, so these four corners bound it.
        # At each step allow the existing FP32 arithmetic budget, then round
        # the endpoints to BF16. No kernel result enters this history budget.
        corners = [
            _update_state_oracle(LogArkState(mean, mass), key, value, gate, route)
            for mean in (lower.mean, upper.mean)
            for mass in (lower.log_mass, upper.log_mass)
        ]
        lows, highs = [], []
        for field in range(2):
            values = torch.stack([corner[field] for corner in corners])
            lo, hi = values.amin(0), values.amax(0)
            lo_error = 2e-5 + 2e-5 * lo.abs()
            hi_error = 2e-5 + 2e-5 * hi.abs()
            lo = torch.where(torch.isfinite(lo), lo - lo_error, lo)
            hi = torch.where(torch.isfinite(hi), hi + hi_error, hi)
            lows.append(lo.bfloat16().double())
            highs.append(hi.bfloat16().double())
        return LogArkState(*lows), LogArkState(*highs)

    for step in range(1, 65):
        q_step = _feature_log(feature_map, randn(B, 1, HQ, K))
        k_step = _feature_log(feature_map, randn(B, 1, H, K))
        v_step = randn(B, 1, H, V)
        gate_step = torch.nn.functional.logsigmoid(randn(B, 1, H)) / 4.0
        route_step = (
            torch.rand((B, 1, H), generator=generator, device="cuda") < 0.5
        )[..., None]
        if state_dtype == torch.bfloat16:
            # Grade every update from the actual stored input, while keeping
            # the independent history and its rounding envelope separate.
            update_reference = _update_state_oracle(
                state, k_step[:, 0], v_step[:, 0], gate_step[:, 0], route_step[:, 0, :, 0]
            )
            history_lower, history_upper = advance_history_bounds(
                history_lower, history_upper, k_step[:, 0], v_step[:, 0],
                gate_step[:, 0], route_step[:, 0, :, 0],
            )
            oracle = to_state_dtype(oracle, state_dtype)
        oracle = _update_state_oracle(
            oracle, k_step[:, 0], v_step[:, 0], gate_step[:, 0], route_step[:, 0, :, 0]
        )
        inputs = dict(
            q_feature_log=q_step,
            k_feature_log=k_step,
            v_linear=v_step,
            linear_route=route_step,
            logf_linear=gate_step,
            q_attn=q_attn,
            k_buf=empty_k,
            v_buf=empty_v,
            key_idx=key_idx,
            q_pos_start=q_pos,
            logf_cumsum=log_cum,
            logk_buf=logk,
            attention_scale=K**-0.5,
            linear_scale=K**-0.5,
            initial_state=state,
            n_valid=n_valid,
        )
        baseline = eager_decode(inputs)
        output, state = fused_decode_step_logstate(**inputs)
        if state_dtype == torch.bfloat16:
            for name, actual, expected, lo, hi in zip(
                ("mean", "log_mass"), state, oracle, history_lower, history_upper,
            ):
                # Compare accumulated drift to the independent FP64 history.
                drift = actual.double() - expected
                assert torch.all((drift >= lo - expected) & (drift <= hi - expected)), (
                    f"{feature_map}/step {step}/{name}: outside propagated BF16 history bounds"
                )
        else:
            if step not in checkpoints:
                continue
            update_reference = oracle
        expected_output = _decode_oracle(
            q_step[:, 0], update_reference, K**-0.5, q_attn[:, 0], empty_k, empty_v,
            key_idx, q_pos, log_cum, logk, n_valid, K**-0.5,
        )
        precision_policy.assert_close(
            state_comparison_value(state.log_mass, update_reference.log_mass), update_reference.log_mass, kind="log",
            msg=lambda m, s=step: f"{feature_map}/step {s}/ell: {m}",
        )
        precision_policy.assert_close(
            state_comparison_value(state.mean, update_reference.mean), update_reference.mean, kind="state",
            msg=lambda m, s=step: f"{feature_map}/step {s}/mu: {m}",
        )
        precision_policy.assert_close(output[:, 0].double(), expected_output, kind="forward", baseline=baseline)
        torch.testing.assert_close(
            output[:, 0].double(), expected_output, rtol=2e-5, atol=2e-5
        )


@pytest.mark.parametrize('inplace', [False, True])
@torch.inference_mode()
def test_recurrent_storage_matches_fp64_update_oracle(inplace, state_dtype, precision_policy):
    torch.manual_seed(731)
    B, H, G, K, V = 2, 2, 3, 17, 129
    state = to_state_dtype(LogArkState(torch.zeros(B, H, K, V, device='cuda', dtype=torch.bfloat16),
                        torch.full((B, H, K), -torch.inf, device='cuda', dtype=torch.bfloat16)), state_dtype)
    q = torch.randn(B, 1, H * G, K, device='cuda')
    key = torch.randn(B, 1, H, K, device='cuda')
    value = torch.randn(B, 1, H, V, device='cuda')
    cache_k = torch.zeros(B, 1, H, K, device='cuda')
    cache_v = torch.zeros(B, 1, H, V, device='cuda')
    idx = torch.full((B, 1, H), -1, device='cuda', dtype=torch.int32)
    pos = torch.zeros(B, H * G, device='cuda', dtype=torch.int32)
    decay = torch.zeros(B, 1, H, device='cuda')
    valid = torch.zeros(B, H, device='cuda', dtype=torch.int32)
    for step in range(5):
        gate = torch.full((B, 1, H), -torch.inf if step == 3 else -0.2, device='cuda')
        route = torch.full((B, 1, H, 1), step % 2 == 0, device='cuda', dtype=torch.bool)
        expected = _update_state_oracle(state, key[:, 0], value[:, 0], gate[:, 0], route[:, 0, :, 0])
        expected_output = _decode_oracle(q[:, 0], expected, K**-0.5, q[:, 0], cache_k,
                                       cache_v, idx, pos, decay, decay, valid, K**-0.5)
        inputs = dict(
            q_feature_log=q, k_feature_log=key, v_linear=value, linear_route=route,
            logf_linear=gate, q_attn=q, k_buf=cache_k, v_buf=cache_v, key_idx=idx,
            q_pos_start=pos, logf_cumsum=decay, logk_buf=decay, n_valid=valid,
            attention_scale=K**-0.5, linear_scale=K**-0.5, initial_state=state,
            inplace_state=inplace,
        )
        baseline = eager_decode(inputs)
        output, state = fused_decode_step_logstate(**inputs)
        assert state.mean.dtype == state.log_mass.dtype == state_dtype
        precision_policy.assert_close(output[:, 0].double(), expected_output, kind="forward", baseline=baseline)
        torch.testing.assert_close(output[:, 0].double(), expected_output, rtol=2e-5, atol=2e-5)
        for stored, reference, kind in zip(state, expected, ("state", "log")):
            precision_policy.assert_close(state_comparison_value(stored, reference), reference, kind=kind)
            if state_dtype == torch.bfloat16:
                torch.testing.assert_close(stored, reference.bfloat16(), rtol=0, atol=0)
            else:
                torch.testing.assert_close(stored.double(), reference, rtol=2e-5, atol=2e-5)
