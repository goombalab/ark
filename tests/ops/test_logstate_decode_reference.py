"""CPU checks for the direct FP64 log-state Ark decode reference."""

import torch

from tests.ops.ark_logstate_decode_reference import logstate_decode_reference
from fla.ops.ark.state import LogArkState


def _one_dimensional_case(*, valid_count: int | None, state_dtype=torch.float32):
    q_log = torch.zeros((1, 1, 1, 1), dtype=torch.float64, requires_grad=True)
    k_log = torch.zeros((1, 1, 1, 1), dtype=torch.float64, requires_grad=True)
    linear_value = torch.tensor(
        [[[[3.0]]]], dtype=torch.float64, requires_grad=True
    )
    route = torch.ones((1, 1, 1), dtype=torch.bool)
    gate = torch.zeros((1, 1, 1), dtype=torch.float64, requires_grad=True)
    q_attn = torch.zeros((1, 1, 1, 1), dtype=torch.float64, requires_grad=True)
    k_cache = torch.zeros((1, 1, 1, 1), dtype=torch.float64, requires_grad=True)
    v_cache = torch.tensor(
        [[[[5.0]]]], dtype=torch.float64, requires_grad=True
    )
    key_idx = torch.zeros((1, 1, 1), dtype=torch.int32)
    q_pos = torch.zeros((1, 1), dtype=torch.int32)
    log_cumsum = torch.zeros((1, 1, 1), dtype=torch.float64, requires_grad=True)
    logk_cache = torch.zeros((1, 1, 1), dtype=torch.float64, requires_grad=True)
    initial_state = LogArkState(
        torch.zeros((1, 1, 1, 1), dtype=state_dtype),
        torch.full((1, 1, 1), -torch.inf, dtype=state_dtype),
    )
    n_valid = None
    if valid_count is not None:
        n_valid = torch.full((1, 1), valid_count, dtype=torch.int32)
    output, state = logstate_decode_reference(
        q_log,
        k_log,
        linear_value,
        route,
        gate,
        q_attn,
        k_cache,
        v_cache,
        key_idx,
        q_pos,
        log_cumsum,
        logk_cache,
        attention_scale=1.0,
        linear_scale=1.0,
        initial_state=initial_state,
        n_valid=n_valid,
    )
    return output, state, linear_value, v_cache


def test_logstate_reference_blends_equal_branch_masses_and_keeps_autograd(state_dtype):
    output, state, linear_value, v_cache = _one_dimensional_case(valid_count=1, state_dtype=state_dtype)
    torch.testing.assert_close(output, torch.full_like(output, 4.0), rtol=0, atol=0)
    torch.testing.assert_close(state.mean, torch.full_like(state.mean, 3.0), rtol=0, atol=0)
    torch.testing.assert_close(state.log_mass, torch.zeros_like(state.log_mass), rtol=0, atol=0)
    dlinear, dattention = torch.autograd.grad(output.sum(), (linear_value, v_cache))
    torch.testing.assert_close(dlinear, torch.full_like(dlinear, 0.5), rtol=0, atol=0)
    torch.testing.assert_close(dattention, torch.full_like(dattention, 0.5), rtol=0, atol=0)


def test_logstate_reference_none_valid_count_means_full_cache(state_dtype):
    implicit, implicit_state, _, _ = _one_dimensional_case(valid_count=None, state_dtype=state_dtype)
    explicit, explicit_state, _, _ = _one_dimensional_case(valid_count=1, state_dtype=state_dtype)
    torch.testing.assert_close(implicit, explicit, rtol=0, atol=0)
    torch.testing.assert_close(implicit_state.mean, explicit_state.mean, rtol=0, atol=0)
    torch.testing.assert_close(implicit_state.log_mass, explicit_state.log_mass, rtol=0, atol=0)


def test_logstate_reference_empty_packed_attention_cache_uses_linear_branch_only(state_dtype):
    output, _, linear_value, v_cache = _one_dimensional_case(valid_count=0, state_dtype=state_dtype)
    torch.testing.assert_close(output, torch.full_like(output, 3.0), rtol=0, atol=0)
    dlinear, dattention = torch.autograd.grad(
        output.sum(),
        (linear_value, v_cache),
        allow_unused=True,
    )
    torch.testing.assert_close(dlinear, torch.ones_like(dlinear), rtol=0, atol=0)
    assert dattention is None


def test_logstate_reference_fills_final_state_buffers(state_dtype):
    output, expected_state, _, _ = _one_dimensional_case(valid_count=1, state_dtype=state_dtype)
    buffers = LogArkState(
        torch.empty_like(expected_state.mean, dtype=state_dtype),
        torch.empty_like(expected_state.log_mass, dtype=state_dtype),
    )

    q_log = torch.zeros((1, 1, 1, 1), dtype=torch.float64)
    k_log = torch.zeros_like(q_log)
    linear_value = torch.full_like(q_log, 3.0)
    route = torch.ones((1, 1, 1), dtype=torch.bool)
    gate = torch.zeros((1, 1, 1), dtype=torch.float64)
    q_attn = torch.zeros_like(q_log)
    k_cache = torch.zeros_like(q_log)
    v_cache = torch.full_like(q_log, 5.0)
    key_idx = torch.zeros((1, 1, 1), dtype=torch.int32)
    q_pos = torch.zeros((1, 1), dtype=torch.int32)
    log_cumsum = torch.zeros((1, 1, 1), dtype=torch.float64)
    logk_cache = torch.zeros((1, 1, 1), dtype=torch.float64)
    initial_state = LogArkState(
        torch.zeros((1, 1, 1, 1), dtype=state_dtype),
        torch.full((1, 1, 1), -torch.inf, dtype=state_dtype),
    )
    buffered_output, buffered_state = logstate_decode_reference(
        q_log,
        k_log,
        linear_value,
        route,
        gate,
        q_attn,
        k_cache,
        v_cache,
        key_idx,
        q_pos,
        log_cumsum,
        logk_cache,
        attention_scale=1.0,
        linear_scale=1.0,
        initial_state=initial_state,
        final_state_buffers=buffers,
    )
    torch.testing.assert_close(buffered_output, output, rtol=0, atol=0)
    torch.testing.assert_close(buffered_state.mean, expected_state.mean.to(state_dtype), rtol=0, atol=0)
    torch.testing.assert_close(
        buffered_state.log_mass,
        expected_state.log_mass.to(state_dtype), rtol=0, atol=0)
    assert buffered_state.mean.data_ptr() == buffers.mean.data_ptr()
    assert buffered_state.log_mass.data_ptr() == buffers.log_mass.data_ptr()
    assert not buffered_state.mean.requires_grad
    assert not buffered_state.log_mass.requires_grad
