"""Cold tuning may restore mutable decode state, never read-only inputs."""

import importlib

import pytest
import torch
import triton

from fla.ops.gla import fused_recurrent_gla


@pytest.mark.parametrize("initial_state", [False, True])
def test_readonly_inputs_keep_versions_during_cold_tuning(initial_state):
    common = importlib.import_module("fla.ops.common.fused_recurrent")
    tuner = common.fused_recurrent_fwd_kernel
    while not isinstance(tuner, triton.runtime.Autotuner):
        tuner = tuner.fn
    saved_cache = dict(tuner.cache)
    tuner.cache.clear()
    try:
        torch.manual_seed(893)
        q, k, v = [torch.randn(1, 7, 2, 17, device="cuda").requires_grad_() for _ in range(3)]
        gate = torch.full_like(q, -0.2, requires_grad=True)
        state = torch.randn(1, 2, 17, 17, device="cuda").requires_grad_() if initial_state else None
        operands = (q, k, v, gate, *((state,) if state is not None else ()))
        values = [operand.detach().clone() for operand in operands]
        versions = [operand._version for operand in operands]
        # These saves happen before the recurrent operation's first tuning.
        # A no-op copy_ into q or state would still invalidate this branch.
        branch = sum(operand.square().sum() for operand in operands)
        output, final_state = fused_recurrent_gla(
            q, k, v, gk=gate, initial_state=state, output_final_state=True,
        )
        assert [operand._version for operand in operands] == versions
        for operand, value in zip(operands, values):
            torch.testing.assert_close(operand, value, atol=0, rtol=0)
        gradients = torch.autograd.grad(branch + output.sum() + final_state.sum(), operands)
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
    finally:
        tuner.cache.clear()
        tuner.cache.update(saved_cache)
