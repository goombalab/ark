"""Targeted prefill and decode state accuracy checks."""

import pytest
import torch

from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill
from fla.ops.ark.log_state_recurrence.decode import fused_decode_step_logstate
from tests.ops import ark_decode_test_helpers as decode_helpers
from tests.ops.ark_log_feature_reference import normalized_log_feature_gla_reference
from tests.ops.test_logstate_decode_readout import _update32


@pytest.mark.xfail(
    raises=AssertionError,
    reason="Large-value prefill final-state mean exceeds the FP32 state bound",
    strict=False,
)
@pytest.mark.parametrize("feature_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_large_value_prefill_final_state_mean(precision_policy, feature_dtype):
    shape = (1, 257, 4, 128)
    generator = torch.Generator(device="cuda").manual_seed(349)
    q = 0.3 * torch.randn(shape, device="cuda", generator=generator)
    k = 0.3 * torch.randn(shape, device="cuda", generator=generator)
    value = torch.randn(shape, device="cuda", generator=generator, dtype=torch.bfloat16)
    value = (value.float() * 2.0 ** 95).to(torch.bfloat16)
    gate = -0.1 * torch.rand(shape[:-1], device="cuda", generator=generator)
    route = torch.rand(shape[:-1], device="cuda", generator=generator) > 0.3
    q, k = q.to(feature_dtype), k.to(feature_dtype)
    attention = torch.zeros_like(value)
    attention_log = torch.full(shape[:-1], -torch.inf, device="cuda")
    scale = shape[-1] ** -0.5
    reference = normalized_log_feature_gla_reference(q, k, value, gate, route, scale=scale)
    _, state = normalized_ark_log_feature_prefill(
        q, k, value, gate, route, attention, attention_log,
        scale=scale, layer_idx=0, output_final_state=True,
    )
    precision_policy.assert_close(state.mean.double(), reference.final_state.mean, kind="state")


@pytest.mark.parametrize("width", [64, 128])
@torch.inference_mode()
def test_decode_state_against_fp32_reference(width, monkeypatch, precision_policy):
    class Captured(Exception):
        pass

    inputs = {}

    def capture(**kwargs):
        inputs.update(kwargs)
        raise Captured

    with monkeypatch.context() as patch:
        patch.setattr(decode_helpers, "fused_decode_step_logstate", capture)
        with pytest.raises(Captured):
            decode_helpers._check_reuse_oracle(
                2, 32, width, 64, False, "1+elu", torch.bfloat16, 5, False,
                state_dtype=torch.float32,
            )
    torch.manual_seed(0)
    inputs["q_feature_log"].normal_()
    inputs["k_feature_log"].normal_()
    inputs["initial_state"].mean.normal_()
    inputs["initial_state"].log_mass.normal_()
    inputs["linear_route"].fill_(True)
    inputs["logf_linear"].copy_(-torch.rand_like(inputs["logf_linear"]))
    reference = _update32(
        inputs["initial_state"], inputs["k_feature_log"][:, 0],
        inputs["v_linear"][:, 0], inputs["logf_linear"][:, 0],
        inputs["linear_route"][:, 0, :, 0],
    )
    _, actual = fused_decode_step_logstate(**inputs)
    for observed, expected, kind in zip(actual, reference, ("state", "log")):
        precision_policy.assert_close(observed.float(), expected.float(), kind=kind)
        torch.testing.assert_close(observed.float(), expected.float(), atol=2e-5, rtol=2e-5)
