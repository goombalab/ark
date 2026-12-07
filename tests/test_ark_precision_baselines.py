"""Ark precision baselines coverage."""

import pytest
import torch

from fla.modules.layernorm import LayerNorm, RMSNorm

from tests.ark_low_precision_baseline import eager_log_feature_prefill
from tests.ark_norm_reference import norm_reference

# Absent masses must not evaluate overflowing exponentials in the FA baseline.

# Self-checks for independent eager precision baselines, not kernel accuracy.

@pytest.mark.parametrize('case', ['linear-absent', 'attention-absent', 'feature-absent'])
def test_absent_extreme_log_vjp(case):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    q = torch.full((1, 1, 2, 2), -1000.0, device=device)
    k = torch.full((1, 1, 1, 2), -1000.0, device=device)
    v = torch.tensor([[[[2.0, -3.0]]]], device=device, dtype=torch.bfloat16)
    gate = torch.zeros((1, 1, 1), device=device)
    attention = torch.tensor([[[[4.0, -5.0], [6.0, -7.0]]]], device=device)
    log = torch.full((1, 1, 2), -1001.0, device=device)
    route = torch.ones((1, 1, 1), device=device, dtype=torch.bool)
    if case == 'linear-absent':
        route.zero_()
    else:
        log.fill_(-torch.inf)
        attention.zero_()
    if case == 'feature-absent':
        q[..., 0] = -torch.inf
    leaves = tuple(x.requires_grad_() for x in (q, k, v, gate, attention, log))
    out = eager_log_feature_prefill(q, k, v, gate, route, attention, log, scale=1.0)
    gradients = torch.autograd.grad(out, leaves, torch.ones_like(out))
    expected = attention.to(v.dtype) if case == 'linear-absent' else v.expand_as(out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    for index, grad in enumerate(gradients):
        expected_grad = torch.zeros_like(grad)
        if case == 'linear-absent' and index == 4:
            expected_grad.fill_(1)
        elif case != 'linear-absent' and index == 2:
            expected_grad.fill_(2)
        torch.testing.assert_close(grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize("cls", [LayerNorm, RMSNorm])
@pytest.mark.parametrize("magnitude", [0.0, 1e-7, 1e20])
def test_normalization_baseline_extreme_constant_is_finite(cls, magnitude):
    module = cls(17, eps=1e-6, bias=True)
    inputs = [torch.full((2, 17), magnitude)]
    output, leaves = norm_reference(inputs, [module])
    grads = torch.autograd.grad(output, leaves, torch.ones_like(output[0]))
    assert output[0].dtype == torch.float32
    assert torch.isfinite(output[0]).all()
    assert all(torch.isfinite(g).all() for g in grads)
    if cls is LayerNorm:
        # Analytic oracle self-check: a constant LayerNorm row is exactly zero.
        assert torch.equal(output[0], torch.zeros_like(output[0]))
        # The zero analytic VJP can retain reduction roundoff in eager FP32.
        bound = 2 * torch.finfo(torch.float32).eps / module.eps**0.5
        assert grads[0].abs().max() <= bound
