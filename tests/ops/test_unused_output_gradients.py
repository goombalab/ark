"""Partial-output VJPs must agree with explicit zero cotangents.

All numerical checks, including future additions, use --precision. Exact
schedule invariants supplement the selected numerical policy.
"""
import pytest
import torch
from fla.ops.ark.auxiliary import alignment_budget
from fla.ops.ark.packed_forgetting_attention import packed_causal as tc
from fla.ops.ark.packed_forgetting_attention.pack_kv import fused_pack_kv


def check_partial(outputs, inputs, selected, precision_policy):
    active = [i for i, x in enumerate(outputs) if x.requires_grad]
    weights = {i: torch.randn_like(outputs[i]) for i in selected}
    actual = torch.autograd.grad([outputs[i] for i in selected], inputs,
                                [weights[i] for i in selected], retain_graph=True, allow_unused=True)
    expected = torch.autograd.grad([outputs[i] for i in active], inputs,
                                  [weights.get(i, torch.zeros_like(outputs[i])) for i in active],
                                  allow_unused=True)
    for x, y, source in zip(actual, expected, inputs):
        x = torch.zeros_like(source) if x is None else x
        y = torch.zeros_like(source) if y is None else y
        assert torch.isfinite(x).all()
        # Omitting a cotangent is exactly equivalent to providing zeros.
        torch.testing.assert_close(x, y, rtol=0, atol=0)


@pytest.mark.parametrize('selected', [(0,), (1,), (0, 1)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_kv_packing_partial_output_gradients_match_reference(selected, dtype, precision_policy):
    torch.manual_seed(81)
    k = torch.randn(1, 33, 2, 32, device='cuda', dtype=dtype, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    mask = torch.rand(1, 33, 2, device='cuda') > .7
    mask[..., 0] = False
    outputs = fused_pack_kv(k, v, mask, return_causal_counts=True)
    check_partial(outputs, (k, v), selected, precision_policy)


@pytest.mark.parametrize('selected', [(0,), (1,), (0, 1)])
@pytest.mark.parametrize('decay', [False, True])
def test_packed_attention_partial_output_gradients_match_reference(selected, decay, precision_policy):
    torch.manual_seed(82)
    q = torch.randn(1, 33, 4, 32, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 9, 2, 32, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    f = (-torch.rand(1, 33, 2, device='cuda')*.01).cumsum(1).requires_grad_()
    idx = torch.arange(0, 33, 4, device='cuda').view(1, 9, 1).expand(1, 9, 2).contiguous()
    outputs = tc.packed_causal_attention(q, k, v, key_idx=idx,
        q_pos_start=torch.zeros(1, device='cuda', dtype=torch.int32),
        n_valid=torch.full((1, 2), 9, device='cuda', dtype=torch.int32),
        logf_cumsum=f if decay else None, scaling=32**-.5)
    check_partial(outputs, (q, k, v, f) if decay else (q, k, v), selected, precision_policy)


@pytest.mark.parametrize('selected', [(0,), (5,), (0, 5)])
@pytest.mark.parametrize('full', [False, True])
def test_auxiliary_partial_output_gradients_match_reference(selected, full, precision_policy):
    torch.manual_seed(83)
    q = torch.randn(1, 33, 4, 32, device='cuda', dtype=torch.bfloat16).requires_grad_(full)
    k = torch.randn(1, 33, 2, 32, device='cuda', dtype=torch.bfloat16).requires_grad_(full)
    lin = torch.randn(1, 3, 33, 2, 2, device='cuda').requires_grad_(full)
    f = (-torch.rand(1, 33, 2, device='cuda')*.01).cumsum(1).requires_grad_(full)
    r = torch.randn(1, 33, 2, device='cuda', requires_grad=True)
    idx = torch.tensor([[0, 16, 32]], device='cuda')
    outputs = torch.ops.ark.fused_aux_log_v2_fwd(q, k, lin, f,
        r, idx, 32**-.5, .5)
    check_partial(outputs, (q, k, lin, f, r) if full else (r,), selected, precision_policy)
