"""Independent numerical and ownership checks for auxiliary group finalization."""
import pytest
import torch
from fla.ops.ark.auxiliary import alignment_budget as ab

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

# Numerical checks must use --precision, including future tests in this module.
@pytest.mark.parametrize("groups", [2, 3, 5, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_group_finalize_reference(groups, dtype, precision_policy):
    torch.manual_seed(812)
    b, t, h = 2, 33, 3
    n = b*t*h
    ps = torch.randn(groups, n, device="cuda")
    z = (torch.randn(b, t, 2*h, device="cuda", dtype=dtype)*12)[..., ::2]
    budget = torch.randn(b, device="cuda")
    # Independent FP64 sum, plus an FP32 sequential baseline for baseline-budget.
    p64 = ps.double().sum(0)
    p32 = ps[0].clone()
    for g in range(1, groups):
        p32 = p32 + ps[g]
    budget_full = budget[:, None, None].expand(b, t, h)
    reference = p64.reshape(b,t,h) - budget_full.double()*torch.sigmoid(z.double())*torch.sigmoid(-z.double())
    norm = torch.log1p(torch.exp(-z.float().abs()))
    baseline = p32.reshape(b,t,h) - budget_full*torch.exp(torch.minimum(z.float(),torch.zeros_like(z.float()))-norm)*torch.exp(torch.minimum(-z.float(),torch.zeros_like(z.float()))-norm)
    outputs = []
    for _ in range(2):
        dr = torch.full((b,t,h), float("nan"), device="cuda")
        ab._fused_aux_group_finalize[((n+255)//256,)](
            ps, dr, z, budget, *z.stride(), t,h,n,groups,
            256,num_warps=4,
        )
        precision_policy.assert_close(dr.double(), reference, baseline=baseline.double(), kind="backward")
        outputs.append(dr)
    # Repeated-invocation determinism is an exact structural invariant.
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
