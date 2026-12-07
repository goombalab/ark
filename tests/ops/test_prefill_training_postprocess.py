import pytest
import torch
import torch.nn.functional as F
from fla.ops.utils.decay import log_decay_prefix
from fla.ops.utils.decay import scaled_log_sigmoid as log_sigmoid_decay
from fla.ops.ark.routing import routing_masks_from_logits as route
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
# All numerical comparisons use the selected policy; masks are exact invariants.
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('heads', [4, 20])
@pytest.mark.parametrize('threshold', [0.0, 0.5, 0.9, 1.0])
def test_training_postprocess(dtype, heads, threshold, precision_policy):
    torch.manual_seed(861)
    f = (torch.randn(2, 17, heads * 2, device='cuda', dtype=dtype) * 20)[..., ::2].detach().requires_grad_()
    z = (torch.randn(2, 17, 8, device='cuda', dtype=dtype) * 20)[..., ::2].detach().requires_grad_()
    with torch.no_grad():
        f[0, 0, 0] = -torch.finfo(dtype).max
        f[0, 1, 0] = torch.finfo(dtype).max
        z[0, 0, 0] = 0
    y, _ = log_decay_prefix(f, 4)
    _, m, l = route(z, threshold, heads, return_scores=False)
    base = log_sigmoid_decay(f, 4)
    _, bm, bl = route(z, threshold, heads, return_scores=False)
    torch.testing.assert_close(m, bm, atol=0, rtol=0)
    torch.testing.assert_close(l, bl, atol=0, rtol=0)
    fd = f.detach().double().requires_grad_()
    ref = F.logsigmoid(fd) / 4
    precision_policy.assert_close(y.double(), ref, baseline=base.double(), kind='forward')
    dy = torch.randn_like(y)
    df, dz = torch.autograd.grad(y, (f, z), dy, allow_unused=True, retain_graph=True)
    assert dz is None
    dg = torch.autograd.grad(ref, fd, dy.double())[0]
    bg = torch.autograd.grad(base, f, dy)[0]
    precision_policy.assert_close(df.double(), dg, baseline=bg.double(), kind='backward')
    gf = torch.autograd.grad(y, f, dy, create_graph=True)[0]
    gg = torch.autograd.grad(gf, f, torch.ones_like(gf))[0]
    ref2 = -(dy.double() / 4) * torch.sigmoid(-fd.detach()) * torch.sigmoid(fd.detach())
    base2 = log_sigmoid_decay(f, 4)
    bg1 = torch.autograd.grad(base2, f, dy, create_graph=True)[0]
    low = torch.autograd.grad(bg1, f, torch.ones_like(bg1))[0]
    precision_policy.assert_close(gg.double(), ref2, baseline=low.double(), kind='backward')
