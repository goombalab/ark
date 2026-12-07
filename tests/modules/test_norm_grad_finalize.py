"""All numerical checks, including future tests, honor --precision."""
import pytest
import torch
from tests.ark_execution_modes import MODES
from fla.modules.norm_grad import finalize_norm_grads

@pytest.mark.parametrize('groups,rows,width',[(1,1,17),(1,132,2560),(4,33,128),(5,129,64),(2,7,65)])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
@pytest.mark.parametrize('which',['weight','bias','both'])
def test_parameter_reduction(groups,rows,width,dtype,which,precision_policy):
    torch.manual_seed(916)
    w=torch.randn(groups*rows,width,device='cuda') if which!='bias' else None
    b=torch.randn(groups*rows,width,device='cuda') if which!='weight' else None
    weight=torch.empty(groups*width,device='cuda',dtype=dtype) if w is not None else None
    bias=torch.empty(groups*width,device='cuda',dtype=dtype) if b is not None else None
    actual=finalize_norm_grads(w,b,weight,bias,groups)
    for source,result in zip((w,b),actual):
        if source is None:assert result is None;continue
        reference=source.double().view(groups,rows,width).sum(1).flatten()
        low=source.view(groups,rows,width).sum(1).to(dtype).flatten()
        precision_policy.assert_close(result.double(),reference,baseline=low.double(),kind='backward')


@pytest.mark.parametrize("mode", MODES)
def test_mixed_gate_dtype_execution_modes(mode, precision_policy):
    """BF16 activations must not narrow the separate FP32 gate cotangent."""
    from tests.ark_execution_modes import TrainingExecution
    from fla.modules.fused_norm_gate import FusedRMSNormGated
    torch.manual_seed(181)
    x = torch.randn(2, 65, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn(x.shape, device="cuda", dtype=torch.float32, requires_grad=True)
    module = FusedRMSNormGated(64, eps=1e-6).cuda().float()
    upstream = torch.randn_like(x, dtype=torch.float32)
    def forward(x, gate):
        return (module(x, gate).float() * upstream,)
    run = TrainingExecution(forward, (x, gate), (module.weight,), mode)
    for _ in range(2):
        with torch.no_grad():
            gate.add_(.125)
        actual, gradients = run.run()
        def reference(ideal):
            a = x.detach().to(torch.float64 if ideal else torch.bfloat16).requires_grad_()
            g = gate.detach().to(torch.float64 if ideal else torch.float32).requires_grad_()
            w = module.weight.detach().to(g.dtype).requires_grad_()
            z = a.double() if ideal else a.float()
            y = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)
            y = y * w * g * torch.sigmoid(g)
            if not ideal:
                y = y.to(a.dtype).float()
            output = y * upstream
            grads = torch.autograd.grad(output, (a,g,w), torch.ones_like(output))
            return (output,), grads
        refs, rg = reference(True)
        bases, bg = reference(False)
        assert gradients[1].dtype == torch.float32
        for kind, aa, rr, bb in (("forward", actual, refs, bases),
                                ("backward", gradients, rg, bg)):
            for a,r,b in zip(aa,rr,bb):
                precision_policy.assert_close(a.double(),r.double(),baseline=b.double(),kind=kind)
