"""Packing boundary cases: partial feature tiles and finite extreme cotangents."""
import pytest
import torch
from fla.modules.linear import Linear, Projection, project_linear
import torch.nn.functional as F

def owner(width=65):
    return Linear({name: Projection(width, n, bias=bias, amp_output_dtype=torch.float32 if name == "g_proj" else None) for name, n, bias in [
        ('q_proj',63,False),('k_proj',17,False),('v_proj',33,False),
        ('f_proj',3,True),('router_proj',2,True),('g_proj',65,False),
    ]}).cuda().float().train()

@pytest.mark.parametrize("detach",[False,True])
def test_training_projection_partial_tiles(detach,precision_policy):
    torch.manual_seed(914)
    layer=owner()
    names=('q_proj','k_proj','v_proj','f_proj','router_proj','g_proj')
    x=torch.randn(2,19,130,device='cuda')[...,::2].requires_grad_()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        actual=layer(x, detach_input='router_proj' if detach else None)
        base=[project_linear(layer.get_submodule(n),x.detach() if detach and n=='router_proj' else x,
                                  output_fp32=n=='g_proj') for n in names]
    assert actual is not None
    leaves=(x,*layer.parameters())
    refs=tuple(v.detach().double().requires_grad_() for v in leaves)
    reference=[]
    j=1
    for name in names:
        mod=layer.get_submodule(name)
        w=refs[j];j+=1
        b=refs[j] if mod.bias is not None else None
        j+=int(mod.bias is not None)
        reference.append(F.linear(refs[0].detach() if detach and name=='router_proj' else refs[0],w,b))
    go=[torch.randn_like(actual[n]) for n in names]
    ag=torch.autograd.grad([actual[n] for n in names],leaves,go)
    bg=torch.autograd.grad(base,leaves,[g.to(b.dtype) for g,b in zip(go,base)])
    rg=torch.autograd.grad(reference,refs,[g.double() for g in go])
    for n,b,r in zip(names,base,reference):
        precision_policy.assert_close(actual[n].double(),r,baseline=b.double(),kind='forward')
    for a,b,r in zip(ag,bg,rg):
        precision_policy.assert_close(a.double(),r,baseline=b.double(),kind='backward')

def test_packed_gate_maximum_finite_cotangent(precision_policy):
    layer=owner(64)
    with torch.no_grad():layer.get_submodule("g_proj").weight.fill_(2.0**-80)
    x=torch.full((1,1,64),2.0**-80,device='cuda',requires_grad=True)
    names=('q_proj','k_proj','v_proj','f_proj','router_proj','g_proj')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        actual=layer(x)['g_proj']
        base=project_linear(layer.get_submodule("g_proj"),x,output_fp32=True)
    go=torch.full_like(actual,torch.finfo(torch.float32).max)
    leaves=(x,layer.get_submodule("g_proj").weight)
    ag=torch.autograd.grad(actual,leaves,go)
    bg=torch.autograd.grad(base,leaves,go)
    xr=x.detach().double().requires_grad_()
    wr=layer.get_submodule("g_proj").weight.detach().double().requires_grad_()
    rg=torch.autograd.grad(F.linear(xr,wr),(xr,wr),go.double())
    for a,b,r in zip(ag,bg,rg):
        assert torch.isfinite(a).all()
        precision_policy.assert_close(a.double(),r,baseline=b.double(),kind='backward')


@pytest.mark.parametrize("rows", [0, 1, 17, 4097])
@pytest.mark.parametrize("fp32_last", [False, True])
def test_projection_output_boundary_exact(rows, fp32_last):
    from fla.modules.linear import finish_packed_outputs
    torch.manual_seed(932)
    widths, pads = (17, 64, 3, 128), (32, 64, 16, 128)
    y = torch.randn(rows, sum(pads), device="cuda", dtype=torch.float32)
    bias = torch.randn(sum(pads), device="cuda", dtype=torch.bfloat16)
    pieces = (y + bias.float()).split(pads, -1)
    expected = tuple(
        part[:, :width] if fp32_last and i == len(widths) - 1 else part[:, :width].bfloat16()
        for i, (part, width) in enumerate(zip(pieces, widths))
    )
    actual = finish_packed_outputs(y, bias, widths, pads, fp32_last)
    for result, reference in zip(actual, expected):
        # This fusion only changes storage/launches: both policies require exact parity.
        torch.testing.assert_close(result, reference, atol=0, rtol=0)
