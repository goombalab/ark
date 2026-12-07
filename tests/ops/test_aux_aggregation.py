"""Aggregate auxiliary outputs preserve per-row kernel numerics and VJPs."""

import pytest
import torch
from fla.ops.ark.auxiliary import alignment_budget  # noqa: F401 -- registers custom operators
from fla.utils import device


@pytest.mark.parametrize("output_mode", ["joint", "alignment", "budget"])
@pytest.mark.parametrize("log_input", [False, True])
@pytest.mark.parametrize("groups", [1, 5])
@pytest.mark.parametrize("length", [33, 65])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_aggregation(log_input, groups, length, dtype, output_mode, precision_policy):
    torch.manual_seed(480)
    b, t, h, d = 2, length, 2, 16
    q = torch.randn(b, t, h * groups, d, device=device, dtype=dtype)
    k = torch.randn(b, t, h, d, device=device, dtype=dtype)
    ql = torch.rand_like(q) + 0.1
    kl = torch.rand(b, t, h, groups, d, device=device, dtype=dtype) + 0.1
    log = -torch.rand(b, t, h, device=device).cumsum(1)
    scores = torch.rand(b, t, h, device=device, dtype=dtype) * 0.8 + 0.1
    logits = torch.logit(scores)
    idx = torch.tensor([[0, 7, 7, t - 1], [3, 3, 15, t - 2]], device=device)
    lin = torch.randn(b, 4, t, h, groups, device=device)

    def run(aggregate):
        full = True
        args = [q, k, lin, log] if log_input else [q, k, ql, kl, log]
        args = [x.detach().requires_grad_(full) for x in args]
        z = logits.detach().requires_grad_()
        op = (
            torch.ops.ark.fused_aux_log_v2_fwd
            if log_input
            else torch.ops.ark.fused_aux_v2_fwd
        )
        if aggregate:
            op = torch.ops.ark.fused_aux_log_v2_aggregate if log_input else torch.ops.ark.fused_aux_v2_aggregate
        out = op(*args, z, idx, 0.25, 0.7)
        if aggregate:
            assert torch.equal(out[6], torch.full_like(out[6],t*h))
            assert not out[6].requires_grad
        loss = (out[0].mean() if output_mode != "budget" else 0) + (0.03 * out[5].sum() if output_mode != "alignment" else 0)
        targets = [x for x in args if x.requires_grad] + [z]
        gradients = torch.autograd.grad(loss, targets, allow_unused=True)
        reference = (out[0].double().mean() if output_mode != "budget" else 0) + (.03 * out[5].double().sum() if output_mode != "alignment" else 0)
        return loss.detach(), reference, *gradients

    aggregate = run(True)
    baseline = run(False)
    # Reduction order may change; all numerical checks use the selected policy.
    precision_policy.assert_close(aggregate[0].double(), baseline[1], baseline=baseline[0].double(), kind="forward")
    for a, b in zip(aggregate[2:], baseline[2:]):
        if a is None or b is None:
            assert a is b
        else:
            precision_policy.assert_close(a.double(), b.double(), baseline=b.double(), kind="backward")


@pytest.mark.parametrize("log_input", [False, True])
def test_aggregate_changing_input_graph(log_input, precision_policy):
    torch.manual_seed(26)
    b,t,h,g,d=2,65,2,5,16
    q=torch.randn(b,t,h*g,d,device="cuda",dtype=torch.bfloat16)
    k=torch.randn(b,t,h,d,device="cuda",dtype=q.dtype)
    ql=q.abs()+.1
    kl=torch.randn(b,t,h,g,d,device="cuda",dtype=q.dtype).abs()+.1
    lin=torch.randn(b,4,t,h,g,device="cuda")
    f=-torch.rand(b,t,h,device="cuda").cumsum(1)
    z=torch.randn(b,t,h,device="cuda",dtype=q.dtype,requires_grad=True)
    idx=torch.tensor([[0,7,7,64],[3,3,15,63]],device="cuda")
    args=[q,k,lin,f] if log_input else [q,k,ql,kl,f]
    op=torch.ops.ark.fused_aux_log_v2_aggregate if log_input else torch.ops.ark.fused_aux_v2_aggregate
    def run():
        out=op(*args,z,idx,.25,.7)
        loss=out[0]+.03*out[5].sum()
        return loss,torch.autograd.grad(loss,z)[0],out[6]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for _ in range(3):run()
        with torch.cuda.graph(graph, stream=stream):
            captured=run()
    torch.cuda.current_stream().wait_stream(stream)
    for i in range(3):
        with torch.no_grad():
            z.normal_(0,3)
            idx.copy_(torch.randint(0,t,idx.shape,device="cuda"))
            lin.normal_()
        eager=run()
        graph.replay()
        for got,want in zip(captured,eager):
            # Same arithmetic must agree exactly across eager and replay.
            assert torch.equal(got,want)


@pytest.mark.parametrize("batch,queries,heads,groups", [(0,4,2,5),(1,1,1,1),(2,17,3,5),(8,10,4,5)])
def test_finalizer_outputs(batch,queries,heads,groups,precision_policy):
    torch.manual_seed(79)
    rows=torch.rand(batch,queries,heads,groups,device="cuda")
    partials=torch.randint(0,65,(batch,heads),device="cuda").float()
    q=torch.empty(batch,65,heads*groups,1,device="cuda")
    k=torch.empty(batch,65,heads,1,device="cuda")
    out=alignment_budget._finalize_alignment((rows,rows,rows,rows,rows,partials),q,k)
    if batch:
        precision_policy.assert_close(out[0].double(),rows.double().mean(),baseline=rows.mean().double(),kind="forward")
    else:
        assert torch.isnan(out[0])
    assert torch.equal(out[5],partials.sum(-1))
    assert torch.equal(out[6],torch.full((batch,),65*heads,device="cuda",dtype=torch.float32))
