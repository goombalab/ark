# -*- coding: utf-8 -*-

import pytest
import torch
import torch.nn.functional as F

from fla.modules import FusedCrossEntropyLoss, FusedLinearCrossEntropyLoss
from fla.modules.fused_linear_cross_entropy import fused_linear_cross_entropy_loss
from fla.utils import assert_close, device, device_platform


@pytest.mark.parametrize("B", [2])
@pytest.mark.parametrize("T", [512, 1024])
@pytest.mark.parametrize("D", [1024, 2048])
@pytest.mark.parametrize("V", [32000, 100000])
@pytest.mark.parametrize("reduction", ['mean'])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.skipif(
    device_platform == 'intel',
    reason="Intel Triton Failure"
)
def test_fused_cross_entropy(B: int, T: int, D: int, V: int, reduction: str, dtype: torch.dtype, precision_policy):
    torch.manual_seed(42)
    logits = torch.randn(B * T, V).to(device).to(dtype=dtype).requires_grad_()
    target = torch.randint(0, V, (B, T,)).to(device)
    target = torch.cat((target[..., 1:], torch.full_like(target[..., :1], -100)), -1)
    target = target.flatten()

    ref = F.cross_entropy(logits.float(), target, reduction=reduction)
    do = torch.randn_like(ref)

    ref.backward(do)
    ref_d, logits.grad = logits.grad.clone(), None

    tri = FusedCrossEntropyLoss(reduction=reduction)(logits, target)
    assert tri.dtype == ref.dtype == do.dtype == torch.float32
    tri.backward(do)
    tri_d, logits.grad = logits.grad.clone(), None

    assert_close(" o", ref, tri, ratio=1e-2)
    assert_close("dl", ref_d, tri_d, ratio=1e-2)


@pytest.mark.parametrize("B", [2])
@pytest.mark.parametrize("T", [512, 1024])
@pytest.mark.parametrize("D", [1024, 2048])
@pytest.mark.parametrize("V", [32000, 100000])
@pytest.mark.parametrize("scale", [1., 0.5])
@pytest.mark.parametrize("reduction", ['mean'])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.skipif(
    device_platform == 'intel',
    reason="Intel Triton Failure"
)
def test_fused_linear_cross_entropy(
    B: int, T: int, D: int, V: int, scale: float, reduction: str, dtype: torch.dtype, precision_policy,
):
    torch.manual_seed(42)

    x = torch.randn(B * T, D).to(device).to(dtype=dtype).requires_grad_()
    target = torch.randint(0, V, (B, T,)).to(device)
    target = torch.cat((target[..., 1:], torch.full_like(target[..., :1], -100)), -1)
    target = target.flatten()
    weight = torch.randn(V, D).to(device).to(dtype=dtype).requires_grad_()
    bias = torch.randn(V).to(device).to(dtype=dtype).requires_grad_()

    # Outside autocast the linear output is stored in the activation dtype.
    # The eager loss widens that stored value for scaling and normalization.
    logits = F.linear(x, weight, bias)
    ref = F.cross_entropy(logits.float() * scale, target, reduction=reduction)
    do = torch.randn_like(ref)

    ref.backward(do)
    ref_dx, x.grad = x.grad.clone(), None
    ref_dw, weight.grad = weight.grad.clone(), None
    ref_db, bias.grad = bias.grad.clone(), None

    tri = FusedLinearCrossEntropyLoss(logit_scale=scale, reduction=reduction)(x, target, weight, bias)
    assert tri.dtype == ref.dtype == do.dtype == torch.float32
    tri.backward(do)
    tri_dx, x.grad = x.grad.clone(), None
    tri_dw, weight.grad = weight.grad.clone(), None
    tri_db, bias.grad = bias.grad.clone(), None

    assert_close(" o", ref, tri, ratio=1e-2)
    assert_close("dx", ref_dx, tri_dx, ratio=1e-2)
    assert_close("dw", ref_dw, tri_dw, ratio=1e-2)
    assert_close("db", ref_db, tri_db, ratio=1e-2)


def _eager_bf16_logits_loss(
    x, weight, bias, target, *, logit_scale=1.0, reduction="mean", label_smoothing=0.0,
):
    """Independent BF16 GEMMs with FP32 logits and cross-entropy.

    Return the unscaled VJP in FP32. The caller applies the scalar cotangent
    before casting to activation and master parameter storage dtypes.
    """
    x_bf16, weight_bf16 = x.detach().bfloat16(), weight.detach().bfloat16()
    logits = torch.mm(x_bf16, weight_bf16.T, out_dtype=torch.float32)
    if bias is not None:
        logits = logits + bias.detach().float()
    logits.requires_grad_()
    loss = F.cross_entropy(
        logits * logit_scale, target, reduction=reduction, label_smoothing=label_smoothing,
    )
    (dlogits,) = torch.autograd.grad(loss, logits)
    dlogits = dlogits.bfloat16()
    gradients = (
        torch.mm(dlogits, weight_bf16, out_dtype=torch.float32),
        torch.mm(dlogits.T.contiguous(), x_bf16, out_dtype=torch.float32),
    )
    if bias is not None:
        gradients += (dlogits.sum(0, dtype=torch.float32),)
    return loss.detach(), gradients


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('reduction', ['mean', 'sum'])
@pytest.mark.parametrize('smooth', [0., .1])
def test_loss_reference_and_repeated_vjp(dtype, reduction, smooth, precision_policy):
    torch.manual_seed(617)
    xs = [
        (torch.randn(*shape, device="cuda", dtype=storage_dtype) * .1).requires_grad_()
        for shape, storage_dtype in (((17, 32), dtype), ((97, 32), torch.float32), ((97,), torch.float32))
    ]
    target=torch.randint(0,97,(17,),device='cuda');target[::3]=-100
    def oracle(xs):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=xs[0].dtype == torch.bfloat16):
            return F.cross_entropy(F.linear(xs[0],xs[1],xs[2])*.7,target,
                                   reduction=reduction,label_smoothing=smooth)
    refs=[x.detach().double().requires_grad_() for x in xs]
    low=[x.detach().clone().requires_grad_() for x in xs]
    ref = oracle(refs)
    if dtype == torch.bfloat16:
        base, base_unit_gradients = _eager_bf16_logits_loss(
            *low, target, logit_scale=.7, reduction=reduction, label_smoothing=smooth,
        )
    else:
        base = oracle(low)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        actual=fused_linear_cross_entropy_loss(xs[0],target,xs[1],xs[2],logit_scale=.7,reduction=reduction,label_smoothing=smooth)
    precision_policy.assert_close(actual.double(),ref,baseline=base.double(),kind='forward')
    for scale in (1., -.7, 0., 2.):
        upstream = torch.full_like(base, scale)
        assert actual.dtype == base.dtype == upstream.dtype == torch.float32
        a = torch.autograd.grad(actual, xs, upstream, retain_graph=True)
        r = torch.autograd.grad(ref, refs, upstream.double(), retain_graph=True)
        if dtype == torch.bfloat16:
            b = tuple((gradient * upstream).to(x.dtype) for gradient, x in zip(base_unit_gradients, xs))
        else:
            b = torch.autograd.grad(base, low, upstream, retain_graph=True)
        for got,want,baseline in zip(a,r,b):
            precision_policy.assert_close(got.double(),want,baseline=baseline.double(),kind='backward')

@pytest.mark.parametrize('l2warp', [False, True])
@pytest.mark.parametrize('reduction', ['mean', 'sum'])
def test_replay_changed_labels_and_upstream(l2warp,reduction,precision_policy):
    torch.manual_seed(618)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        xs=[torch.randn(*shape,device='cuda',dtype=torch.bfloat16).requires_grad_()
            for shape in [(33,32),(97,32),(97,)]]
        xs = [xs[0], *[x.detach().float().requires_grad_() for x in xs[1:]]]
        target=torch.randint(0,97,(33,),device='cuda');upstream=torch.ones((),device='cuda')
        def run():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss=fused_linear_cross_entropy_loss(xs[0],target,xs[1],xs[2],reduction=reduction,use_l2warp=l2warp)
            return loss,torch.autograd.grad(loss,xs,upstream)
        for _ in range(3):run()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):loss,grads=run()
    for stride,scale in ((2,-.7),(3,0.),(5,2.)):
        with torch.cuda.stream(stream):
            target.copy_(torch.randint(0,97,target.shape,device='cuda'));target[::stride]=-100
            upstream.fill_(scale);xs[0].data.add_(.01)
            graph.replay()
            expected,expected_grads=run()
        torch.cuda.synchronize()
        assert torch.equal(loss,expected)
        for a,b in zip(grads,expected_grads):
            assert torch.equal(a,b)
            precision_policy.assert_close(a.double(),b.double(),baseline=b.double(),kind='backward')

@pytest.mark.parametrize('reduction', ['mean', 'sum'])
def test_all_ignored_preserves_zero_extension(reduction):
    x=torch.randn(9,16,device='cuda',requires_grad=True)
    w=torch.randn(33,16,device='cuda',requires_grad=True)
    target=torch.full((9,),-100,device='cuda')
    loss=fused_linear_cross_entropy_loss(x,target,w,reduction=reduction)
    gradients=torch.autograd.grad(loss,(x,w))
    # Existing fused-loss empty-target contract is exactly zero.
    assert loss.item()==0
    for g in gradients:assert torch.count_nonzero(g)==0


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('rows,width', [(256,1024),(2048,1024),(256,2560)])
def test_amp_loss_modes(rows,width,dtype,ark_execution,precision_policy):
    torch.manual_seed(193)
    x=torch.randn(rows,width,device='cuda',dtype=dtype,requires_grad=True)
    w=(torch.randn(32000,width,device='cuda')*.02).requires_grad_()
    target=torch.randint(32000,(rows,),device='cuda');target[::3]=-100
    def f(x,w,target):
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            return fused_linear_cross_entropy_loss(x,target,w)
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        run=ark_execution.operator(f,(x,w,target))
    for step in range(2):
        actual_x=(x.detach()+step*.01).requires_grad_()
        labels=target.clone();labels[::2+step]=-100
        actual = run(actual_x, w, labels)
        baseline, base_unit_gradients = _eager_bf16_logits_loss(actual_x, w, None, labels)
        upstream = torch.ones_like(baseline)
        assert actual.dtype == baseline.dtype == upstream.dtype == torch.float32
        grads = torch.autograd.grad(actual, (actual_x, w), upstream)
        bg = tuple(gradient.to(x.dtype) for gradient, x in zip(base_unit_gradients, (actual_x, w)))
        xr = actual_x.detach().double().requires_grad_()
        wr = w.detach().double().requires_grad_()
        ref = F.cross_entropy(F.linear(xr, wr), labels)
        rg = torch.autograd.grad(ref, (xr, wr), upstream.double())
        precision_policy.assert_close(actual.double(),ref,baseline=baseline.double(),kind='forward')
        for a,r,b in zip(grads,rg,bg):
            precision_policy.assert_close(a.double(),r,baseline=b.double(),kind='backward')
