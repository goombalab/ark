"""Loss capture, changing ignore masks, and reusable upstream gradients.

Numerical oracle assertions must use the selected --precision policy.
"""
import pytest
import torch
import torch.nn.functional as F
from fla.modules.fused_linear_cross_entropy import fused_linear_cross_entropy_loss as loss_fn

@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('reduction', ['mean', 'sum'])
@pytest.mark.parametrize('smooth', [0., .1])
def test_loss_reference_and_repeated_vjp(dtype, reduction, smooth, precision_policy):
    torch.manual_seed(617)
    xs = [(torch.randn(*shape, device='cuda', dtype=dtype)*.1).requires_grad_()
          for shape in [(17,32),(97,32),(97,)]]
    target=torch.randint(0,97,(17,),device='cuda');target[::3]=-100
    def oracle(xs):
        return F.cross_entropy(F.linear(xs[0],xs[1],xs[2])*.7,target,
                               reduction=reduction,label_smoothing=smooth)
    refs=[x.detach().double().requires_grad_() for x in xs]
    low=[x.detach().clone().requires_grad_() for x in xs]
    ref=oracle(refs);base=oracle(low)
    actual=loss_fn(xs[0],target,xs[1],xs[2],logit_scale=.7,reduction=reduction,label_smoothing=smooth)
    precision_policy.assert_close(actual.double(),ref,baseline=base.double(),kind='forward')
    for scale in (1., -.7, 0., 2.):
        a=torch.autograd.grad(actual,xs,torch.full_like(actual,scale),retain_graph=True)
        r=torch.autograd.grad(ref,refs,torch.full_like(ref,scale),retain_graph=True)
        b=torch.autograd.grad(base,low,torch.full_like(base,scale),retain_graph=True)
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
        target=torch.randint(0,97,(33,),device='cuda');upstream=torch.ones((),device='cuda')
        def run():
            loss=loss_fn(xs[0],target,xs[1],xs[2],reduction=reduction,use_l2warp=l2warp)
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
    loss=loss_fn(x,target,w,reduction=reduction)
    gradients=torch.autograd.grad(loss,(x,w))
    # Existing fused-loss empty-target contract is exactly zero.
    assert loss.item()==0
    for g in gradients:assert torch.count_nonzero(g)==0


@pytest.mark.parametrize("mode", [
    "eager", "compile", "cudagraph", "compile_cudagraph",
    "fullgraph_compile", "fullgraph_compile_cudagraph",
])
def test_chunked_loss_execution_modes(mode, precision_policy):
    # Eight independently written chunks exercise the formerly unsafe mutated
    # loss views. Tiny-vocabulary model tests produce only one loss chunk.
    from tests.ark_execution_modes import TrainingExecution
    torch.manual_seed(619)
    x = (torch.randn(512, 128, device="cuda") * .1).requires_grad_()
    weight = (torch.randn(1024, 128, device="cuda") * .1).requires_grad_()
    bias = torch.zeros(1024, device="cuda", requires_grad=True)
    labels = torch.randint(1024, (512,), device="cuda")

    def forward(x, labels):
        return (loss_fn(x, labels, weight, bias, num_chunks=8),)

    run = TrainingExecution(forward, (x, labels), (weight, bias), mode)
    for step in range(3):
        with torch.no_grad():
            x.add_(.001)
            weight.add_(.0001)
            labels.random_(0, 1024)
            labels[::step + 2] = -100
        refs = [t.detach().double().requires_grad_() for t in (x, weight, bias)]
        baseline_inputs = [t.detach().clone().requires_grad_() for t in (x, weight, bias)]
        reference = F.cross_entropy(F.linear(*refs), labels)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            baseline = F.cross_entropy(F.linear(*baseline_inputs), labels)
        got, gradients = run.run()
        ref_grads = torch.autograd.grad(reference, refs)
        base_grads = torch.autograd.grad(baseline, baseline_inputs)
        precision_policy.assert_close(
            got[0].double(), reference, baseline=baseline.double(), kind="forward")
        for actual, expected, low in zip(gradients, ref_grads, base_grads):
            precision_policy.assert_close(
                actual.double(), expected, baseline=low.double(), kind="backward")
