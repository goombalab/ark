"""Constructed Linear ownership: tails, bias, storage lifecycle and replay."""
import copy

import pytest
import torch
import torch.nn.functional as F

from fla.modules.linear import Linear, Projection
from tests.modules.decode_test_utils import policy_check

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def owner(width=128, outputs=(64, 24, 4), bias_mode="mixed", pack=True, bias_index=None):
    return Linear({f"p{i}": Projection(width, n, bias=bias_mode == "all" or
                   (bias_mode == "mixed" and i == (len(outputs) - 1 if bias_index is None else bias_index)))
                   for i, n in enumerate(outputs)}, pack=pack).cuda().bfloat16().eval()


def check(model, x, policy):
    actual = model(x)
    for name, module in model.named_children():
        bias = None if module.bias is None else module.bias.double()
        reference = F.linear(x.double(), module.weight.double(), bias)
        baseline = module(x)
        assert torch.isfinite(actual[name]).all()
        policy.assert_close(actual[name].double(), reference,
                            baseline=baseline.double(), kind="forward")
    return actual


@pytest.mark.parametrize("bias_mode", ["none", "mixed", "all"])
@pytest.mark.parametrize("batch", [1, 7, 8, 16, 17, 63, 64, 65, 512])
@pytest.mark.parametrize("width", [63, 1023, 1024, 2560])
@pytest.mark.parametrize("strided", [False, True])
@torch.inference_mode()
def test_packed_projections_match_oracle_with_unaligned_widths(batch, width, strided, bias_mode, precision_policy):
    torch.manual_seed(41)
    model = owner(width, (3, 20, 64), bias_mode, bias_index=1)
    x = torch.randn(batch, 1, width * (2 if strided else 1), device="cuda", dtype=torch.bfloat16)
    if strided:
        x = x[..., ::2]
    pointers = [p.data_ptr() for p in model.parameters()]
    check(model, x, precision_policy)
    assert pointers == [p.data_ptr() for p in model.parameters()]


@pytest.mark.parametrize("batch", [1, 16, 17])
@pytest.mark.parametrize("width", [2047, 2048, 2049, 2560])
@torch.inference_mode()
def test_biased_projection_boundaries(batch, width, precision_policy):
    torch.manual_seed(271)
    model = owner(width, (37, 74))
    x = torch.randn(batch, 1, width * 2, device="cuda", dtype=torch.bfloat16)[..., ::2]
    actual = model(x)
    for name, module in model.named_children():
        def reference(dtype):
            value = x.to(dtype) @ module.weight.to(dtype).T
            if module.bias is not None:
                value += module.bias.to(dtype)
            return value
        precision_policy.assert_close(actual[name].double(), reference(torch.float64),
                                      baseline=reference(torch.float32).to(x.dtype).double(), kind="forward")


@pytest.mark.parametrize("batch", [1, 7, 8, 16, 17, 64])
@pytest.mark.parametrize("width", [63, 1023, 1024, 1025, 2560])
@pytest.mark.parametrize("outputs", [(4, 4), (3, 17), (20, 32)])
@torch.inference_mode()
def test_packed_projections_match_independent_oracle(batch, width, outputs, precision_policy):
    torch.manual_seed(41)
    model = owner(width, outputs, bias_index=0)
    x = torch.randn(batch, 1, width, device="cuda", dtype=torch.bfloat16)
    check(model, x, precision_policy)


@pytest.mark.parametrize("batch", [1, 63, 64, 65])
@pytest.mark.parametrize("scale", [1., 1048576.])
@torch.inference_mode()
def test_packed_projections_preserve_bias_cancellation(batch, scale, precision_policy):
    model = owner(17, (5, 5))
    for module in model.children():
        module.weight.zero_()
        module.weight[:, 0] = scale
        module.weight[:, 1] = -scale
        module.weight[:, 2] = .5
    model.get_submodule("p1").bias.fill_(-.5)
    check(model, torch.ones(batch, 1, 17, device="cuda", dtype=torch.bfloat16), precision_policy)


@pytest.mark.parametrize("pack", [False, True])
@torch.inference_mode()
def test_parameters_checkpoint_conversion_and_replay(pack, precision_policy):
    torch.manual_seed(40)
    model = owner(17, (5, 3), pack=pack)
    ids = [id(p) for p in model.parameters()]
    keys = tuple(model.state_dict())
    x = torch.randn(7, 1, 17, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        model(x)
    if pack:
        assert torch.count_nonzero(model._packed_bias[:5]) == 0
        assert torch.count_nonzero(model._packed_bias[8:]) == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = model(x)
    pointers = [p.data_ptr() for p in model.parameters()]
    for change in (.25, -.5):
        checkpoint = {n: p.clone() for n, p in model.state_dict().items()}
        checkpoint["p1.bias"].add_(change)
        model.load_state_dict(checkpoint)
        x.normal_()
        graph.replay()
        expected = check(model, x, precision_policy)
        for name in captured:
            torch.testing.assert_close(captured[name], expected[name], rtol=0, atol=0)
    assert pointers == [p.data_ptr() for p in model.parameters()]
    assert ids == [id(p) for p in model.parameters()]
    assert keys == tuple(model.state_dict())
    # Parameter replacement is explicit loading work and requires graph recapture.
    model.load_state_dict({n: p.clone() for n, p in model.state_dict().items()}, assign=True)
    check(model, x, precision_policy)
    model.float().bfloat16()
    check(model, x, precision_policy)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("pack", [False, True])
@torch.inference_mode()
def test_linear_projections_match_native_modules_across_storage_dtypes(dtype, pack):
    model = owner(17, (5, 3), pack=pack).to(dtype)
    x = torch.randn(2, 1, 17, device="cuda", dtype=dtype)
    for name, out in model(x).items():
        torch.testing.assert_close(out, model.get_submodule(name)(x), rtol=0, atol=0)


@pytest.mark.parametrize("pack", [False, True])
@pytest.mark.parametrize("change", ["hook", "forward"])
@torch.inference_mode()
def test_linear_projections_preserve_child_hooks_and_forward_overrides(pack, change):
    model = owner(pack=pack)
    x = torch.randn(2, 1, 128, device="cuda", dtype=torch.bfloat16)
    before = model(x)["p0"]
    child = model.get_submodule("p0")
    if change == "hook":
        child.register_forward_hook(lambda module, args, output: output + 1)
    else:
        child.forward = lambda value: F.linear(value, child.weight) + 1
    torch.testing.assert_close(model(x)["p0"], before + 1, rtol=0, atol=0)


def test_tied_unpacked_parameters():
    model = owner(17, (5, 5), "none", pack=False)
    model.get_submodule("p1").weight = model.get_submodule("p0").weight
    x = torch.randn(2, 1, 17, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    actual = model(x)
    torch.testing.assert_close(actual["p0"], actual["p1"], rtol=0, atol=0)
    sum(v.float().sum() for v in actual.values()).backward()
    assert model.get_submodule("p0").weight.grad is not None


@pytest.mark.parametrize("batch", [8, 16, 64])
@torch.inference_mode()
def test_packed_projections_match_oracle_at_production_widths(batch, precision_policy):
    torch.manual_seed(77)
    model = owner(1024, (1024, 256, 256, 4, 1024, 4))
    x = torch.randn(batch, 1, 1024, device="cuda", dtype=torch.bfloat16)
    check(model, x, precision_policy)
    assert model._packed_weight.shape[0] % 64 == 0



def _regression_owner(bias):
    # Original q/k/v initialization order and dimensions are part of these
    # numerical regression fixtures; keep them separate from the small owner.
    return Linear({"q": Projection(128, 64), "k": Projection(128, 24),
                   "v": Projection(128, 4, bias=bias)}).cuda().bfloat16().eval()


@pytest.mark.parametrize('batch',[1,7,8,9,16,65])
@pytest.mark.parametrize('bias',[False,True])
@pytest.mark.parametrize('strided',[False,True])
def test_packed_reference_and_live_mutations(batch,bias,strided,precision_policy):
    torch.manual_seed(40)
    m=_regression_owner(bias).cuda().bfloat16().eval();keys=list(m.state_dict());ids=[id(p) for p in m.parameters()]
    original=copy.deepcopy(m)
    x=torch.randn(batch,1,256 if strided else 128,device='cuda',dtype=torch.bfloat16)
    if strided:x=x[...,::2]
    with torch.no_grad():
        for iteration in range(3):
            out=m(x)
            for name,a in out.items():
                module=getattr(m,name)
                ref=F.linear(x.double(),module.weight.double(),None if module.bias is None else module.bias.double())
                eager=F.linear(x.float(),module.weight.float(),None if module.bias is None else module.bias.float()).to(x.dtype)
                precision_policy.assert_close(a.double(), ref, kind='forward',
                                              baseline=eager.double())
            if iteration==0:
                m.q.weight.add_(.125)
                if bias:m.v.bias.sub_(.25)
            elif iteration==1:m.load_state_dict(original.state_dict())
    assert list(m.state_dict())==keys and [id(p) for p in m.parameters()]==ids
    assert sum(p.numel() for p in m.parameters())==sum(p.numel() for p in original.parameters())
    # dtype/device movement invalidates the storage bundle and can rebuild it.
    m.float();assert '_decode_linear_bundles' not in m.__dict__
    m.bfloat16()
    with torch.no_grad():m(x)


def test_training_gradients_and_optimizer_after_pack():
    torch.manual_seed(44)
    m=_regression_owner(True).cuda().bfloat16().eval();base=copy.deepcopy(m)
    base.pack=False
    x=torch.randn(8,1,128,device='cuda',dtype=torch.bfloat16)
    with torch.no_grad():m(x)
    m.train();base.train()
    for module in (m,base):
        inp=x.clone().requires_grad_();loss=sum(o.float().square().sum() for o in module(inp).values());loss.backward()
        module.input_grad=inp.grad
    torch.testing.assert_close(m.input_grad,base.input_grad,rtol=0,atol=0)
    for a,b in zip(m.parameters(),base.parameters()):torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
    torch.optim.SGD(m.parameters(),lr=.001).step();torch.optim.SGD(base.parameters(),lr=.001).step()
    m.eval();base.eval()
    with torch.no_grad():
        for n,a in m(x).items():
            p=getattr(base,n);ref=F.linear(x.double(),p.weight.double(),p.bias.double() if p.bias is not None else None)
            policy_check(a,ref,p(x))


def test_packed_projections_cuda_graph_replay_reads_live_parameters():
    m=_regression_owner(True).cuda().bfloat16().eval();x=torch.randn(8,1,128,device='cuda',dtype=torch.bfloat16)
    with torch.no_grad():
        m(x);stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):m(x)
        stream.synchronize();g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):out=m(x)
        m.q.weight.add_(.5);m.v.bias.add_(1)
        g.replay();torch.cuda.synchronize()
        expected=m(x)
        for a,b in zip(out.values(),expected.values()):torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_packed_parameter_replacement():
    m=_regression_owner(True).cuda().bfloat16().eval();x=torch.randn(8,1,128,device='cuda',dtype=torch.bfloat16)
    with torch.no_grad():
        m(x)
        m.v.weight=torch.nn.Parameter(torch.randn_like(m.v.weight)*.1)
        out=m(x)["v"]
        ref=F.linear(x.double(),m.v.weight.double(),m.v.bias.double())
        policy_check(out,ref,F.linear(x.float(),m.v.weight.float(),m.v.bias.float()).to(x.dtype))


def test_bias_rounding_singleton_meets_precision_contract(precision_policy):
    torch.manual_seed(40);m=_regression_owner(True).cuda().bfloat16().eval()
    x=torch.randn(1,1,256,device='cuda',dtype=torch.bfloat16)[...,::2]
    with torch.no_grad():
        outputs=m(x)
        assert outputs is not None
        for n,out in outputs.items():
            module = getattr(m, n)
            bias = None if module.bias is None else module.bias.double()
            ref = F.linear(x.double(), module.weight.double(), bias)
            baseline = F.linear(x.float(), module.weight.float(),
                                None if bias is None else bias.float()).to(x.dtype)
            precision_policy.assert_close(out.double(), ref, kind='forward',
                                          baseline=baseline.double())



def test_packed_bias_keeps_training_gradients():
    model = owner(17, (5, 3))
    with torch.inference_mode():
        model(torch.zeros(2, 1, 17, device="cuda", dtype=torch.bfloat16))
    model.train()
    x = torch.randn(2, 1, 17, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sum(value.float().sum() for value in model(x).values()).backward()
    torch.testing.assert_close(model.p1.bias.grad, torch.full_like(model.p1.bias, 2), rtol=0, atol=0)
    assert x.grad is not None and all(p.grad is not None for p in model.parameters())


@torch.no_grad()
def test_packed_linear_bias_cancellation_and_parameter_updates():
    # Original CPU/FP32 cancellation gate, separate from BF16 inference coverage.
    model = Linear({"plain": Projection(3, 2), "biased": Projection(3, 1, bias=True)})
    for child in model.children():
        child.weight.copy_(torch.tensor([1048576., -1048576., .5]).expand_as(child.weight))
    model.biased.bias.fill_(-.5)
    ids = [id(p) for p in model.parameters()]
    x = torch.ones(7, 1, 6)[..., ::2]
    for name, value in model(x).items():
        child = model.get_submodule(name)
        torch.testing.assert_close(value, F.linear(x, child.weight, child.bias), rtol=0, atol=0)
    assert torch.count_nonzero(model(x)["biased"]) == 0
    model.biased.bias.add_(1)
    torch.testing.assert_close(model(x)["biased"], torch.ones(7, 1, 1), rtol=0, atol=0)
    assert ids == [id(p) for p in model.parameters()]


@torch.inference_mode()
def test_bias_pack_parameters_checkpoint_and_replay():
    model = owner(17, (5, 3))
    x = torch.randn(7, 1, 17, device="cuda", dtype=torch.bfloat16)
    ids = [id(p) for p in model.parameters()]
    keys = tuple(model.state_dict())
    model(x)
    assert torch.count_nonzero(model._packed_bias[:5]) == 0
    assert torch.count_nonzero(model._packed_bias[8:]) == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = model(x)
    graph.replay()
    first = {name: value.clone() for name, value in output.items()}
    checkpoint = {name: value.clone() for name, value in model.state_dict().items()}
    checkpoint["p1.bias"].add_(1)
    model.load_state_dict(checkpoint)
    graph.replay()
    torch.testing.assert_close(output["p0"], first["p0"], rtol=0, atol=0)
    torch.testing.assert_close(output["p1"], model.p1(x), rtol=.01, atol=.01)
    model.p1.bias = torch.nn.Parameter(torch.zeros_like(model.p1.bias))
    new_id = id(model.p1.bias)
    replacement = model(x)
    assert id(model.p1.bias) == new_id
    torch.testing.assert_close(replacement["p1"], model.p1(x), rtol=.01, atol=.01)
    assert ids[:-1] == [id(p) for p in model.parameters()][:-1]
    assert keys == tuple(model.state_dict())
