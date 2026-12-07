"""Decode normalization coverage."""

import pytest
import torch
import torch.nn.functional as F

from fla.modules import layernorm as normalization_module
from fla.modules.activations import LOG_ACT2FN
from fla.ops.utils.decay import scaled_log_sigmoid
from fla.modules.layernorm import grouped_norms as norms
from fla.modules.layernorm import RMSNorm

from tests.modules.decode_test_utils import policy_check


@pytest.mark.parametrize('rows', [(1, 0, 7, 3), (5, 2, 5, 2), (0, 0, 0, 0), (129, 31, 129, 31)])
@pytest.mark.parametrize('width', [63, 128])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('mode', [None, '1+elu', 'relu', 'exp'])
@torch.inference_mode()
def test_compact_norm_groups(rows, width, dtype, mode, precision_policy, monkeypatch):
    torch.manual_seed(74)
    xs = tuple(torch.randn(r, width * 2, device='cuda', dtype=dtype)[:, ::2] for r in rows)
    mods = tuple(RMSNorm(width).cuda().to(dtype) for _ in xs)
    for x, m in zip(xs, mods):
        m.weight.uniform_(0.7, 1.3)
        if x.numel():
            x[0].zero_()  # Includes structural -inf for the ReLU log map.
    original = normalization_module.grouped_norm_kernel
    grids = []
    class CheckedKernel:
        def __getitem__(self, grid):
            def run(*args, **kwargs):
                grids.append(grid)
                assert grid == (sum(rows),)
                for y in args[8:14]:
                    y.fill_(float('nan'))
                compiled = original[grid](*args, **kwargs)
                assert compiled.n_spills == 0
                return compiled
            return run
    monkeypatch.setattr(normalization_module, 'grouped_norm_kernel', CheckedKernel())
    actual = normalization_module.grouped_norms(xs, mods, log_mode=mode)
    ys, logs = actual if mode else (actual, ())
    for x, m, y in zip(xs, mods, ys):
        assert not torch.isnan(y).any()
        if not x.numel():
            continue
        reference = x.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + m.eps) * m.weight.double()
        baseline = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + m.eps) * m.weight.float()).to(dtype)
        precision_policy.assert_close(y.double(), reference, kind='forward', baseline=baseline.double())
    # Conditional feature-map reference preserves the required output rounding
    # boundary; normalization itself is checked independently above.
    for y, z in zip(ys[:2], logs):
        assert not torch.isnan(z).any()
        v = y.double()
        if mode == '1+elu':
            ref = torch.where(v >= 0, torch.log1p(v.clamp_min(0)), v)
        elif mode == 'relu':
            ref = torch.where(v > 0, torch.log(v.clamp_min(torch.finfo(torch.float64).tiny)), -torch.inf)
        else:
            ref = v
        torch.testing.assert_close(z.double(), ref, rtol=2e-6, atol=2e-7)
    if dtype in (torch.bfloat16, torch.float32) and sum(rows):
        assert grids == [(sum(rows),)]


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_compact_norm_graph_replay(dtype):
    torch.manual_seed(91)
    storage = torch.randn(8, 1, (7 + 3) * 65, device='cuda', dtype=dtype)
    q = storage[..., :7 * 65].view(8, 1, 7, 65)
    k = storage[..., 7 * 65:].view(8, 1, 3, 65)
    xs = (q, k, q, k)
    mods = tuple(RMSNorm(65).cuda().to(dtype) for _ in xs)
    for _ in range(3):
        normalization_module.grouped_norms(xs, mods, log_mode='1+elu')
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ys, logs = normalization_module.grouped_norms(xs, mods, log_mode='1+elu')
    for _ in range(3):
        storage.mul_(-0.5)
        graph.replay()
        expected = normalization_module.grouped_norms(xs, mods, log_mode='1+elu')
        for a, b in zip(ys + logs, expected[0] + expected[1]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize('mode', [None, '1+elu', 'relu', 'exp'])
@pytest.mark.parametrize('rows', [(1, 0, 7, 3), (0, 0, 0, 0), (129, 31, 129, 31)])
@pytest.mark.parametrize('width', [1, 63, 128])
@pytest.mark.parametrize('consumer', ['normalized', 'log', 'both'])
@pytest.mark.parametrize('tied', [False, True])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_compact_norm_backward(mode, rows, width, consumer, tied, dtype, precision_policy):
    from fla.modules.activations import LOG_ACT2FN

    torch.manual_seed(574)
    xs = tuple(torch.randn(r, width * 2, device='cuda', dtype=dtype)[:, ::2]
               .requires_grad_() for r in rows)
    mods = tuple(RMSNorm(width).cuda().to(dtype) for _ in xs)
    if tied:
        mods = (mods[0],) * len(xs)
    with torch.no_grad():
        for x, m in zip(xs, mods):
            m.weight.uniform_(0.7, 1.3)
            if x.numel():
                x[0].zero_()
    values = normalization_module.grouped_norms(xs, mods, log_mode=mode)
    actual = (*values[0], *values[1]) if mode else values
    if torch.cuda.get_device_capability(xs[0].device) == (9, 0):
        assert type(actual[0].grad_fn).__name__ == '_GroupedNormBackward'
    normalized = tuple(m(x) for m, x in zip(mods, xs))
    baseline = (*normalized, *(LOG_ACT2FN[mode](x) for x in normalized[:2])) if mode else normalized
    ox = tuple(x.detach().double().requires_grad_() for x in xs)
    # Preserve the actual parameter storage boundary (including tied-weight
    # accumulation), while keeping the internal activation VJP in FP64.
    ow = tuple(m.weight.detach().clone().requires_grad_() for m in mods)
    if tied:
        ow = (ow[0],) * len(xs)
    oy = tuple(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + m.eps) * w
               for x, w, m in zip(ox, ow, mods))
    # Recurrent preactivations stay in working precision; attention outputs
    # retain their storage boundary and its VJP.
    oy = tuple(y if mode is not None and i < 2 else y.to(dtype)
               for i, y in enumerate(oy))
    oracle = (*oy, *(LOG_ACT2FN[mode](x.double()) for x in oy[:2])) if mode else oy
    # Structural -inf log features have zero derivative on absent ReLU mass.
    selection = slice(None) if mode is None or consumer == 'both' else (
        slice(0, 4) if consumer == 'normalized' else slice(4, 6))
    actual, baseline, oracle = (v[selection] for v in (actual, baseline, oracle))
    grads = tuple(torch.randn(*v.shape[:-1], width * 2, device=v.device, dtype=v.dtype)[..., ::2]
                  for v in actual)
    params = (*xs, *(m.weight for m in mods))
    ag = torch.autograd.grad(actual, params, grads, allow_unused=True)
    bg = torch.autograd.grad(baseline, params, grads, allow_unused=True)
    og = torch.autograd.grad(oracle, (*ox, *ow), tuple(g.double() for g in grads), allow_unused=True)
    for a, b, o in zip(actual, baseline, oracle):
        assert a.shape == b.shape == o.shape
        finite = torch.isfinite(o)
        torch.testing.assert_close(a[~finite].double(), o[~finite].double(), rtol=0, atol=0)
        if finite.any():
            precision_policy.assert_close(a[finite].double(), o[finite], baseline=b[finite].double(), kind='forward')
    for a, b, o, p in zip(ag, bg, og, params):
        a = torch.zeros_like(p) if a is None else a
        b = torch.zeros_like(p) if b is None else b
        o = torch.zeros_like(p, dtype=torch.float64) if o is None else o
        assert a.shape == b.shape == o.shape
        if a.numel():
            precision_policy.assert_close(a.double(), o, baseline=b.double(), kind='backward')


def test_compact_norm_backward_preserves_hooks():
    xs = tuple(torch.randn(2, 1, 3, 63, device='cuda', dtype=torch.bfloat16,
                           requires_grad=True) for _ in range(4))
    mods = tuple(RMSNorm(63).cuda().bfloat16() for _ in xs)
    calls = []
    handle = mods[0].register_forward_hook(lambda m, args, y: y * 2)
    backward = mods[0].register_full_backward_hook(lambda *args: calls.append('backward'))
    actual = normalization_module.grouped_norms(xs, mods)
    expected = tuple(m(x) for m, x in zip(mods, xs))
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, atol=0, rtol=0)
    sum(y.float().sum() for y in actual).backward()
    assert calls == ['backward']
    handle.remove()
    backward.remove()


@pytest.mark.parametrize('mode', [None, '1+elu', 'relu', 'exp'])
@pytest.mark.parametrize('requires', ['inputs', 'weights', 'both', 'tied'])
def test_compact_norm_packed_backward_compile(mode, requires):
    torch._dynamo.reset()
    torch.manual_seed(91)
    storage = torch.randn(2, 1, (7 + 3) * 65, device='cuda', dtype=torch.bfloat16)
    q = storage[..., :7 * 65].view(2, 1, 7, 65).requires_grad_(requires != 'weights')
    k = storage[..., 7 * 65:].view(2, 1, 3, 65).requires_grad_(requires != 'weights')
    xs = (q, k, q, k)
    mods = tuple(RMSNorm(65).cuda().bfloat16().requires_grad_(requires != 'inputs') for _ in xs)

    if requires == 'tied':
        mods = (mods[0],) * 4

    def run(*inputs):
        result = normalization_module.grouped_norms(inputs, mods, log_mode=mode)
        return (*result[0], *result[1]) if mode else result

    expected = run(*xs)
    actual = torch.compile(run, fullgraph=True)(*xs)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, rtol=0, atol=0)
    params = tuple(dict.fromkeys(x for x in (q, k, *(m.weight for m in mods)) if x.requires_grad))
    grads = tuple(torch.randn_like(x) for x in expected)
    # Check each tied-weight contribution separately: eager and compiled PyTorch
    # accumulate multiple BF16 contributions in different orders even without fusion.
    selections = [slice(i, i + 1) for i in range(len(actual))] if requires == 'tied' else [slice(None)]
    for selected in selections:
        eg = torch.autograd.grad(expected[selected], params, grads[selected], retain_graph=True, allow_unused=True)
        ag = torch.autograd.grad(actual[selected], params, grads[selected], retain_graph=True, allow_unused=True)
        for a, e, p in zip(ag, eg, params):
            a = torch.zeros_like(p) if a is None else a
            e = torch.zeros_like(p) if e is None else e
            torch.testing.assert_close(a, e, rtol=0, atol=0)


@pytest.mark.parametrize('mode', [None, '1+elu', 'relu', 'exp'])
@pytest.mark.parametrize('requires', ['inputs', 'weights', 'both', 'tied'])
def test_fp32_compiled_norm_reference(mode, requires, precision_policy):
    from fla.modules.activations import LOG_ACT2FN

    torch._dynamo.reset()
    torch.manual_seed(91)
    storage = torch.randn(2, 1, 650, device='cuda')
    q = storage[..., :455].view(2, 1, 7, 65).requires_grad_(requires != 'weights')
    k = storage[..., 455:].view(2, 1, 3, 65).requires_grad_(requires != 'weights')
    mods = tuple(RMSNorm(65).cuda().requires_grad_(requires != 'inputs') for _ in range(4))
    if requires == 'tied':
        mods = (mods[0],) * 4

    def fused(q, k):
        result = normalization_module.grouped_norms((q, k, q, k), mods, log_mode=mode)
        return (*result[0], *result[1]) if mode else result

    def separate(q, k):
        ys = tuple(m(x) for m, x in zip(mods, (q, k, q, k)))
        return (*ys, *(LOG_ACT2FN[mode](y) for y in ys[:2])) if mode else ys

    actual = torch.compile(fused, fullgraph=True)(q, k)
    baseline = torch.compile(separate, fullgraph=True)(q, k)
    oq, ok = (x.detach().double().requires_grad_(x.requires_grad) for x in (q, k))
    weights = tuple(m.weight.detach().clone().requires_grad_(m.weight.requires_grad) for m in mods)
    if requires == 'tied':
        weights = (weights[0],) * 4
    ys = tuple((x * torch.rsqrt(x.square().mean(-1, keepdim=True) + m.eps) * w).float()
               for x, w, m in zip((oq, ok, oq, ok), weights, mods))
    oracle = (*ys, *(LOG_ACT2FN[mode](y.double()) for y in ys[:2])) if mode else ys
    for a, b, o in zip(actual, baseline, oracle):
        finite = torch.isfinite(o)
        torch.testing.assert_close(a[~finite].double(), o[~finite].double(), rtol=0, atol=0)
        precision_policy.assert_close(a[finite].double(), o[finite], baseline=b[finite].double(), kind='forward')
    params = tuple(dict.fromkeys(x for x in (q, k, *(m.weight for m in mods)) if x.requires_grad))
    oracle_params = tuple(dict.fromkeys(x for x in (oq, ok, *weights) if x.requires_grad))
    grads = tuple(torch.randn_like(x) for x in actual)
    ag = torch.autograd.grad(actual, params, grads)
    bg = torch.autograd.grad(baseline, params, grads)
    og = torch.autograd.grad(oracle, oracle_params, tuple(g.to(o.dtype) for g, o in zip(grads, oracle)))
    for a, b, o in zip(ag, bg, og):
        precision_policy.assert_close(a.double(), o, baseline=b.double(), kind='backward')


@pytest.mark.parametrize('width', [513, 16384])
def test_fp32_norm_width_boundary(width, precision_policy):
    test_compact_norm_backward('1+elu', (2, 1, 2, 1), width, 'both', False,
                               torch.float32, precision_policy)


def test_fp32_norm_width_limit():
    xs = tuple(torch.randn(1, 16385, device='cuda', requires_grad=True) for _ in range(4))
    mods = tuple(RMSNorm(16385).cuda() for _ in xs)
    with pytest.raises(RuntimeError, match='feature dim'):
        normalization_module.grouped_norms(xs, mods)


@pytest.mark.parametrize('width',[1,17,63,64,65,128,129,512,513,1024,2560])
@torch.inference_mode()
def test_head_norm(width,precision_policy):
 torch.manual_seed(42)
 mods=tuple(RMSNorm(width).cuda().bfloat16().eval() for _ in range(4))
 xs=tuple(torch.randn(2,1,3,width,device='cuda',dtype=torch.bfloat16) for _ in mods)
 ys=norms(xs,mods)
 for x,mod,y in zip(xs,mods,ys):
  ref=x.double()*torch.rsqrt(x.double().square().mean(-1,keepdim=True)+mod.eps)*mod.weight.double()
  base=(x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+mod.eps)*mod.weight.float()).to(x.dtype)
  precision_policy.assert_close(y.double(),ref,kind='forward',baseline=base.double())


@pytest.mark.parametrize('n',[63,64,65,128])
@pytest.mark.parametrize('rows',[1,31,32,33,129])
def test_grouped_norm_reference(n,rows):
    torch.manual_seed(n+rows)
    xs=tuple(torch.randn(r,n*2,device='cuda',dtype=torch.bfloat16)[:,::2] for r in (rows,max(1,rows//4),rows,max(1,rows//4)))
    mods=tuple(RMSNorm(n,eps=1e-6).cuda().bfloat16() for _ in xs)
    with torch.no_grad():
        for x,m,a in zip(xs,mods,norms(xs,mods)):
            ref=x.double()*torch.rsqrt(x.double().square().mean(-1,keepdim=True)+m.eps)*m.weight.double()
            policy_check(a,ref,m(x))


def test_norm_backward_fallback():
    xs=tuple(torch.randn(8,64,device='cuda',requires_grad=True) for _ in range(4))
    mods=tuple(RMSNorm(64).cuda() for _ in xs)
    out=norms(xs,mods);sum(o.square().sum() for o in out).backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in xs)
    assert all(m.weight.grad is not None for m in mods)


def test_grouped_norm_empty_and_extreme_rows():
    mods=tuple(RMSNorm(64,eps=1e-6).cuda().bfloat16() for _ in range(4))
    xs=(torch.empty(0,64,device='cuda',dtype=torch.bfloat16),
        torch.linspace(-1e15,1e15,64,device='cuda').bfloat16()[None],
        torch.zeros(1,64,device='cuda',dtype=torch.bfloat16),
        torch.full((1,64),1e-20,device='cuda',dtype=torch.bfloat16))
    with torch.no_grad():
        outputs=norms(xs,mods)
        assert outputs[0].numel()==0
        for x,m,a in zip(xs[1:],mods[1:],outputs[1:]):
            ref=x.double()*torch.rsqrt(x.double().square().mean(-1,keepdim=True)+m.eps)*m.weight.double()
            policy_check(a,ref,m(x))


def test_fused_large_element_offsets():
    # The third row starts beyond signed 32-bit element indexing.
    stride=2**30+128
    base=torch.empty(2*stride+64,device='cuda',dtype=torch.bfloat16)
    x=base.as_strided((3,1,1,64),(stride,64,64,1))
    x.fill_(1)
    mods=tuple(RMSNorm(64,eps=1e-6).cuda().bfloat16() for _ in range(4))
    with torch.no_grad():
        for a in norms((x,x,x,x),mods):torch.testing.assert_close(a,torch.ones_like(a),rtol=0,atol=0)
        raw=base.as_strided((3,1,4),(stride,4,1))
        torch.testing.assert_close(scaled_log_sigmoid(raw,4,is_decode=True),F.logsigmoid(raw.float())/4,rtol=1e-6,atol=1e-7)


def test_fused_stream_reuse():
    mods=tuple(RMSNorm(64,eps=1e-6).cuda().bfloat16() for _ in range(4))
    xs=tuple(torch.randn(8,1,4,64,device='cuda',dtype=torch.bfloat16) for _ in range(4))
    with torch.no_grad():
        expected=norms(xs,mods)
        streams=[torch.cuda.Stream(),torch.cuda.Stream()];outputs=[]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):outputs.append(norms(xs,mods))
        for stream in streams:stream.synchronize()
        for actual in outputs:
            for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.parametrize('mode',['1+elu','relu','exp'])
@pytest.mark.parametrize('batch',[0,1,7,8,33])
@pytest.mark.parametrize('width',[64,128])
@torch.inference_mode()
def test_norm_log_feature_boundary(mode,batch,width):
    torch.manual_seed(72)
    xs=tuple(torch.randn(batch,1,h,width*2,device='cuda',dtype=torch.bfloat16)[...,::2] for h in (16,4,16,4))
    mods=tuple(RMSNorm(width).cuda().bfloat16() for _ in xs)
    baseline=norms(xs,mods)
    ns,ls=norms(xs,mods,log_mode=mode)
    for a,b in zip(ns[2:],baseline[2:]):torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert all(y.dtype == torch.float32 for y in ns[:2])
    for a,b in zip(ls,ns[:2]):
        reference=LOG_ACT2FN[mode](b.double())
        counterpart=LOG_ACT2FN[mode](b)
        torch.testing.assert_close(torch.isneginf(a),torch.isneginf(reference),rtol=0,atol=0)
        mask=torch.isfinite(reference)
        if bool(mask.any()):
            error=(a.double()[mask]-reference[mask]).abs().max()
            budget=(counterpart.double()[mask]-reference[mask]).abs().max()
            assert error<=2*budget+1e-7
        torch.testing.assert_close(a,counterpart,rtol=1e-6,atol=1e-7,equal_nan=True)


@pytest.mark.parametrize('mode',['1+elu','relu','exp'])
def test_norm_log_training_fallback(mode):
    xs=tuple(torch.randn(2,1,2,64,device='cuda',requires_grad=True) for _ in range(4))
    mods=tuple(RMSNorm(64).cuda() for _ in xs)
    ns,ls=norms(xs,mods,log_mode=mode)
    loss=sum(torch.nan_to_num(x,neginf=0.).square().mean() for x in (*ns,*ls))
    loss.backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in xs)
    assert all(m.weight.grad is not None and torch.isfinite(m.weight.grad).all() for m in mods)
