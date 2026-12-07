"""Gated normalization coverage."""

import json
import os
import subprocess
import sys
from pathlib import Path
import hashlib

import pytest
import torch

from fla.modules import FusedRMSNormGated
from fla.modules.fused_norm_gate import rms_norm_with_projected_gate
from fla.modules.fused_norm_gate import layer_norm_gated, rms_norm_gated



def reference(m,x,g):
    return rms_norm_gated(x,g,m.weight,m.bias,m.activation,eps=m.eps)


def check_precision(actual,m,x,g,precision_policy):
    # The restored tiled path and packed row-wise path may round differently.
    # Both are checked against the independent FP64 normalization/gate result.
    q=x.double();z=g.double()
    target=q*torch.rsqrt(q.square().mean(-1,keepdim=True)+m.eps)*m.weight.double()
    target=target*torch.sigmoid(z)*(z if m.activation in ('silu','swish') else 1)
    precision_policy.assert_close(actual.double(),target,kind='forward',
                                  baseline=reference(m,x,g).double())


@pytest.mark.parametrize('shape',[(2,1,64),(2,3,64),(8,16,64),(16,16,64),(64,16,64),(8,20,128),(2,3,65),(3,5,511),(2,2,512)])
@pytest.mark.parametrize('activation',['silu','sigmoid'])
@pytest.mark.parametrize('scale',[1.,1e-6,100.])
@torch.inference_mode()
def test_strided_gate_reference(shape,activation,scale,precision_policy):
    b,h,d=shape
    torch.manual_seed(432)
    m=FusedRMSNormGated(d,activation=activation,eps=1e-5).cuda().bfloat16().eval()
    m.weight.normal_()
    x=(torch.randn(b,1,h,d,device='cuda')*scale).bfloat16()
    backing=torch.randn(b,1,(h+3)*d,device='cuda',dtype=torch.bfloat16)
    g=backing[...,d:(h+1)*d].view(b,1,h,d)
    expected=reference(m,x,g)
    actual=rms_norm_with_projected_gate(m,x,g)
    assert actual is not None
    check_precision(actual,m,x,g,precision_policy)
    q=x.double();z=g.double()
    ref=q*torch.rsqrt(q.square().mean(-1,keepdim=True)+m.eps)*m.weight.double()
    ref=ref*torch.sigmoid(z)*(z if activation=='silu' else 1)
    torch.testing.assert_close(actual.double(),ref,rtol=.006,atol=1e-5)
    for _ in range(2):
        backing.normal_();x.normal_()
        check_precision(rms_norm_with_projected_gate(m,x,g),m,x,g,precision_policy)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=rms_norm_with_projected_gate(m,x,g)
    x.normal_();backing.normal_();graph.replay();torch.cuda.synchronize()
    check_precision(out,m,x,g,precision_policy)


@pytest.mark.parametrize('bad',['training','grad','residual','prenorm','time','dtype','columns','contiguous','empty','hook','prehook','forward_override'])
def test_projected_gate_module_contract(bad):
    m=FusedRMSNormGated(64).cuda().bfloat16().eval()
    x=torch.randn(2,1,4,64,device='cuda',dtype=torch.bfloat16)
    g=torch.randn(2,1,8,64,device='cuda',dtype=torch.bfloat16)[:,:,:4]
    kw={}
    if bad=='hook':m.register_forward_hook(lambda *_: None)
    elif bad=='prehook':m.register_forward_pre_hook(lambda *_: None)
    elif bad=='forward_override':m.forward=lambda x,g: x
    elif bad=='training':m.train()
    elif bad=='residual':kw['residual']=x
    elif bad=='prenorm':kw['prenorm']=True
    elif bad=='time':x=x.expand(2,2,4,64);g=g.expand_as(x)
    elif bad=='dtype':x=x.float();g=g.float()
    elif bad=='columns':x=x[...,::2];g=g[...,::2]
    elif bad=='contiguous':g=g.contiguous()
    elif bad=='empty':x=x[:0];g=g[:0]
    if bad == 'grad':
        m.float()
    with torch.set_grad_enabled(bad=='grad'), torch.autocast('cuda', dtype=torch.bfloat16, enabled=bad=='grad', cache_enabled=False):
        if bad == 'columns':
            with pytest.raises(AssertionError):
                rms_norm_with_projected_gate(m,x,g)
        elif kw:
            actual = m(x,g,**kw)
            expected = rms_norm_gated(x,g,m.weight,m.bias,m.activation,eps=m.eps,**kw)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        else:
            actual = rms_norm_with_projected_gate(m,x,g)
            if bad == 'forward_override':
                torch.testing.assert_close(actual,x,rtol=0,atol=0)
            else:
                torch.testing.assert_close(actual,reference(m,x,g),rtol=.006,atol=1e-5)


@torch.inference_mode()
def test_shape_weight_changes_and_stream_reuse(precision_policy):
    m=FusedRMSNormGated(64).cuda().bfloat16().eval()
    for b,h in [(2,3),(8,16),(2,3)]:
        m.weight.normal_()
        x=torch.randn(b,1,h,64,device='cuda',dtype=torch.bfloat16)
        g=torch.randn(b,1,h+2,64,device='cuda',dtype=torch.bfloat16)[:,:,:h]
        rms_norm_with_projected_gate(m,x,g)
        expected=reference(m,x,g)
        streams=[torch.cuda.Stream(),torch.cuda.Stream()]
        outputs=[]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):outputs.append(rms_norm_with_projected_gate(m,x,g))
        for stream in streams:stream.synchronize()
        for out in outputs:check_precision(out,m,x,g,precision_policy)
    m.float()
    torch.testing.assert_close(m(x,g),reference(m,x,g),rtol=0,atol=0)
    torch.testing.assert_close(m(x,g),reference(m,x,g),rtol=0,atol=0)


@pytest.mark.parametrize('width', [50, 64, 128, 512, 513, 1024, 2560])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('rms', [False, True])
def test_forward_reference(width, dtype, rms, precision_policy, ark_execution):
    torch.manual_seed(504)
    x = torch.randn(17, width * 2, device='cuda', dtype=dtype)[:, ::2]
    gate = torch.randn_like(x)
    weight = torch.randn(width, device='cuda', dtype=dtype)
    bias = torch.randn_like(weight)
    operation = ark_execution.operator(
        lambda a, g, w, b: (rms_norm_gated if rms else layer_norm_gated)(a, g, w, b, eps=1e-5),
        (x, gate, weight, bias),
    )
    actual = operation(x, gate, weight, bias)
    def ref(dt):
        value = x.to(dt)
        if not rms:
            value = value - value.mean(-1, keepdim=True)
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-5)
        return (value * weight.to(dt) + bias.to(dt)) * torch.nn.functional.silu(gate.to(dt))
    # Use the native PyTorch module baseline, as in test_layernorm_gated.py.
    # A hand-written sequence of FP32 operations has a different rounding path.
    if rms:
        baseline = torch.nn.functional.rms_norm(x.float(), (width,), weight.float(), 1e-5) + bias.float()
    else:
        baseline = torch.nn.functional.layer_norm(x.float(), (width,), weight.float(), bias.float(), 1e-5)
    baseline = baseline * torch.nn.functional.silu(gate.float())
    precision_policy.assert_close(actual.double(), ref(torch.float64), kind='forward',
                                 baseline=baseline.to(dtype).double())


@pytest.mark.parametrize('rows', [4095, 4096, 4097])
@pytest.mark.parametrize('width', [64, 128])
def test_tile_boundary(rows, width, precision_policy):
    torch.manual_seed(508)
    x = torch.randn(rows, width, device='cuda', dtype=torch.bfloat16)
    gate = torch.randn_like(x)
    weight = torch.ones(width, device='cuda', dtype=x.dtype)
    actual = rms_norm_gated(x, gate, weight, None, eps=1e-5)
    value = x.double()
    reference = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-5)
    reference = reference * torch.nn.functional.silu(gate.double())
    baseline = torch.nn.functional.rms_norm(x.float(), (width,), weight.float(), 1e-5)
    baseline = baseline * torch.nn.functional.silu(gate.float())
    precision_policy.assert_close(actual.double(), reference, kind='forward',
                                 baseline=baseline.to(x.dtype).double())


def test_forward_kernels_do_not_autotune():
    from fla.modules.fused_norm_gate import layer_norm_gated_fwd_kernel, layer_norm_gated_fwd_kernel1
    from triton.runtime.autotuner import Autotuner
    for kernel in (layer_norm_gated_fwd_kernel, layer_norm_gated_fwd_kernel1):
        while hasattr(kernel, 'fn'):
            assert not isinstance(kernel, Autotuner)
            kernel = kernel.fn


@pytest.mark.parametrize('debug', ['0', '1'])
def test_fresh_process(tmp_path, debug):
    for attempt in range(3):
        env = dict(os.environ, DEBUG_MODE=debug, TRITON_CACHE_DIR=str(tmp_path / f'cache-{attempt}'))
        subprocess.run([sys.executable, __file__, str(tmp_path / f'{attempt}.json')],
                       check=True, env=env, timeout=600)
    assert (tmp_path / '0.json').read_bytes() == (tmp_path / '1.json').read_bytes()
    assert (tmp_path / '0.json').read_bytes() == (tmp_path / '2.json').read_bytes()


@torch.inference_mode()
def worker(destination):
    torch.manual_seed(507)
    result = {}
    for width in (64, 128, 513, 1024):
        x = torch.randn(35, width, device='cuda', dtype=torch.bfloat16)
        gate = torch.randn_like(x)
        weight = torch.randn(width, device='cuda', dtype=x.dtype)
        for _ in range(3):
            y = rms_norm_gated(x, gate, weight, None, eps=1e-5)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = rms_norm_gated(x, gate, weight, None, eps=1e-5)
        for step in range(3):
            x.add_(.125)
            graph.replay()
            result[f'{width}-{step}'] = hashlib.sha256(y.cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
    Path(destination).write_text(json.dumps(result, sort_keys=True))


@pytest.mark.parametrize('width', [33, 1024])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('path', ['prefill', 'fallback'])
@pytest.mark.parametrize('needed', [0, 1, 2, 3])
def test_prefill_gate_partial_gradients(width, dtype, needed, monkeypatch, path):
    from fla.modules.fused_norm_gate import FusedRMSNormGated, rms_norm_with_projected_gate
    import triton
    import fla.modules.fused_norm_gate as impl
    # Compare identical reduction schedules: independent autotuning of the
    # partial/full variants can choose different warp counts and rounding.
    kernel = impl.layer_norm_gated_bwd_kernel if width <= 512 else impl.layer_norm_gated_bwd_kernel1
    tuner = kernel.fn
    monkeypatch.setattr(tuner, 'configs', [triton.Config({'BT': 16} if width <= 512 else {}, num_warps=4)])
    monkeypatch.setattr(tuner, 'cache', {})
    torch.manual_seed(119)
    module = FusedRMSNormGated(width).cuda().to(dtype)
    module.bias = torch.nn.Parameter(torch.randn(width, device="cuda", dtype=dtype))
    x = torch.randn(1,17,2,width,device='cuda',dtype=dtype,requires_grad=True)
    g = torch.randn_like(x,requires_grad=True)
    leaves = (x,g,module.weight,module.bias)
    normalize = rms_norm_with_projected_gate if path == "prefill" else lambda m,x,g: m(x,g)
    out = normalize(module,x,g)
    upstream = torch.randn_like(out)
    expected = torch.autograd.grad(out,leaves,upstream)
    for i, leaf in enumerate(leaves):
        leaf.requires_grad_(i == needed)
    actual = torch.autograd.grad(normalize(module,x,g),leaves[needed],upstream)[0]
    torch.testing.assert_close(actual,expected[needed],rtol=0,atol=0)


@pytest.mark.parametrize('needed', [0, 1, 2])
@pytest.mark.parametrize('prenorm', [False, True])
def test_fallback_partial_residual(needed, prenorm):
    from fla.modules.fused_norm_gate import rms_norm_gated
    x = torch.randn(2,17,33,device='cuda',requires_grad=True)
    gate = torch.randn_like(x,requires_grad=True)
    residual = torch.randn_like(x,requires_grad=True)
    leaves = (x, gate, residual)
    def run():
        out = rms_norm_gated(x,gate,None,None,residual=residual,prenorm=prenorm)
        return out if prenorm else (out,)
    expected_out = run()
    upstream = tuple(torch.randn_like(z) for z in expected_out)
    expected = torch.autograd.grad(expected_out,leaves,upstream)
    for i,x_ in enumerate(leaves):
        x_.requires_grad_(i == needed)
    actual = torch.autograd.grad(run(), leaves[needed],upstream)[0]
    torch.testing.assert_close(actual, expected[needed],atol=0,rtol=0)


@pytest.mark.parametrize('input_grad', [False, True])
def test_compiled_fallback_partial_gradients(input_grad):
    from fla.modules.fused_norm_gate import FusedRMSNormGated
    # Reproduce the epsilon-precision mismatch independently of test order.
    torch.manual_seed(3 if input_grad else 11)
    module = FusedRMSNormGated(64).cuda().bfloat16()
    module.weight.requires_grad_(not input_grad)
    x = torch.randn(1,17,2,64,device='cuda',dtype=torch.bfloat16,requires_grad=input_grad)
    gate = torch.randn_like(x)
    leaf = x if input_grad else module.weight
    expected = module(x,gate)
    actual = torch.compile(module, fullgraph=True)(x,gate)
    upstream = torch.randn_like(actual)
    eg = torch.autograd.grad(expected,leaf,upstream)[0]
    ag = torch.autograd.grad(actual,leaf,upstream)[0]
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    torch.testing.assert_close(ag,eg,atol=0,rtol=0)


@pytest.mark.parametrize('width',[17,64,128,513,1024,2560])
@torch.inference_mode()
def test_cold_packed_gate(width,precision_policy):
 torch.manual_seed(42);m=FusedRMSNormGated(width,activation='silu').cuda().bfloat16().eval()
 x=torch.randn(2,1,3,width,device='cuda',dtype=torch.bfloat16)
 storage=torch.randn(2,1,5*width,device='cuda',dtype=torch.bfloat16);g=storage[...,width:4*width].view_as(x)
 y=m(x,g)
 def ref(dtype):
  a=x.to(dtype);v=g.to(dtype)
  return a*torch.rsqrt(a.square().mean(-1,keepdim=True)+m.eps)*m.weight.to(dtype)*v*torch.sigmoid(v)
 precision_policy.assert_close(y.double(),ref(torch.float64),kind='forward',baseline=ref(torch.float32).to(x.dtype).double())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('width', [8, 64, 128, 1024])
@pytest.mark.parametrize('scale', [0.0001, 1.0, 16.0])
def test_prefill_gate_packed_layout(width, scale):
    """A layout-only change must preserve outputs and VJPs bitwise."""
    from fla.modules.fused_norm_gate import FusedRMSNormGated, rms_norm_with_projected_gate
    torch.manual_seed(76)
    x = torch.randn(2, 17, 4, width, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    packed = (torch.randn(2, 17, 8 * width + 11, device='cuda', dtype=x.dtype) * scale).requires_grad_()
    gate = packed[..., 7:7 + 4 * width].unflatten(-1, (4, width))
    reference_gate = gate.detach().contiguous().requires_grad_()
    norm = FusedRMSNormGated(width).cuda().to(x.dtype)
    actual = rms_norm_with_projected_gate(norm, x, gate)
    expected = norm(x, reference_gate)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    grad = torch.randn_like(actual)
    a = torch.autograd.grad(actual, (x, gate, *norm.parameters()), grad)
    b = torch.autograd.grad(expected, (x, reference_gate, *norm.parameters()), grad)
    for av, bv in zip(a, b):
        torch.testing.assert_close(av, bv, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("width", [8, 64, 128, 1024])
@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_prefill_gate_without_statistics(width, context, dtype):
    from fla.modules.fused_norm_gate import FusedRMSNormGated, rms_norm_with_projected_gate
    torch.manual_seed(731)
    norm = FusedRMSNormGated(width).cuda().to(dtype)
    x = torch.randn(2, 17, 4, width, device="cuda", dtype=dtype)
    packed = torch.randn(2, 17, 4 * width + 13, device="cuda", dtype=dtype)
    gate = packed[..., 7:7 + 4 * width].unflatten(-1, (4, width))
    # Enabled autograd retains statistics for the trainable normalization weight.
    expected = rms_norm_with_projected_gate(norm, x, gate).detach()
    with context():
        actual = rms_norm_with_projected_gate(norm, x, gate)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = rms_norm_with_projected_gate(norm, x, gate)
        for _ in range(2):
            graph.replay()
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)


if __name__ == '__main__':
    worker(sys.argv[1])


@pytest.mark.parametrize('length', [1, 17])
@pytest.mark.parametrize('width', [64, 513])
@pytest.mark.parametrize('training', [False, True])
def test_projected_gate_execution_modes(length, width, training, ark_execution, precision_policy):
    torch.manual_seed(927)
    module = FusedRMSNormGated(width).cuda().to(
        torch.float32 if training else torch.bfloat16
    ).train(training)
    x = torch.randn(2, length, 3, width, device='cuda', dtype=torch.bfloat16,
                    requires_grad=training)
    packed = torch.randn(2, length, 3 * width + 13, device='cuda', dtype=torch.bfloat16)
    gate = packed[..., 7:7 + 3 * width].unflatten(-1, (3, width)).detach().requires_grad_(training)
    call = lambda a, g: rms_norm_with_projected_gate(module, a, g)
    upstream = torch.randn_like(x)
    with torch.set_grad_enabled(training), torch.autocast('cuda', dtype=torch.bfloat16, enabled=training, cache_enabled=False):
        run = ark_execution.operator(call, (x, gate), modules=(module,))
        for _ in range(2):
            with torch.no_grad():
                x.normal_()
                gate.normal_()
            actual = run(x, gate)
            baseline_leaves = tuple(t.detach().float().requires_grad_(training) for t in (x, gate, module.weight))
            bx, bg, bw = baseline_leaves
            baseline = torch.nn.functional.rms_norm(bx, (width,), bw, module.eps) * torch.nn.functional.silu(bg)
            leaves = tuple(t.detach().double().requires_grad_(training) for t in (x, gate, module.weight))
            a, g, w = leaves
            reference_output = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + module.eps)
            reference_output = reference_output * w * torch.nn.functional.silu(g)
            precision_policy.assert_close(actual.double(), reference_output, baseline=baseline.to(actual.dtype).double(), kind='forward')
            if training:
                inputs = (x, gate, module.weight)
                actual_grads = torch.autograd.grad(actual, inputs, upstream)
                baseline_grads = torch.autograd.grad(baseline, baseline_leaves, upstream.float())
                reference_grads = torch.autograd.grad(reference_output, leaves, upstream.double())
                for result, expected, base in zip(actual_grads, reference_grads, baseline_grads):
                    precision_policy.assert_close(result.double(), expected, baseline=base.to(result.dtype).double(), kind='backward')


@torch.inference_mode()
def test_projected_decode_preserves_independent_batch_stride(monkeypatch, precision_policy):
    import fla.modules.fused_norm_gate as impl
    torch.manual_seed(941)
    module = FusedRMSNormGated(64).cuda().bfloat16().eval()
    x = torch.randn(2, 1, 3, 64, device='cuda', dtype=torch.bfloat16)
    backing = torch.randn(2, 1, 205, device='cuda', dtype=torch.bfloat16)
    gate = backing[..., 7:199].unflatten(-1, (3, 64))
    assert gate.stride(0) != gate.shape[1] * gate.stride(1)
    launches = []
    original = impl._projected_gate_forward

    def record(*args, **kwargs):
        launches.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(impl, '_projected_gate_forward', record)
    actual = impl.rms_norm_with_projected_gate(module, x, gate)
    assert len(launches) == 1 and launches[0] is gate
    check_precision(actual, module, x, gate, precision_policy)
