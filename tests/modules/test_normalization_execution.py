"""Normalization execution coverage."""

from pathlib import Path
import os
import subprocess
import sys

import pytest
import torch

from fla.modules import RMSNorm, FusedRMSNormGated
from fla.modules.layernorm import NormalizationWorkspace, group_norm, layer_norm, rms_norm


@pytest.mark.parametrize("width", [1, 64, 513, 2048])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rms", [False, True])
@pytest.mark.parametrize("groups", [1, 2])
def test_workspace_reuse_is_bitwise_and_does_not_alias_output(
    width, dtype, rms, groups
):
    torch.manual_seed(41)
    x = torch.randn(2, 17, width * groups * 2, device="cuda", dtype=dtype)[..., ::2]
    weight = torch.randn(width * groups, device="cuda", dtype=dtype)
    bias = torch.randn_like(weight)
    residual = torch.randn_like(x, dtype=torch.float32)
    args = dict(residual=residual, prenorm=True, is_rms_norm=rms, num_groups=groups)
    expected = group_norm(x, weight, bias, **args)
    with torch.inference_mode():
        workspace = NormalizationWorkspace(x.numel() // width, x.device)
        workspace.buffer.fill_(float("nan"))
        actual = group_norm(x, weight, bias, workspace=workspace, **args)
        before = tuple(t.clone() for t in actual)
        group_norm(x + 1, weight, bias, workspace=workspace, **args)
        for a, b, old in zip(actual, expected, before):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            torch.testing.assert_close(a, old, atol=0, rtol=0)
        mean, rstd = workspace.statistics(x.numel() // width, rms, x.device)
        assert bool(torch.isfinite(rstd).all())
        if mean is not None:
            assert bool(torch.isfinite(mean).all())


def test_workspace_stream_isolation_and_replay():
    x = torch.randn(17, 64, device="cuda")
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    graphs = []
    outputs = []
    with torch.inference_mode():
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                workspace = NormalizationWorkspace(17, x.device)
                for _ in range(3):
                    group_norm(x, None, None, workspace=workspace)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    y = group_norm(x, None, None, workspace=workspace)
                graphs.append((graph, workspace))
                outputs.append(y)
        for stream in streams:
            stream.synchronize()
        expected = group_norm(x, None, None)
        for (graph, _), stream in zip(graphs, streams):
            with torch.cuda.stream(stream):
                graph.replay()
        for stream in streams:
            stream.synchronize()
        for y in outputs:
            torch.testing.assert_close(y, expected, atol=0, rtol=0)


def test_workspace_cannot_replace_saved_backward_statistics():
    with torch.inference_mode():
        workspace = NormalizationWorkspace(4, torch.device("cuda"))
    x = torch.randn(4, 64, device="cuda", requires_grad=True)
    with pytest.raises(RuntimeError, match="inference"):
        group_norm(x, None, None, workspace=workspace)
    with torch.inference_mode(), pytest.raises(ValueError, match="capacity"):
        group_norm(torch.randn(65, 64, device="cuda"), None, None, workspace=workspace)


@pytest.mark.parametrize('width', [1, 64, 513, 2048])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('kind', ['layer', 'rms', 'group'])
@pytest.mark.parametrize('residual', [False, True])
def test_inference_matches_training_forward(width, dtype, kind, residual):
    torch.manual_seed(42)
    groups = 2 if kind == 'group' else 1
    x = torch.randn(2, 17, width * groups * 2, device='cuda', dtype=dtype)[..., ::2]
    weight = torch.randn(width * groups, device='cuda', dtype=dtype)
    bias = torch.randn_like(weight) if kind != 'rms' else None
    res = torch.randn_like(x, dtype=torch.float32) if residual else None
    fn = {'layer': layer_norm, 'rms': rms_norm, 'group': group_norm}[kind]
    options = dict(prenorm=True, residual_in_fp32=True)
    if kind == 'group':
        options['num_groups'] = groups
    expected = fn(x, weight, bias, res, **options)
    with torch.inference_mode():
        actual = fn(x, weight, bias, res, **options)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize('rms', [False, True])
def test_inference_graph_replay_and_no_affine(rms):
    x = torch.randn(67, 128, device='cuda', dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        for _ in range(3):
            layer_norm(x, None, None, is_rms_norm=rms)
    stream.synchronize()
    with torch.inference_mode():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = layer_norm(x, None, None, is_rms_norm=rms)
        for value in [0., 1., -3.]:
            x.fill_(value)
            graph.replay()
            expected = layer_norm(x, None, None, is_rms_norm=rms)
            torch.testing.assert_close(output, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("width", [2559, 2560, 2561, 3072, 3584, 4096])
@pytest.mark.parametrize("residual", [False, True])
def test_norm_forward_backward(width, dtype, residual, precision_policy):
    torch.manual_seed(921)
    x = torch.randn(3, width * 2, device="cuda", dtype=dtype)[:, ::2].requires_grad_()
    w = torch.randn(width, device="cuda", dtype=dtype, requires_grad=True)
    r = torch.randn_like(x).requires_grad_() if residual else None
    dy = torch.randn_like(x)
    actual = layer_norm(x, w, None, r, eps=1e-6, is_rms_norm=True)
    inputs = (x, w, r) if residual else (x, w)
    grads = torch.autograd.grad(actual, inputs, dy)

    def ref(dt):
        xx = x.detach().to(dt).requires_grad_()
        ww = w.detach().to(dt).requires_grad_()
        rr = r.detach().to(dt).requires_grad_() if residual else None
        val = xx + rr if residual else xx
        yy = val * torch.rsqrt(val.square().mean(-1, keepdim=True) + 1e-6) * ww
        gg = torch.autograd.grad(yy, (xx, ww, rr) if residual else (xx, ww), dy.to(dt))
        return yy, gg

    exact, eg = ref(torch.float64)
    base, bg = ref(torch.float32)
    precision_policy.assert_close(
        actual.double(), exact, kind="forward", baseline=base.to(dtype).double()
    )
    for a, e, b in zip(grads, eg, bg):
        precision_policy.assert_close(
            a.double(), e, kind="backward", baseline=b.to(dtype).double()
        )


@pytest.mark.parametrize("delta", [-1, 0, 1])
@torch.inference_mode()
def test_row_boundary_graph(delta, precision_policy):
    rows = 4 * torch.cuda.get_device_properties(0).multi_processor_count + delta
    x = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(2560, device="cuda", dtype=x.dtype)
    for _ in range(3):
        layer_norm(x, w, None, is_rms_norm=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = layer_norm(x, w, None, is_rms_norm=True)
    for fill in (0.0, 1.0, -8192.0):
        x.fill_(fill)
        graph.replay()
        value = x.double()
        ref = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        value = x.float()
        base = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        precision_policy.assert_close(
            y.double(), ref, kind="forward", baseline=base.to(x.dtype).double()
        )


def test_unselected_width_unchanged(monkeypatch):
    import importlib

    module = importlib.import_module("fla.modules.layernorm")
    kernel = module.layer_norm_fwd_kernel1
    torch.manual_seed(921)
    x = torch.randn(3, 8194, device="cuda", dtype=torch.bfloat16)[
        :, ::2
    ].requires_grad_()
    weight = torch.randn(4097, device="cuda", dtype=x.dtype, requires_grad=True)
    residual = torch.randn_like(x).requires_grad_()
    dy = torch.randn_like(x)

    def run():
        y = layer_norm(x, weight, None, residual, eps=1e-6, is_rms_norm=True)
        return (y, *torch.autograd.grad(y, (x, weight, residual), dy))

    actual = run()

    class OriginalSchedule:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                kwargs["num_warps"] = min(16, max(4, kwargs["BD"] // 2048))
                return kernel[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(module, "layer_norm_fwd_kernel1", OriginalSchedule())
    for value, reference in zip(actual, run()):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


@pytest.mark.parametrize('width', [513, 2560, 8192, 16384, 32768])
@pytest.mark.parametrize('rms', [False, True])
def test_fixed_norm_schedule_reference(width, rms, precision_policy):
    from fla.modules.layernorm import layer_norm
    torch.manual_seed(91)
    x = torch.randn(3, width, device='cuda', dtype=torch.bfloat16)
    weight = torch.randn(width, device='cuda', dtype=torch.bfloat16)
    actual = layer_norm(x, weight, None, eps=1e-6, is_rms_norm=rms)
    def reference(dtype):
        value = x.to(dtype)
        if not rms:
            value = value - value.mean(-1, keepdim=True)
        return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6) * weight.to(dtype)
    precision_policy.assert_close(actual.double(), reference(torch.float64), kind='forward',
                                  baseline=reference(torch.float32).to(x.dtype).double())


def test_normalization_backward_fresh_process_reproducibility(tmp_path):
    root = Path(__file__).resolve().parents[2]
    worker = root / "tests" / "ops" / "reproducible_reductions_worker.py"
    for attempt in range(3):
        env = dict(os.environ, DEBUG_MODE="0", TRITON_CACHE_DIR=str(tmp_path / f"norm-cache-{attempt}"))
        subprocess.run(
            [sys.executable, str(worker), str(tmp_path / f"norm-{attempt}.pt"),
             "--normalization-backward-only"],
            env=env, cwd=root, check=True, timeout=300,
        )
    reference = torch.load(tmp_path / "norm-0.pt", weights_only=True)
    for attempt in (1, 2):
        actual = torch.load(tmp_path / f"norm-{attempt}.pt", weights_only=True)
        assert actual.keys() == reference.keys()
        for name in reference:
            torch.testing.assert_close(actual[name], reference[name], rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("width", [4096, 4097, 8192, 16384, 32768])
@pytest.mark.parametrize("rms", [False, True])
def test_fixed_norm_backward_wide_reference(width, rms, precision_policy):
    from fla.modules.layernorm import layer_norm
    torch.manual_seed(94)
    source_x = torch.randn(3, width, device="cuda", dtype=torch.bfloat16)
    source_w = torch.randn(width, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(source_x)
    x, weight = source_x.clone().requires_grad_(), source_w.clone().requires_grad_()
    output = layer_norm(x, weight, None, eps=1e-6, is_rms_norm=rms)
    actual = torch.autograd.grad(output, (x, weight), dy)

    def reference(dtype):
        rx, rw = source_x.to(dtype).requires_grad_(), source_w.to(dtype).requires_grad_()
        centered = rx if rms else rx - rx.mean(-1, keepdim=True)
        result = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + 1e-6) * rw
        return torch.autograd.grad(result, (rx, rw), dy.to(dtype))

    expected, baseline = reference(torch.float64), reference(torch.float32)
    for got, want, low in zip(actual, expected, baseline):
        precision_policy.assert_close(got.double(), want, kind="backward", baseline=low.to(got.dtype).double())


@pytest.mark.parametrize('width',[17,64,128,513,1024])
@pytest.mark.parametrize('gated',[False,True])
def test_normalization_gradients(width,gated,precision_policy):
 torch.manual_seed(17)
 module=(FusedRMSNormGated(width,activation='silu') if gated else RMSNorm(width)).cuda().bfloat16()
 x=torch.randn(2,1,3,width,device='cuda',dtype=torch.bfloat16,requires_grad=True)
 g=torch.randn_like(x,requires_grad=True)
 dy=torch.randn_like(x)
 y=module(x,g) if gated else module(x)
 inputs=(x,g,module.weight) if gated else (x,module.weight)
 actual=torch.autograd.grad(y,inputs,dy)
 def reference(dtype):
  a=x.detach().to(dtype).requires_grad_();w=module.weight.detach().to(dtype).requires_grad_();v=g.detach().to(dtype).requires_grad_()
  out=a*torch.rsqrt(a.square().mean(-1,keepdim=True)+module.eps)*w
  if gated:out=out*v*torch.sigmoid(v)
  args=(a,v,w) if gated else (a,w)
  return out,torch.autograd.grad(out,args,dy.to(dtype))
 ref,grads=reference(torch.float64);base,bgrads=reference(torch.float32)
 precision_policy.assert_close(y.double(),ref,kind='forward',baseline=base.to(y.dtype).double())
 for a,r,b in zip(actual,grads,bgrads):precision_policy.assert_close(a.double(),r,kind='backward',baseline=b.to(a.dtype).double())


@pytest.mark.parametrize('width', [64, 1024])
@pytest.mark.parametrize('gated', [False, True])
def test_compiled_normalization_preserves_readonly_parameters(width, gated, ark_execution):
    """Shape scalars must not make mutation analysis mark affine weights writable."""
    from fla.modules.fused_norm_gate import rms_norm_gated

    torch.manual_seed(235)
    inputs = [
        torch.randn(256, width, device='cuda', dtype=torch.bfloat16),
        torch.randn(width, device='cuda', dtype=torch.float32),
    ]
    if gated:
        inputs.append(torch.randn_like(inputs[0]))

    def operation(x, weight, *gate):
        return rms_norm_gated(x, gate[0], weight, None) if gated else rms_norm(x, weight, None)

    eager_inputs = [x.detach().clone().requires_grad_() for x in inputs]
    compiled_inputs = [x.detach().clone().requires_grad_() for x in inputs]
    expected = operation(*eager_inputs)
    actual = ark_execution.operator(operation, tuple(compiled_inputs))(*compiled_inputs)
    cotangent = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, eager_inputs, cotangent)
    actual_grads = torch.autograd.grad(actual, compiled_inputs, cotangent)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)
    for actual_input, original in zip(compiled_inputs, inputs):
        torch.testing.assert_close(actual_input, original, rtol=0, atol=0)
