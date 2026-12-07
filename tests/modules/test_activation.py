# -*- coding: utf-8 -*-

import pytest
import torch
import torch.nn.functional as F

from fla.modules.activations import logsigmoid, sigmoid, swiglu, swiglu_linear, swish
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('B', 'T', 'D', 'compile'),
    [
        (1, 1, 64, False),
        (2, 500, 128, False),
        (2, 512, 128, True),
        (3, 2048, 1200, True),
    ]
)
def test_sigmoid(B: int, T: int, D: int, compile: bool):
    torch.manual_seed(42)
    x = torch.randn(B, T, D, device=device, requires_grad=True)
    y_ref = torch.sigmoid(x)
    y_tri = sigmoid(x) if not compile else torch.compile(sigmoid)(x)

    g = torch.randn_like(y_ref)
    dx_ref = torch.autograd.grad(y_ref, x, g)[0]
    dx_tri = torch.autograd.grad(y_tri, x, g)[0]

    assert_close('sigmoid fwd', y_ref, y_tri, 1e-3)
    assert_close('sigmoid bwd', dx_ref, dx_tri, 1e-3)


@pytest.mark.parametrize(
    ('B', 'T', 'D', 'temperature', 'compile'),
    [
        (1, 1, 64, 1.0, False),
        (2, 500, 128, 0.5, False),
        (2, 512, 128, 0.5, True),
        (3, 2048, 1200, 2.0, True),
    ]
)
def test_logsigmoid(B: int, T: int, D: int, temperature: float, compile: bool):
    torch.manual_seed(42)
    x = torch.randn(B, T, D, device=device, requires_grad=True)
    y_ref = F.logsigmoid(x) / temperature
    y_tri = logsigmoid(x, temperature) if not compile else torch.compile(logsigmoid)(x, temperature)

    g = torch.randn_like(y_ref)
    dx_ref = torch.autograd.grad(y_ref, x, g)[0]
    dx_tri = torch.autograd.grad(y_tri, x, g)[0]

    assert_close('logsigmoid fwd', y_ref, y_tri, 1e-3)
    assert_close('logsigmoid bwd', dx_ref, dx_tri, 1e-3)


@pytest.mark.parametrize(
    ('B', 'T', 'D', 'compile'),
    [
        (1, 1, 64, True),
        (2, 500, 128, True),
        (2, 512, 128, False),
        (3, 2048, 1200, False),
    ]
)
def test_swish(B: int, T: int, D: int, compile: bool):
    torch.manual_seed(42)
    x = torch.randn(B, T, D, device=device, requires_grad=True)
    y_ref = F.silu(x)
    y_tri = swish(x) if not compile else torch.compile(swish)(x)

    g = torch.randn_like(y_ref)
    dx_ref = torch.autograd.grad(y_ref, x, g)[0]
    dx_tri = torch.autograd.grad(y_tri, x, g)[0]

    assert_close('swish fwd', y_ref, y_tri, 1e-3)
    assert_close('swish bwd', dx_ref, dx_tri, 1e-3)


@pytest.mark.parametrize(
    ('B', 'T', 'D', 'compile'),
    [
        (1, 1, 64, True),
        (2, 500, 128, True),
        (2, 512, 128, False),
        (3, 2048, 1200, False),
    ]
)
def test_swiglu(B: int, T: int, D: int, compile: bool):
    torch.manual_seed(42)
    x = torch.randn(B, T, D, device=device, requires_grad=True)
    y = torch.randn(B, T, D, device=device, requires_grad=True)

    y_ref = F.silu(x) * y
    y_tri = swiglu(x, y) if not compile else torch.compile(swiglu)(x, y)

    g = torch.randn_like(y_ref)
    dx_ref, dy_ref = torch.autograd.grad(y_ref, (x, y), g)
    dx_tri, dy_tri = torch.autograd.grad(y_tri, (x, y), g)

    assert_close('swiglu fwd', y_ref, y_tri, 1e-3)
    assert_close('swiglu dx',  dx_ref, dx_tri, 1e-3)
    assert_close('swiglu dy',  dy_ref, dy_tri, 1e-3)


@pytest.mark.parametrize(
    ('B', 'T', 'D', 'O', 'compile'),
    [
        (2, 512, 128, 256, True),
        (1, 1, 64, 32, False),
        (2, 500, 128, 64, True),
        (3, 2048, 1200, 600, False),
    ]
)
def test_swiglu_linear(B: int, T: int, D: int, O: int, compile: bool):  # noqa: E741
    torch.manual_seed(42)
    x = torch.randn(B, T, D, device=device, requires_grad=True)
    y = torch.randn(B, T, D, device=device, requires_grad=True)
    w = torch.randn(O, D, device=device, requires_grad=True)
    b = torch.randn(O, device=device, requires_grad=True)

    z_ref = F.silu(x) * y
    out_ref = F.linear(z_ref, w, b)
    out_tri = swiglu_linear(x, y, w, b) if not compile else torch.compile(swiglu_linear)(x, y, w, b)

    g = torch.randn_like(out_ref)
    dx_ref, dy_ref, dw_ref, db_ref = torch.autograd.grad(out_ref, (x, y, w, b), g)
    dx_tri, dy_tri, dw_tri, db_tri = torch.autograd.grad(out_tri, (x, y, w, b), g)

    assert_close('swiglu_linear out', out_ref, out_tri, 1e-3)
    assert_close('swiglu_linear dx',  dx_ref,  dx_tri,  1e-3)
    assert_close('swiglu_linear dy',  dy_ref,  dy_tri,  1e-3)
    assert_close('swiglu_linear dw',  dw_ref,  dw_tri,  1e-3)
    assert_close('swiglu_linear db',  db_ref,  db_tri,  1e-3)


from fla.modules import activations

def require_free_gib(size):
    if torch.cuda.mem_get_info()[0] < size * 1024**3:
        pytest.skip(f'requires {size} GiB free GPU memory')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_swiglu_forward_backward_addresses_beyond_signed_int32(monkeypatch):
    require_free_gib(32)
    original_allocate = activations._alloc_output

    def poisoned_output(*args, **kwargs):
        return original_allocate(*args, **kwargs).fill_(float('nan'))

    monkeypatch.setattr(activations, '_alloc_output', poisoned_output)
    x = torch.ones((2**19 + 2, 4096), device='cuda', dtype=torch.bfloat16)
    y = torch.ones_like(x)
    result = activations.swiglu_fwd(x, y)
    sigmoid = torch.sigmoid(torch.ones((), device='cuda', dtype=torch.float32))
    assert bool((result == sigmoid.to(x.dtype)).all())
    del result
    grad = torch.ones_like(x)
    dx, dy = activations.swiglu_fwdbwd(x, y, grad)
    assert bool((dx == (sigmoid * (2 - sigmoid)).to(x.dtype)).all())
    assert bool((dy == sigmoid.to(x.dtype)).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
def test_swiglu_fullgraph_shape_changes(linear, autocast, precision_policy):
    """Trace the autograd function after its Triton autotune cache is populated."""
    # Parameterized cases own separate compiled callables, while preserving
    # the warmed Triton kernels and shape transitions within each case.
    torch.compiler.reset()
    torch.manual_seed(47)
    operation = swiglu_linear if linear else swiglu
    def run(*args):
        return operation(*args)
    compiled = torch.compile(run, fullgraph=True, dynamic=True)
    for batch, length in ((1, 1), (2, 17), (2, 33)):
        x = torch.randn(batch, length, 64, device=device, requires_grad=True)
        y = torch.randn_like(x, requires_grad=True)
        args = (x, y)
        if linear:
            weight = torch.randn(32, 64, device=device, requires_grad=True)
            bias = torch.randn(32, device=device, requires_grad=True)
            args += (weight, bias)
        # Warm the exact same kernels before tracing, as in a mixed eager/
        # compiled model or a suite that has already run another shape.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            operation(*args)
            actual = compiled(*args)
            expected = F.silu(x) * y
            if linear:
                expected = F.linear(expected, weight, bias)
        gradient = torch.randn_like(actual)
        reference_grads = torch.autograd.grad(expected, args, gradient)
        actual_grads = torch.autograd.grad(actual, args, gradient)
        if autocast:
            # AMP may retain a more accurate FP32 parameter-gradient result;
            # judge it against the independent oracle, not BF16 bit patterns.
            oracle_args = tuple(a.detach().double().requires_grad_() for a in args)
            oracle = F.silu(oracle_args[0]) * oracle_args[1]
            if linear:
                oracle = F.linear(oracle, *oracle_args[2:])
            oracle_grads = torch.autograd.grad(oracle, oracle_args, gradient.double())
            precision_policy.assert_close(actual.double(), oracle, baseline=expected.double(), kind="forward")
            for got, ref, low in zip(actual_grads, oracle_grads, reference_grads):
                precision_policy.assert_close(got.double(), ref, baseline=low.double(), kind="backward")
        else:
            assert_close('swiglu fullgraph', expected, actual, 1e-3)
            for ref, got in zip(reference_grads, actual_grads):
                assert_close('swiglu fullgraph grad', ref, got, 1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("temperature", [.3, .5, 1., 2., 3., -2.])
def test_logsigmoid_extremes_and_storage(dtype, temperature, precision_policy):
    values = [-float('inf'), -104., -100., -90., -80., -20., -1., -0.,
              0., 1., 17., 20., 80., 90., 100., 104., float('inf'), float('nan')]
    x = torch.tensor(values, device=device, dtype=dtype, requires_grad=True)
    native = x.detach().clone().requires_grad_()
    oracle = x.detach().double().requires_grad_()
    actual = logsigmoid(x, temperature)
    baseline = F.logsigmoid(native) / temperature
    expected = F.logsigmoid(oracle) / temperature
    incoming = torch.full_like(x, 1.25)
    gradients = [torch.autograd.grad(y, operand, incoming.to(y.dtype))[0]
                 for y, operand in ((actual, x), (baseline, native), (expected, oracle))]
    assert actual.dtype == dtype and gradients[0].dtype == dtype
    for got, base, ref, kind in ((actual, baseline, expected, "forward"),
                                (*gradients, "backward")):
        assert torch.equal(torch.isnan(got), torch.isnan(ref))
        assert torch.equal(torch.isposinf(got), torch.isposinf(ref))
        assert torch.equal(torch.isneginf(got), torch.isneginf(ref))
        finite = torch.isfinite(ref)
        precision_policy.assert_close(got[finite].double(), ref[finite],
                                      baseline=base[finite].double(), kind=kind)
    if dtype == torch.float32:
        positive_tail = (x >= 20) & (x <= 100)
        assert torch.count_nonzero(actual[positive_tail]) == positive_tail.sum()
        assert torch.count_nonzero(gradients[0][positive_tail]) == positive_tail.sum()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mode", ["eager", "compile", "cudagraph", "compile_cudagraph",
                                  "fullgraph_compile", "fullgraph_compile_cudagraph"])
def test_logsigmoid_execution_replay(dtype, mode, precision_policy):
    from tests.ark_execution_modes import TrainingExecution
    x = torch.linspace(-90, 90, 65, device=device, dtype=dtype).reshape(1, 65, 1).requires_grad_()
    run = TrainingExecution(lambda value: (logsigmoid(value, .5),), (x,), (), mode)
    for change in (.125, -.25):
        with torch.no_grad():
            x.add_(change)
        output, gradient = run.run()
        oracle = x.detach().double().requires_grad_()
        expected = F.logsigmoid(oracle) / .5
        expected_gradient, = torch.autograd.grad(expected, oracle, torch.ones_like(expected))
        native = x.detach().clone().requires_grad_()
        baseline = F.logsigmoid(native) / .5
        baseline_gradient, = torch.autograd.grad(baseline, native, torch.ones_like(baseline))
        precision_policy.assert_close(output[0].double(), expected, baseline=baseline.double(), kind="forward")
        precision_policy.assert_close(gradient[0].double(), expected_gradient,
                                      baseline=baseline_gradient.double(), kind="backward")


@pytest.mark.parametrize("shape", [(0, 65), (2, 0), (1, 1), (2, 65)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_logsigmoid_layouts(shape, dtype, precision_policy):
    # A strided last dimension exercises the public input-contiguity adapter.
    torch.manual_seed(83)
    storage = torch.randn((*shape, 2), device=device, dtype=dtype)
    x = storage[..., 0].detach().requires_grad_()
    native = x.detach().clone().requires_grad_()
    oracle = x.detach().double().requires_grad_()
    actual, baseline, expected = logsigmoid(x), F.logsigmoid(native), F.logsigmoid(oracle)
    upstream = torch.randn((*shape, 2), device=device, dtype=dtype)[..., 0]
    gradients = [torch.autograd.grad(y, operand, upstream.to(y.dtype))[0]
                 for y, operand in ((actual, x), (baseline, native), (expected, oracle))]
    assert actual.shape == x.shape and actual.dtype == dtype
    assert gradients[0].shape == x.shape and gradients[0].dtype == dtype
    if x.numel():
        precision_policy.assert_close(actual.double(), expected, baseline=baseline.double(), kind="forward")
        precision_policy.assert_close(gradients[0].double(), gradients[2],
                                      baseline=gradients[1].double(), kind="backward")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_logsigmoid_fullgraph_shape_changes(dtype, precision_policy):
    compiled = torch.compile(logsigmoid, fullgraph=True, dynamic=True)
    torch.manual_seed(84)
    for shape in ((1, 1, 17), (2, 32, 16), (2, 33, 17)):
        x = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
        native = x.detach().clone().requires_grad_()
        oracle = x.detach().double().requires_grad_()
        actual, baseline, expected = compiled(x, .5), F.logsigmoid(native) / .5, F.logsigmoid(oracle) / .5
        gradients = [torch.autograd.grad(y, operand, torch.ones_like(y))[0]
                     for y, operand in ((actual, x), (baseline, native), (expected, oracle))]
        precision_policy.assert_close(actual.double(), expected, baseline=baseline.double(), kind="forward")
        precision_policy.assert_close(gradients[0].double(), gradients[2],
                                      baseline=gradients[1].double(), kind="backward")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_logsigmoid_fullgraph_temperature_changes(dtype, precision_policy):
    # This case owns its compiled callable; earlier dtype/shape cases must not
    # consume its Dynamo cache limit before temperature guards are exercised.
    torch.compiler.reset()
    compiled = torch.compile(logsigmoid, fullgraph=True)
    torch.manual_seed(86)
    x = torch.randn((2, 65), device=device, dtype=dtype, requires_grad=True)
    for temperature in (.5, 3., .3, -2., .5):
        native = x.detach().clone().requires_grad_()
        oracle = x.detach().double().requires_grad_()
        actual = compiled(x, temperature)
        baseline = F.logsigmoid(native) / temperature
        expected = F.logsigmoid(oracle) / temperature
        gradients = [torch.autograd.grad(y, operand, torch.ones_like(y))[0]
                     for y, operand in ((actual, x), (baseline, native), (expected, oracle))]
        precision_policy.assert_close(actual.double(), expected, baseline=baseline.double(), kind="forward")
        precision_policy.assert_close(gradients[0].double(), gradients[2],
                                      baseline=gradients[1].double(), kind="backward")


@pytest.mark.parametrize("size", [262143, 262144, 262145, 1048575, 1048576, 1048577])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_logsigmoid_launch_boundaries(size, dtype, precision_policy):
    torch.manual_seed(84)
    x = torch.randn((1, size), device=device, dtype=dtype, requires_grad=True)
    with torch.no_grad():
        x[0, -7:] = x.new_tensor([-90., -20., -0.10367178171873093, 0., 0.279296875, 20., 90.])
    native = x.detach().clone().requires_grad_()
    oracle = x.detach().double().requires_grad_()
    actual = logsigmoid(x, .5)
    baseline = F.logsigmoid(native) / .5
    expected = F.logsigmoid(oracle) / .5
    incoming = torch.randn_like(x)
    gradients = [torch.autograd.grad(y, operand, incoming.to(y.dtype))[0]
                 for y, operand in ((actual, x), (baseline, native), (expected, oracle))]
    precision_policy.assert_close(actual.double(), expected, baseline=baseline.double(), kind="forward")
    precision_policy.assert_close(gradients[0].double(), gradients[2],
                                  baseline=gradients[1].double(), kind="backward")


@pytest.mark.parametrize("value", [-0.10367178171873093, 0.0034332275390625, 0.1875, 0.279296875])
def test_logsigmoid_rounding_singletons(value, precision_policy):
    x = torch.tensor([[value]], device=device, dtype=torch.float32)
    precision_policy.assert_close(logsigmoid(x).double(), F.logsigmoid(x.double()),
                                  baseline=F.logsigmoid(x).double(), kind="forward")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_logsigmoid_unaligned_storage_offset(dtype, precision_policy):
    torch.manual_seed(85)
    x = torch.randn(1025, device=device, dtype=dtype)[1:].requires_grad_()
    incoming = torch.randn(1025, device=device, dtype=dtype)[1:]
    assert x.is_contiguous() and x.storage_offset() == 1
    native = x.detach().clone().requires_grad_()
    oracle = x.detach().double().requires_grad_()
    actual, baseline, expected = logsigmoid(x), F.logsigmoid(native), F.logsigmoid(oracle)
    gradients = [torch.autograd.grad(y, operand, incoming.to(y.dtype))[0]
                 for y, operand in ((actual, x), (baseline, native), (expected, oracle))]
    precision_policy.assert_close(actual.double(), expected, baseline=baseline.double(), kind="forward")
    precision_policy.assert_close(gradients[0].double(), gradients[2],
                                  baseline=gradients[1].double(), kind="backward")
