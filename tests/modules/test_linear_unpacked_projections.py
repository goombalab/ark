"""Independent native narrow projections: numerical and execution contracts."""
import pytest
import torch
from fla.modules import linear

def owner(width, nf=4, nr=4, dtype=torch.bfloat16, bias=True):
    mod = linear.Linear({
        "first": linear.Projection(width, nf, bias=True),
        "second": linear.Projection(width, nr, bias=bias),
    }, pack=False, device="cuda", dtype=dtype).eval()
    return mod


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('dtype', [torch.bfloat16])
@pytest.mark.parametrize('rows,width,nf,nr', [
    (1, 17, 3, 2), (63, 127, 5, 3), (256, 1024, 4, 4),
    (1024, 1024, 4, 4), (1025, 1024, 4, 4), (8192, 1024, 4, 4),
    (256, 2560, 4, 4), (1025, 2560, 4, 4), (65, 1024, 20, 4),
])
@pytest.mark.parametrize('strided', [False, True])
@torch.inference_mode()
def test_unpacked_projections_match_independent_oracle(rows, width, nf, nr, dtype, strided, precision_policy):
    torch.manual_seed(43)
    mod = owner(width, nf, nr, dtype)
    x = torch.randn(1, rows, width * (2 if strided else 1), device='cuda', dtype=dtype)
    if strided:
        x = x[..., ::2]
    baseline = [m(x) for m in (mod.first, mod.second)]
    reference = [torch.nn.functional.linear(x.double(), m.weight.double(), m.bias.double())
                 for m in (mod.first, mod.second)]
    actual = tuple(mod(x).values())
    for a, ref, b in zip(actual, reference, baseline):
        precision_policy.assert_close(a.double(), ref, kind='forward', baseline=b.double())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('dtype', [torch.bfloat16])
@pytest.mark.parametrize('rows', [1, 256, 1025])
@torch.inference_mode()
def test_bias_cancellation_and_checkpoint(rows, dtype, precision_policy):
    mod = owner(1024, dtype=dtype, bias=False)
    for m in (mod.first, mod.second):
        m.weight.zero_()
        m.weight[:, 0] = 1048576
        m.weight[:, 1] = -1048576
        m.weight[:, 2] = .5
    mod.first.bias.fill_(-.5)
    x = torch.ones(1, rows, 1024, device='cuda', dtype=dtype)
    identities = [id(p) for p in mod.parameters()]
    pointers = [p.data_ptr() for p in mod.parameters()]
    tuple(mod(x).values())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tuple(mod(x).values())
    for change in (0., 1.):
        checkpoint = {n: p.clone() for n, p in mod.state_dict().items()}
        checkpoint['first.bias'].add_(change)
        mod.load_state_dict(checkpoint)
        graph.replay()
        for a, m in zip(out, (mod.first, mod.second)):
            ref = torch.nn.functional.linear(x.double(), m.weight.double(), None if m.bias is None else m.bias.double())
            precision_policy.assert_close(a.double(), ref, kind='forward', baseline=m(x).double())
    assert identities == [id(p) for p in mod.parameters()]
    assert pointers == [p.data_ptr() for p in mod.parameters()]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_hooks_autograd_and_autocast_preserved():
    mod = owner(17)
    x = torch.randn(1, 16, 17, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    assert all(torch.equal(value, layer(x))
               for value, layer in zip(mod(x).values(), (mod.first, mod.second)))
    sum(value.float().sum() for value in mod(x).values()).backward()
    assert x.grad is not None and all(p.grad is not None for p in mod.parameters())
    with torch.no_grad():
        seen = []
        hook = mod.first.register_forward_hook(lambda *args: seen.append(True))
        mod(x)
        assert seen == [True]
        hook.remove()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            assert all(torch.equal(value, layer(x)) for value, layer in
                       zip(mod(x).values(), (mod.first, mod.second)))
        mod.train()
        assert all(torch.equal(value, layer(x)) for value, layer in
                   zip(mod(x).values(), (mod.first, mod.second)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_unpacked_projections_accept_empty_rows():
    mod = owner(17)
    out = tuple(mod(torch.empty(2, 0, 17, device='cuda', dtype=torch.bfloat16)).values())
    assert [x.shape for x in out] == [torch.Size([2, 0, 4]), torch.Size([2, 0, 4])]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_fp32_preserves_original_projections():
    mod = owner(17, dtype=torch.float32)
    x = torch.randn(1, 256, 17, device='cuda')
    assert all(torch.equal(value, layer(x)) for value, layer in
               zip(mod(x).values(), (mod.first, mod.second)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('router_bias', [False, True])
@torch.inference_mode()
def test_bias_free_decay_projection(router_bias, precision_policy):
    # Mamba2 decay uses a bias-free projection; the router bias is independent.
    torch.manual_seed(73)
    mod = owner(127, nf=5, nr=3, bias=router_bias)
    mod.first = torch.nn.Linear(127, 5, bias=False).cuda().bfloat16().eval()
    x = torch.randn(1, 257, 127, device='cuda', dtype=torch.bfloat16)
    out = tuple(mod(x).values())
    for actual, layer in zip(out, (mod.first, mod.second)):
        reference = torch.nn.functional.linear(
            x.double(), layer.weight.double(),
            None if layer.bias is None else layer.bias.double(),
        )
        precision_policy.assert_close(
            actual.double(), reference, kind='forward', baseline=layer(x).double(),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('parameter', ['weight', 'bias'])
@torch.inference_mode()
def test_replaced_parameter_shape_uses_original_validation(parameter):
    mod = owner(17)
    shape = (4, 18) if parameter == 'weight' else (3,)
    setattr(mod.first, parameter, torch.nn.Parameter(torch.zeros(shape, device='cuda', dtype=torch.bfloat16)))
    x = torch.randn(1, 3, 17, device='cuda', dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        mod(x)


@torch.inference_mode()
def test_public_native_projections_and_global_hooks():
    mod = owner(127)
    x = torch.randn(2, 17, 127, device="cuda", dtype=torch.bfloat16)
    modules = (mod.first, mod.second)
    actual = tuple(mod(x).values())
    seen = []
    handle = torch.nn.modules.module.register_module_forward_hook(
        lambda module, args, output: (seen.append(module), output + 1)[1]
        if isinstance(module, torch.nn.Linear) else None)
    try:
        hooked = tuple(mod(x).values())
        assert seen == list(modules)
        for got, module in zip(hooked, modules):
            expected = torch.nn.functional.linear(x, module.weight, module.bias) + 1
            assert torch.equal(got, expected)
    finally:
        handle.remove()
    assert all(value.shape == (2, 17, 4) for value in actual)


@pytest.mark.parametrize("mode", ["eager", "compile", "cudagraph", "compile_cudagraph",
                                  "fullgraph_compile", "fullgraph_compile_cudagraph"])
@torch.inference_mode()
def test_unpacked_projections_match_native_modules_across_execution_modes(mode, precision_policy):
    mod = owner(127)
    x = torch.randn(2, 17, 127, device="cuda", dtype=torch.bfloat16)
    def forward():
        return tuple(mod(x).values())
    fn = torch.compile(forward, fullgraph=mode.startswith("fullgraph")) if "compile" in mode else forward
    for _ in range(3):
        fn()
    graph = None
    if "cudagraph" in mode:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = fn()
    pointers = [parameter.data_ptr() for parameter in mod.parameters()]
    for _ in range(3):
        x.normal_()
        mod.first.weight.mul_(.9)
        mod.second.bias.add_(.1)
        if graph is None:
            outputs = fn()
        else:
            graph.replay()
        for got, module in zip(outputs, (mod.first, mod.second)):
            reference = torch.nn.functional.linear(x.double(), module.weight.double(), module.bias.double())
            precision_policy.assert_close(got.double(), reference, baseline=module(x).double(), kind="forward")
    assert pointers == [parameter.data_ptr() for parameter in mod.parameters()]


@pytest.mark.parametrize("widths", [(16, 16), (16, 17)])
@torch.inference_mode()
def test_unpacked_projections_match_native_modules_at_narrow_width_boundaries(widths, precision_policy):
    mod = owner(127, nf=widths[0], nr=widths[1])
    x = torch.randn(1, 17, 127, device="cuda", dtype=torch.bfloat16)
    modules = (mod.first, mod.second)
    # Both sides of the former fusion boundary use independent native calls.
    for got, module in zip(mod(x).values(), modules):
        reference = torch.nn.functional.linear(x.double(), module.weight.double(), module.bias.double())
        precision_policy.assert_close(got.double(), reference, baseline=module(x).double(), kind="forward")


@torch.inference_mode()
def test_compile_selects_independent_native_linears():
    mod = owner(127)
    x = torch.randn(2, 17, 127, device="cuda", dtype=torch.bfloat16)
    def forward(x):
        return tuple(mod(x).values())
    explanation = torch._dynamo.explain(forward)(x)
    assert explanation.graph_break_count == 0
    targets = [str(node.target) for graph in explanation.graphs for node in graph.graph.nodes]
    assert sum("linear" in target for target in targets) == 2
    assert not any("triton_kernel_wrapper" in target for target in targets)
