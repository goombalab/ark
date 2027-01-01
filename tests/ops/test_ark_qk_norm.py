"""Ark qk norm coverage."""

import pytest
import torch

from fla.modules.layernorm import LayerNorm, RMSNorm
from fla.ops.ark.qk_normalization import _QKNorm, qk_norm

from tests.ark_norm_reference import norm_reference

# Grouped normalization preserves the existing numerical contract.

# FP32 input normalization uses FP64 working variance arithmetic.

# Launch tuning preserves the fixed fused operator's outputs and gradients.

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("cls", [LayerNorm, RMSNorm])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("width", [17, 64, 128, 1024])
def test_qk_norm_matches_oracle_forward_and_backward(cls, dtype, width, packed, precision_policy, ark_execution):
    torch.manual_seed(17)
    modules = [cls(width, bias=True).to(device="cuda", dtype=dtype) for _ in range(4)]
    xs = [
        torch.randn(2, 33, h, width, device="cuda", dtype=dtype, requires_grad=True)
        for h in (4, 2, 4, 1)
    ]
    if packed:
        # Regression: input token stride must never be used for contiguous dx.
        # A nonzero offset and partial token tile expose the D1024 wide path.
        xs = [torch.randn(2, 33, 2 * x.shape[-2] * width + 11,
                          device="cuda", dtype=dtype, requires_grad=True)
              [..., 7:7 + x.shape[-2] * width].unflatten(-1, (x.shape[-2], width))
              for x in xs]
    run = ark_execution.operator(lambda *values: qk_norm(values, modules), xs, modules=modules)
    actual = run(*xs)
    expected, refs = norm_reference(xs, modules, fp64=True)
    baseline, lows = norm_reference(xs, modules)
    grads = [torch.randn_like(y) for y in actual]
    for a, e, low in zip(actual, expected, baseline):
        precision_policy.assert_close(a.double(), e, kind="forward", baseline=low)
    inputs = (*xs, *[m.weight for m in modules], *[m.bias for m in modules])
    ag = torch.autograd.grad(actual, inputs, grads)
    eg = torch.autograd.grad(expected, refs, [g.double() for g in grads])
    bg = torch.autograd.grad(baseline, lows, grads)
    for a, e, low in zip(ag, eg, bg):
        precision_policy.assert_close(a.double(), e, kind="backward", baseline=low)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_qk_norm_strides_aliases_and_repeated_inference(precision_policy):
    torch.manual_seed(18)
    modules = [RMSNorm(64).cuda() for _ in range(4)]
    x = torch.randn(3, 5, 2, 64, device="cuda").transpose(0, 1)
    inputs = (x, x[:, :, :1], x, x[:, :, :1])
    with torch.inference_mode():
        saved = []
        for _ in range(3):
            actual = qk_norm(inputs, modules)
            expected, _ = norm_reference(inputs, modules, fp64=True)
            baseline, _ = norm_reference(inputs, modules)
            for a, e, low in zip(actual, expected, baseline):
                precision_policy.assert_close(a.double(), e, kind="forward", baseline=low)
                saved.append((a, a.clone()))
            x.add_(0.1)
        # Previously returned tensors must remain bitwise unchanged.
        for a, expected in saved:
            torch.testing.assert_close(a, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_qk_norm_strided_weights_and_owned_backward_statistics(precision_policy):
    torch.manual_seed(19)
    modules = [RMSNorm(17, bias=True).cuda() for _ in range(4)]
    for m in modules:
        m.weight = torch.nn.Parameter(torch.randn(34, device="cuda")[::2])
        m.bias = torch.nn.Parameter(torch.randn(34, device="cuda")[::2])
    xs = [torch.randn(2, 3, 17, device="cuda", requires_grad=True) for _ in modules]
    actual = qk_norm(xs, modules)
    expected, refs = norm_reference(xs, modules, fp64=True)
    baseline, lows = norm_reference(xs, modules)
    for a, e, low in zip(actual, expected, baseline):
        precision_policy.assert_close(a.double(), e, kind="forward", baseline=low)
    targets = (*xs, *[m.weight for m in modules], *[m.bias for m in modules])
    grads = [torch.randn_like(x) for x in xs]
    for a, e, low in zip(
        torch.autograd.grad(actual, targets, grads),
        torch.autograd.grad(expected, refs, [g.double() for g in grads]),
        torch.autograd.grad(baseline, lows, grads),
    ):
        precision_policy.assert_close(a.double(), e, kind="backward", baseline=low)


@pytest.mark.parametrize("rms", [False, True])
@pytest.mark.parametrize("width", [1, 17, 128])
@pytest.mark.parametrize("mode", ["constant_large", "varying_large", "tiny"])
def test_fp32_normalization_extreme_forward_backward(rms, width, mode, precision_policy):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(1029)
    cls = RMSNorm if rms else LayerNorm
    modules = [cls(width, eps=1e-6, bias=True).cuda() for _ in range(4)]
    inputs = []
    for heads in (4, 2, 4, 2):
        x = torch.randn(1, 3, heads, width, device="cuda")
        if mode == "constant_large":
            x.fill_(1e20)
        elif mode == "varying_large":
            x.mul_(1e20)
        else:
            x.mul_(1e-7)
        inputs.append(x.requires_grad_())
    actual = qk_norm(inputs, modules, feature_map="log_1plus_elu")
    reference_inputs = [x.detach().double().requires_grad_() for x in inputs]
    weights = [m.weight.detach().double().requires_grad_() for m in modules]
    biases = [m.bias.detach().double().requires_grad_() for m in modules]
    ys = []
    for x, w, b in zip(reference_inputs, weights, biases):
        z = x if rms else x - x.mean(-1, keepdim=True)
        ys.append(z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6) * w + b)
    logs = [torch.where(y > 0, torch.log1p(y.clamp_min(0)), y) for y in ys[:2]]
    expected = (*ys, *logs)
    gradients = [torch.randn_like(y) for y in actual]
    ag = torch.autograd.grad(
        actual,
        (*inputs, *[m.weight for m in modules], *[m.bias for m in modules]),
        gradients,
    )
    eg = torch.autograd.grad(
        expected,
        (*reference_inputs, *weights, *biases),
        [g.double() for g in gradients],
    )
    baseline, low_inputs = norm_reference(inputs, modules, log_features=True)
    low_gradients = torch.autograd.grad(baseline, low_inputs, gradients)
    for a, e, low in zip(actual, expected, baseline):
        precision_policy.assert_close(a.double(), e, kind="forward", baseline=low)
    for a, e, low in zip(ag, eg, low_gradients):
        precision_policy.assert_close(a.double(), e, kind="backward", baseline=low)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("feature_map", ["log_1plus_elu", "log_exp", "log_relu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("length", [1, 17, 64, 65])
def test_qk_norm_tile_selection_preserves_bitwise_outputs_and_gradients(dtype, length, feature_map):
    torch.manual_seed(719)
    q = torch.randn(1, length, 20, 128, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(1, length, 4, 128, device="cuda", dtype=dtype, requires_grad=True)
    modules = [RMSNorm(128, eps=1e-6).cuda().to(dtype) for _ in range(4)]
    for module in modules:
        module.weight.data.uniform_(0.5, 1.5)
    inputs = (q, k, q, k)
    # Compare internal launch geometry without exposing it in the public API.
    ref = _QKNorm.apply(
        tuple(m.eps for m in modules),
        tuple(isinstance(m, RMSNorm) for m in modules),
        32, 4, feature_map,
        *inputs,
        *(m.weight for m in modules),
        *(m.bias for m in modules),
        torch.float32,
        False,  # is_decode
    )
    out = qk_norm(inputs, modules, feature_map=feature_map)
    for actual, expected in zip(out, ref):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    gradients = [torch.randn_like(x) for x in out]
    parameters = [q, k, *[m.weight for m in modules]]
    for actual, expected in zip(
        torch.autograd.grad(out, parameters, gradients),
        torch.autograd.grad(ref, parameters, gradients),
    ):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("feature_map", [None, "log_1plus_elu", "log_exp"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width,length", [(128, 1), (128, 17), (33, 1), (17, 65)])
def test_qk_norm_forward_and_gradients_match_independent_oracle(dtype, width, length, feature_map, precision_policy):

    torch.manual_seed(177)
    q = torch.randn(1, length, 4, width, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(1, length, 2, width, device="cuda", dtype=dtype, requires_grad=True)
    ms = [RMSNorm(width, eps=1e-6).cuda().to(dtype) for _ in range(4)]
    xs = (q, k, q, k)
    actual = qk_norm(xs, ms, feature_map=feature_map)

    def ref(ideal):
        work = torch.float64 if ideal else dtype
        a = q.detach().to(work).requires_grad_()
        b = k.detach().to(work).requires_grad_()
        weights = [m.weight.detach().to(work).requires_grad_() for m in ms]
        ys = []
        keep_fp32 = dtype == torch.bfloat16 and feature_map is not None
        for i, (x, w) in enumerate(zip((a, b, a, b), weights)):
            z = x.double() if ideal else x.float()
            y = z * torch.rsqrt((z * z).mean(-1, keepdim=True) + 1e-6) * w.to(z.dtype)
            ys.append(y if ideal or (keep_fp32 and i < 2) else y.to(dtype))
        logs = []
        for y in ys[:2]:
            z = y if ideal else y.float()
            logs.append(z if feature_map == "log_exp" else torch.where(z > 0, torch.log1p(z.clamp_min(0)), z))
        return ((*ys, *logs) if feature_map else tuple(ys)), (a, b, *weights)

    oracle, op = ref(True)
    baseline, bp = ref(False)
    gradients = [torch.randn_like(x) for x in actual]
    ag = torch.autograd.grad(actual, (q, k, *[m.weight for m in ms]), gradients)
    og = torch.autograd.grad(oracle, op, [x.double() for x in gradients])
    bg = torch.autograd.grad(baseline, bp, gradients)
    policy = precision_policy
    for a, o, b in zip(actual, oracle, baseline):
        policy.assert_close(a.double(), o, baseline=b.double(), kind="forward")
    for a, o, b in zip(ag, og, bg):
        policy.assert_close(a.double(), o, baseline=b.double(), kind="backward")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("feature_map", ["log_1plus_elu", "log_exp", "log_relu"])
@pytest.mark.parametrize("rms", [False, True])
@pytest.mark.parametrize("width,length", [(17, 1), (64, 65), (128, 17), (64, 0)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_qk_norm_inference_preserves_optional_outputs(rms, width, length, dtype, feature_map):
    from fla.modules.layernorm import LayerNorm
    cls = RMSNorm if rms else LayerNorm
    modules = [cls(width, eps=1e-6).cuda().to(dtype) for _ in range(4)]
    # Sliced inputs exercise the contiguous conversion shared by both modes.
    q = torch.randn(1, length, 4, width * 2, device="cuda", dtype=dtype)[..., ::2]
    k = torch.randn(1, length, 2, width * 2, device="cuda", dtype=dtype)[..., ::2]
    inputs = (q, k, q, k)
    reference = qk_norm(inputs, modules, feature_map=feature_map)
    with torch.no_grad():
        all_outputs = qk_norm(inputs, modules, feature_map=feature_map)
        actual = qk_norm(inputs, modules, feature_map=feature_map, return_linear=False)
    assert actual[:2] == (None, None)
    for a, b in zip(all_outputs, reference):
        assert torch.equal(a, b)
    for a, b in zip(actual[2:], reference[2:]):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="no gradients"):
        qk_norm(inputs, modules, feature_map=feature_map, return_linear=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("consumer", ["normalized", "log", "both"])
@pytest.mark.parametrize("width", [1, 33])
@pytest.mark.parametrize("rms", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_exp_matches_fp32_preactivation_with_partial_cotangents(dtype, rms, width, consumer):
    from fla.modules.activations import exp_log_feature
    from fla.modules.layernorm import LayerNorm

    torch.manual_seed(691)
    cls = RMSNorm if rms else LayerNorm
    modules = [cls(width, bias=True).cuda().to(dtype) for _ in range(4)]
    with torch.no_grad():
        for m in modules:
            m.weight.uniform_(0.5, 1.5)
            # These are finite log features even where evaluating exp would overflow.
            m.bias.copy_(torch.linspace(-1000, 1000, width, device="cuda", dtype=dtype))
    inputs = tuple(
        (torch.randn(2, 17, h, width * 2, device="cuda", dtype=dtype) * 1e-5)
        [..., ::2].requires_grad_()
        for h in (4, 2, 4, 2)
    )
    normalized = qk_norm(inputs, modules, feature_map="log_1plus_elu")[:4]
    assert all(y.dtype == torch.float32 for y in normalized[:2])
    expected = (*normalized, *(exp_log_feature(y) for y in normalized[:2]))
    actual = qk_norm(inputs, modules, feature_map="log_exp")
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, rtol=0, atol=0)
    if dtype == torch.float32:
        assert actual[0].data_ptr() == actual[4].data_ptr()
        assert actual[1].data_ptr() == actual[5].data_ptr()
    selected = slice(0, 4) if consumer == "normalized" else slice(2, 6) if consumer == "log" else slice(None)
    gradients = [torch.randn(*x.shape[:-1], x.shape[-1] * 2, device="cuda", dtype=x.dtype)[..., ::2]
                 for x in actual[selected]]
    parameters = (*inputs, *(m.weight for m in modules), *(m.bias for m in modules))
    ag = torch.autograd.grad(actual[selected], parameters, gradients)
    eg = torch.autograd.grad(expected[selected], parameters, gradients)
    for a, e in zip(ag, eg):
        torch.testing.assert_close(a, e, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_exp_compile_matches_separate_path(dtype, inference, precision_policy):
    torch.manual_seed(271)
    modules = [RMSNorm(33, bias=True).cuda().to(dtype) for _ in range(4)]
    inputs = tuple(torch.randn(1, 17, h, 33, device="cuda", dtype=dtype,
                               requires_grad=not inference) for h in (4, 2, 4, 2))

    def normalize(*xs):
        return qk_norm(xs, modules, feature_map="log_exp", return_linear=not inference)

    def separate(*xs):
        normalized = qk_norm(xs, modules, feature_map="log_1plus_elu")[:4]
        logs = tuple(x.float() for x in normalized[:2])
        return (*normalized, *logs) if not inference else (None, None, *normalized[2:], *logs)

    with torch.set_grad_enabled(not inference):
        expected = torch.compile(separate, fullgraph=True)(*inputs)
        actual = torch.compile(normalize, fullgraph=True)(*inputs)
        for a, e in zip(actual, expected):
            if e is None:
                assert a is None
            else:
                torch.testing.assert_close(a, e, rtol=0, atol=0)
        if not inference:
            grads = [torch.randn_like(x) for x in expected]
            params = (*inputs, *(m.weight for m in modules), *(m.bias for m in modules))
            eg = torch.autograd.grad(expected, params, grads)
            ag = torch.autograd.grad(actual, params, grads)
            oracle, oracle_parameters = _exp_norm_oracle(inputs, modules)
            og = torch.autograd.grad(oracle, oracle_parameters, [g.double() for g in grads])
            for a, e, b in zip(ag, og, eg):
                precision_policy.assert_close(a.double(), e, baseline=b.double(), kind="backward")

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("feature_map", [None, "log_exp", "log_1plus_elu", "log_relu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_saved_feature_inputs_only_for_nonlinear_log_maps(feature_map, dtype):
    inputs = tuple(torch.randn(1, 17, 2, 32, device="cuda", dtype=dtype,
                               requires_grad=True) for _ in range(4))
    modules = [RMSNorm(32, eps=1e-6).cuda().to(dtype) for _ in inputs]
    saved = []
    def pack(tensor):
        saved.append(tensor.data_ptr())
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        outputs = qk_norm(inputs, modules, feature_map=feature_map)
    for output in outputs[:2]:
        assert (output.data_ptr() in saved) == (feature_map in ("log_1plus_elu", "log_relu"))
    # Normalization still retains its input tensors in every mode.
    assert all(x.data_ptr() in saved for x in inputs)
    grads = torch.autograd.grad(outputs, (*inputs, *(m.weight for m in modules)),
                                tuple(torch.ones_like(y) for y in outputs))
    assert all(torch.isfinite(g).all() for g in grads)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("feature_map", [None, "log_exp", "log_1plus_elu", "log_relu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [1, 33, 1024])
@pytest.mark.parametrize("needed", ["input", "weight", "bias"])
@pytest.mark.parametrize("stream", [0, 1])
def test_qk_partial_stream_and_frozen_gradients(feature_map, dtype, width, needed, stream):
    from fla.modules.layernorm import LayerNorm
    torch.manual_seed(127)
    inputs = tuple(torch.randn(1, 17, 2, width, device="cuda", dtype=dtype,
                               requires_grad=True) for _ in range(4))
    modules = [(RMSNorm if i % 2 else LayerNorm)(width, bias=True).cuda().to(dtype)
               for i in range(4)]
    outputs = qk_norm(inputs, modules, feature_map=feature_map)
    # All-zero peers give a full-backward reference for the selected stream.
    selected = stream if feature_map is None else 4 + stream
    grads = [torch.zeros_like(y) for y in outputs]
    grads[selected].normal_()
    leaves = (*inputs, *(m.weight for m in modules), *(m.bias for m in modules))
    expected = torch.autograd.grad(outputs, leaves, grads)
    for x in inputs:
        x.requires_grad_(needed == "input")
    for m in modules:
        m.weight.requires_grad_(needed == "weight")
        m.bias.requires_grad_(needed == "bias")
    outputs = qk_norm(inputs, modules, feature_map=feature_map)
    requested = tuple(x for x in leaves if x.requires_grad)
    actual = torch.autograd.grad(outputs[selected], requested, grads[selected],
                                 allow_unused=True, materialize_grads=True)
    reference = [g for x, g in zip(leaves, expected) if x.requires_grad]
    for a, b in zip(actual, reference):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("feature", ["exp", "1+elu"])
@pytest.mark.parametrize("batch,length", [(2, 17), (8, 2048)])
def test_log_norm_keeps_fp32_preactivations_and_cotangents(decode, feature, batch, length, precision_policy):
    from fla.modules.activations import LOG_ACT2FN
    from fla.modules.layernorm import grouped_norms as norms

    torch.manual_seed(8721)
    inputs = tuple(torch.randn(batch, 1 if decode else length, h, 64,
                              device="cuda", dtype=torch.bfloat16, requires_grad=True)
                   for h in (4, 2, 4, 2))
    modules = tuple(RMSNorm(64).cuda() for _ in inputs)
    with torch.no_grad():
        for module in modules:
            module.weight.uniform_(0.7, 1.3)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if decode:
            normalized, logs = norms(inputs, modules, log_mode=feature)
        else:
            values = qk_norm(inputs, modules, feature_map=(
                "log_exp" if feature == "exp" else "log_1plus_elu"))
            normalized, logs = values[:4], values[4:]
    assert all(y.dtype == torch.float32 for y in (*normalized[:2], *logs))
    assert all(y.dtype == torch.bfloat16 for y in normalized[2:])
    if feature == "exp":
        assert all(y.data_ptr() == log.data_ptr() for y, log in zip(normalized, logs))
    assert all(torch.any(y != y.bfloat16().float()) for y in normalized[:2])
    oracle, oracle_leaves = norm_reference(inputs, modules, fp64=True)
    baseline, baseline_leaves = norm_reference(inputs, modules, fp32_first_two=True)
    actual = (*normalized[:2], *logs)
    expected = (*oracle[:2], *(LOG_ACT2FN[feature](y) for y in oracle[:2]))
    low = (*baseline[:2], *(LOG_ACT2FN[feature](y) for y in baseline[:2]))
    # Opposing cotangents expose premature rounding before their sum.
    gradients = tuple(torch.full_like(y, v) for y, v in zip(actual, (1., 1., -0.999, -0.999)))
    leaves = (*inputs, *(m.weight for m in modules))
    got = torch.autograd.grad(actual, leaves, gradients, allow_unused=True)
    want = torch.autograd.grad(expected, oracle_leaves, tuple(g.double() for g in gradients), allow_unused=True)
    lower = torch.autograd.grad(low, baseline_leaves, gradients, allow_unused=True)
    for a, o, b in zip(actual, expected, low):
        precision_policy.assert_close(a.double(), o, baseline=b.double(), kind="forward")
    for a, o, b in zip(got, want, lower):
        if a is not None:
            precision_policy.assert_close(a.double(), o, baseline=b.double(), kind="backward")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("compile", [False, True])
@pytest.mark.parametrize("length", [1, 17, 511, 512, 513])
@pytest.mark.parametrize("width", [1, 64])
def test_relu_log_normalization_reference(dtype, compile, length, width, precision_policy):
    from fla.modules.activations import relu_log_feature
    from fla.modules.layernorm import grouped_norms as norms

    torch.manual_seed(8723)
    xs = tuple(torch.randn(2, length, h, width, device="cuda", dtype=dtype)
               for h in (4, 2, 4, 2))
    for x in xs:
        x[:, 0, 0] = 0
        x.requires_grad_()
    modules = tuple(RMSNorm(width).cuda() for _ in xs)
    def run(*inputs):
        return qk_norm(inputs, modules, feature_map="log_relu")
    if compile:
        # Each shape/dtype is an independent full-graph compile test. Do not
        # consume the per-code-object recompile limit across parametrizations.
        torch._dynamo.reset()
    actual = (torch.compile(run, fullgraph=True, dynamic=False) if compile else run)(*xs)
    oracle, leaves = norm_reference(xs, modules, fp64=True)
    baseline, low_leaves = norm_reference(xs, modules, fp32_first_two=True)
    oracle = (*oracle, *(relu_log_feature(y) for y in oracle[:2]))
    baseline = (*baseline, *(relu_log_feature(y) for y in baseline[:2]))
    assert all(y.dtype == torch.float32 for y in (*actual[:2], *actual[4:]))
    for a, o, b in zip(actual, oracle, baseline):
        torch.testing.assert_close(torch.isneginf(a), torch.isneginf(o), rtol=0, atol=0)
        finite = torch.isfinite(o)
        if finite.any():
            precision_policy.assert_close(a[finite].double(), o[finite], baseline=b[finite].double(), kind="forward")
    cotangents = tuple(torch.randn_like(a) for a in actual)
    got = torch.autograd.grad(actual, (*xs, *(m.weight for m in modules)), cotangents)
    expected = torch.autograd.grad(oracle, leaves, tuple(g.double() for g in cotangents))
    low = torch.autograd.grad(baseline, low_leaves, cotangents)
    for a, o, b in zip(got, expected, low):
        precision_policy.assert_close(a.double(), o, baseline=b.double(), kind="backward")
    # Both dispatchers retain the same representation, including absent mass.
    with torch.no_grad():
        normalized, logs = norms(xs, modules, log_mode="relu")
    for a, b, ref, low in zip(actual[4:], logs, oracle[4:], baseline[4:]):
        torch.testing.assert_close(torch.isneginf(a), torch.isneginf(b), rtol=0, atol=0)
        finite = torch.isfinite(ref)
        if finite.any():
            precision_policy.assert_close(b[finite].double(), ref[finite], baseline=low[finite].double(), kind="forward")
        else:
            # A singleton ReLU head can have no positive mass at all.
            for tensor in (a, b, ref, low):
                assert torch.isneginf(tensor).all()
        torch.testing.assert_close(a[finite], b[finite], rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_relu_log_normalization_absent_and_nonfinite(dtype):
    from fla.modules.activations import relu_log_feature

    xs = tuple(torch.zeros(1, 1, 1, 6, device="cuda", dtype=dtype, requires_grad=True)
               for _ in range(4))
    modules = tuple(RMSNorm(6, bias=True).cuda() for _ in xs)
    bias = torch.tensor([-torch.inf, torch.inf, torch.nan, 0., -1., 1.], device="cuda")
    with torch.no_grad():
        for m in modules:
            m.bias.copy_(bias)
    ys = qk_norm(xs, modules, feature_map="log_relu")
    for log in ys[4:]:
        torch.testing.assert_close(log, relu_log_feature(bias).reshape_as(log),
                                   rtol=0, atol=0, equal_nan=True)
    gradients = torch.autograd.grad(ys[4:], (modules[0].bias, modules[1].bias),
                                    tuple(torch.ones_like(y) for y in ys[4:]))
    for gradient in gradients:
        torch.testing.assert_close(gradient, torch.tensor([0., 0., 0., 0., 0., 1.], device="cuda"),
                                   rtol=0, atol=0)


def _exp_norm_oracle(inputs, modules):
    """FP64 VJP: output storage rounding does not round internal cotangents."""
    from fla.modules.layernorm import RMSNorm
    xs = tuple(x.detach().double().requires_grad_() for x in inputs)
    ws = tuple(m.weight.detach().double().requires_grad_() for m in modules)
    bs = tuple(m.bias.detach().double().requires_grad_() for m in modules)
    ys = []
    for i, (x, w, b, m, source) in enumerate(zip(xs, ws, bs, modules, inputs)):
        centered = x if isinstance(m, RMSNorm) else x - x.mean(-1, keepdim=True)
        y = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + m.eps) * w + b
        # Retain forward storage values without imposing an artificial
        # reduced-precision boundary on the reference's internal derivative.
        y = y + (y.to(torch.float32 if i < 2 else source.dtype).double() - y).detach()
        ys.append(y)
    return (*ys, *ys[:2]), (*xs, *ws, *bs)



from tests.ark_execution_modes import MODES


@pytest.mark.parametrize("consumer", ["normalized", "log", "both"])
@pytest.mark.parametrize("width", [1, 33])
@pytest.mark.parametrize("rms", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_exp_matches_separate_cast_with_partial_cotangents(dtype, rms, width, consumer, precision_policy):
    from fla.modules.activations import exp_log_feature
    from fla.modules.layernorm import LayerNorm

    torch.manual_seed(691)
    cls = RMSNorm if rms else LayerNorm
    modules = [cls(width, bias=True).cuda().to(dtype) for _ in range(4)]
    with torch.no_grad():
        for m in modules:
            m.weight.uniform_(0.5, 1.5)
            # These are finite log features even where evaluating exp would overflow.
            m.bias.copy_(torch.linspace(-1000, 1000, width, device="cuda", dtype=dtype))
    inputs = tuple(
        (torch.randn(2, 17, h, width * 2, device="cuda", dtype=dtype) * 1e-5)
        [..., ::2].requires_grad_()
        for h in (4, 2, 4, 2)
    )
    normalized = qk_norm(inputs, modules)
    expected = (*normalized, *(exp_log_feature(y) for y in normalized[:2]))
    actual = qk_norm(inputs, modules, feature_map="log_exp")
    oracle, oracle_parameters = _exp_norm_oracle(inputs, modules)
    # Recurrent outputs now retain FP32 precision. Validate against the oracle
    # with the separate reduced-storage path as the policy baseline, rather
    # than requiring the old rounding at this intentionally removed boundary.
    for a, o, b in zip(actual, oracle, expected):
        precision_policy.assert_close(a.double(), o, baseline=b.double(), kind="forward")
    for i in (0, 1):
        assert actual[i].dtype == torch.float32
        assert actual[i].data_ptr() == actual[i + 4].data_ptr()
    for i in (2, 3):
        torch.testing.assert_close(actual[i], expected[i], rtol=0, atol=0)
    selected = slice(0, 4) if consumer == "normalized" else slice(2, 6) if consumer == "log" else slice(None)
    gradients = [torch.randn(*x.shape[:-1], x.shape[-1] * 2, device="cuda", dtype=x.dtype)[..., ::2]
                 for x in actual[selected]]
    parameters = (*inputs, *(m.weight for m in modules), *(m.bias for m in modules))
    ag = torch.autograd.grad(actual[selected], parameters, gradients)
    eg = torch.autograd.grad(expected[selected], parameters, gradients)
    og = torch.autograd.grad(oracle[selected], oracle_parameters, [g.double() for g in gradients])
    for a, e, b in zip(ag, og, eg):
        precision_policy.assert_close(a.double(), e, baseline=b.double(), kind="backward")



@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("feature_map", ["log_1plus_elu", "log_exp", "raw_1plus_elu"])
def test_qk_norm_shared_inputs_preserve_gradients_across_execution_modes(mode, dtype, feature_map, precision_policy):
    """Both normalization branches must contribute when their inputs alias."""
    from tests.ark_execution_modes import TrainingExecution

    torch.manual_seed(827)
    q = torch.randn(2, 17, 4, 64, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(2, 17, 2, 64, device="cuda", dtype=dtype, requires_grad=True)
    modules = [RMSNorm(64, eps=1e-6).cuda().float() for _ in range(4)]
    weights = tuple(m.weight for m in modules)
    cotangents = tuple(torch.randn_like(x, dtype=torch.float32)
                       for x in (q, k, q, k, q, k))

    def forward(a, b):
        outputs = qk_norm((a, b, a, b), modules,
                          feature_map=None if feature_map == "raw_1plus_elu" else feature_map)
        if feature_map == "raw_1plus_elu":
            from fla.modules.activations import one_plus_elu
            outputs = (one_plus_elu(outputs[0].float()), one_plus_elu(outputs[1].float()),
                       *outputs[2:])
        return tuple(y.float() * g for y, g in zip(outputs, cotangents))

    execution = TrainingExecution(forward, (q, k), weights, mode)
    for _ in range(2):
        with torch.no_grad():
            q.add_(0.125)
            k.sub_(0.0625)
        actual, gradients = execution.run()

        def reference(ideal):
            work = torch.float64 if ideal else dtype
            a = q.detach().to(work).requires_grad_()
            b = k.detach().to(work).requires_grad_()
            ws = tuple(w.detach().to(torch.float64 if ideal else torch.float32).requires_grad_()
                       for w in weights)
            ys = []
            for i, (x, w) in enumerate(zip((a, b, a, b), ws)):
                z = x.double() if ideal else x.float()
                y = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6) * w
                fused = feature_map != "raw_1plus_elu"
                ys.append(y if ideal or (fused and i < 2) else y.to(dtype))
            logs = []
            for y in ys[:2]:
                z = y if ideal else y.float()
                logs.append(z if feature_map == "log_exp" else
                            torch.where(z > 0, torch.log1p(z.clamp_min(0)), z))
            if feature_map == "raw_1plus_elu":
                raw = []
                for y in ys[:2]:
                    z = y if ideal else y.float()
                    raw.append(torch.where(z >= 0, 1 + z, torch.exp(z.clamp_max(0))))
                values = (*raw, *ys[2:])
            else:
                values = (*ys, *logs)
            outputs = tuple(y.to(torch.float64 if ideal else torch.float32) * g
                            for y, g in zip(values, cotangents))
            grads = torch.autograd.grad(outputs, (a, b, *ws),
                                        tuple(torch.ones_like(y) for y in outputs))
            return outputs, grads

        oracle, oracle_grads = reference(True)
        baseline, baseline_grads = reference(False)
        for kind, values, refs, bases in (
            ("forward", actual, oracle, baseline),
            ("backward", gradients, oracle_grads, baseline_grads),
        ):
            for value, ref, base in zip(values, refs, bases):
                precision_policy.assert_close(value.double(), ref.double(),
                                              baseline=base.double(), kind=kind)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cls", [RMSNorm, LayerNorm])
@torch.inference_mode()
def test_decode_normalization_large_fp32(cls):
    modules = tuple(cls(16, eps=1e-6).cuda() for _ in range(4))
    x = torch.full((1, 1, 2, 16), 1e20, device="cuda")
    x[..., 1::2] *= -1
    values = qk_norm((x,) * 4, modules, feature_map="log_1plus_elu", is_decode=True)
    # Alternating signs give a zero mean and an RMS equal to the magnitude.
    for y in values[:4]:
        torch.testing.assert_close(y, x.sign(), atol=0, rtol=0)
    for log in values[4:]:
        torch.testing.assert_close(log, torch.where(x > 0, x.new_tensor(2.).log(), -1.), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("cls", [RMSNorm, LayerNorm])
def test_bf16_qk_norm_large_magnitude(cls, decode, precision_policy):
    x = torch.full((1, 1, 2, 16), 1e20, device="cuda", dtype=torch.bfloat16)
    x[..., 1::2].neg_()
    _check_balanced_norm(x, cls, decode, precision_policy)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp32_decode_layer_norm_adjacent_values(precision_policy):
    x = torch.full((1, 1, 2, 16), 1e20, device="cuda", dtype=torch.float32)
    x[..., 1::2] = torch.nextafter(x[..., 1::2], torch.zeros_like(x[..., 1::2]))
    _check_balanced_norm(x, LayerNorm, True, precision_policy)


def _check_balanced_norm(x, cls, decode, precision_policy):
    modules = [cls(16, eps=1e-6, bias=True).cuda() for _ in range(4)]
    inputs = [x.clone().requires_grad_() for _ in modules]
    actual = qk_norm(inputs, modules, is_decode=decode)
    baseline, leaves = norm_reference(inputs, modules)
    # Two equally frequent values. Subtract before halving to avoid rounding
    # their midpoint back onto one of the inputs. Epsilon is below one ULP.
    half_range = (x[..., :1].float() - x[..., 1:2].float()) * 0.5
    expected = torch.ones_like(x, dtype=torch.float32)
    expected[..., 1::2].neg_()
    for y, low in zip(actual, baseline):
        assert y.dtype == low.dtype == x.dtype
        precision_policy.assert_close(y.float(), expected, baseline=low.float(), kind="forward")

    # This cotangent is orthogonal to both the constant and normalized rows.
    grad = x.new_tensor([1, 1, -1, -1]).repeat(4).expand_as(x).contiguous()
    params = (*inputs, *(m.weight for m in modules), *(m.bias for m in modules))
    grads = torch.autograd.grad(actual, params, [grad] * 4)
    lows = torch.autograd.grad(baseline, leaves, [grad] * 4)
    g = grad.float()
    refs = [g / half_range, (g * expected).sum((0, 1, 2)), g.sum((0, 1, 2))]
    for i, (value, low) in enumerate(zip(grads, lows)):
        assert value.dtype == low.dtype
        precision_policy.assert_close(value.float(), refs[i // 4], baseline=low.float(), kind="backward")
