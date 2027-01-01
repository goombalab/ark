"""Ark projection, normalization, and postprocessing interface contracts."""


import pytest
import torch
from fla.modules.linear import project_linear
import torch.nn.functional as F

from fla.ops.ark.attention import _prepare_features, can_fuse_decode_postprocessing
import fla.ops.ark.projections as projections
from fla.ops.ark.projections import project_ark
from fla.ops.ark.qk_normalization import ArkNormalizedFeatures, normalize_ark
from fla.ops.ark.routing import logit_threshold, routing_masks_from_logits
from fla.ops.utils.decay import log_decay
from tests.models.ark_test_helpers import _tiny_layer, restore_projection_samples


def _layer(**kwargs):
    rng_state = torch.random.get_rng_state()
    layer = _tiny_layer(
        hidden_size=64, num_heads=4, num_kv_heads=2, num_state_heads=2,
        head_qk_dim=16, head_v_dim=16, lora_rank_q=4, lora_rank_k=4,
        use_output_gate=True,
        **kwargs,
    ).cuda().bfloat16()
    restore_projection_samples(layer, rng_state)
    return layer


def _ordinary_qkv(layer, x, *, prepared_input=None):
    values = project_linear((layer.input_proj.q_proj, layer.input_proj.k_proj, layer.input_proj.v_proj), x, prepared_input=prepared_input)
    q, k, v = (value.unflatten(-1, shape) for value, shape in zip(values, (
        (layer.num_heads, layer.head_qk_dim),
        (layer.num_kv_heads, layer.head_qk_dim),
        (layer.num_kv_heads, layer.head_v_dim),
    )))
    qf = q + layer.input_proj.q_feature_preactivation(x).unflatten(-1, (layer.num_heads, layer.head_qk_dim)) if layer.lora_rank_q else q
    kf = k + layer.input_proj.k_feature_preactivation(x).unflatten(-1, (layer.num_state_heads, layer.head_qk_dim)) if layer.lora_rank_k else k
    return q, k, v, qf, kf


def _ordinary(layer, x):
    return (*_ordinary_qkv(layer, x), layer.input_proj.f_proj(x),
            layer.input_proj.router_proj(x), layer.input_proj.g_proj(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("is_decode", [False, True])
@pytest.mark.parametrize("detach", [False, True])
def test_projection_interface_preserves_hooks_and_router_gradients(is_decode, detach):
    layer = _layer().float().train()
    layer.detach_inputs_for_aux_loss = detach
    calls = []
    handles = []
    for name, module in layer.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Sequential)):
            handles.append(module.register_forward_hook(lambda m, args, out, name=name: calls.append(name)))
    parameter_grads = []
    handles.append(layer.input_proj.router_proj.weight.register_hook(lambda grad: parameter_grads.append(grad)))
    try:
        x = torch.randn(2, 1 if is_decode else 17, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = projections.project_ark(layer, x)
        for name in ("q_proj", "k_proj", "v_proj", "f_proj", "router_proj", "g_proj",
                     "q_feature_preactivation", "q_feature_preactivation.0", "q_feature_preactivation.1",
                     "k_feature_preactivation", "k_feature_preactivation.0", "k_feature_preactivation.1"):
            assert calls.count("input_proj." + name) == 1
        result.router_logits.sum().backward()
        assert len(parameter_grads) == 1
        assert layer.input_proj.router_proj.weight.grad is not None
        assert (x.grad is None) == detach
        assert layer.input_proj.q_proj.weight.grad is None
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("feature_map", ["relu", "1+elu", "exp"])
@pytest.mark.parametrize("norm", ["none", "rmsnorm", "layernorm"])
@pytest.mark.parametrize("is_decode", [False, True])
@pytest.mark.parametrize("mode", ["train", "train_no_grad", "eval_grad", "inference"])
def test_normalized_feature_contract(feature_map, norm, is_decode, mode):
    torch.manual_seed(19)
    layer = _tiny_layer(
        hidden_size=64, head_qk_dim=16, head_v_dim=16,
        feature_map=feature_map,
        qk_norm=norm != "none", qk_norm_type="rmsnorm" if norm == "none" else norm,
    ).cuda().to(torch.bfloat16 if mode == "inference" else torch.float32).train(mode.startswith("train"))
    x = torch.randn(2, 1 if is_decode else 17, 64, device="cuda", dtype=torch.bfloat16)
    assert all(p.dtype == (torch.bfloat16 if mode == "inference" else torch.float32) for p in layer.parameters())
    with torch.set_grad_enabled(mode in ("train", "eval_grad")), torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode != "inference"):
        projected = project_ark(layer, x)
        result = normalize_ark(layer, projected, is_decode=is_decode)
        retained = normalize_ark(layer, projected, is_decode=is_decode, retain_preactivations=True)
        assert isinstance(result, ArkNormalizedFeatures)
        assert retained.q_feature_preactivation is not None
        assert retained.k_feature_preactivation is not None
        # Materializing attention must not change recurrence or attention Q/K.
        for actual, expected in zip(
            (result.q, result.k, *result.recurrent_features),
            (retained.q, retained.k, *retained.recurrent_features),
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        omitted = mode == "inference" and not is_decode and norm != "none"
        assert (result.q_feature_preactivation is None) == omitted
        assert (result.k_feature_preactivation is None) == omitted
        if mode in ("train", "eval_grad"):
            # Both recurrence and auxiliary-loss inputs remain connected to projections.
            preactivations = (result.q_feature_preactivation, result.k_feature_preactivation)
            assert all(t.requires_grad for t in preactivations)
            loss = sum(t.float().sum() for t in (*result.recurrent_features, *preactivations))
            gradients = torch.autograd.grad(loss, (projected.q_feature_preactivation,
                                                   projected.k_feature_preactivation))
            assert all(torch.isfinite(g).all() for g in gradients)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("log_mode", [None, "1+elu"])
@torch.no_grad()
def test_decode_normalization_preserves_generic_module_fallback(log_mode):
    from fla.modules.layernorm import grouped_norms as norms
    from fla.modules.activations import LOG_ACT2FN

    inputs = tuple(torch.randn(2, 1, 2, 16, device="cuda", dtype=torch.bfloat16) for _ in range(4))
    # Non-normalization modules have no weight, bias, or epsilon attributes.
    outputs = norms(inputs, tuple(torch.nn.Identity() for _ in inputs), log_mode=log_mode)
    if log_mode is not None:
        outputs, logs = outputs
        for actual, value in zip(logs, inputs[:2]):
            torch.testing.assert_close(actual, LOG_ACT2FN[log_mode](value), rtol=0, atol=0)
    assert all(actual is expected for actual, expected in zip(outputs, inputs))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("length", [1, 7])
@pytest.mark.parametrize("training", [False, True])
def test_output_normalization_preserves_hook_effects_and_gradients(length, training):
    from fla.modules.fused_norm_gate import FusedRMSNormGated
    from fla.modules.fused_norm_gate import rms_norm_with_projected_gate

    norm = FusedRMSNormGated(16).cuda().to(torch.float32 if training else torch.bfloat16).train(training)
    output = torch.randn(2, length, 2, 16, device="cuda", dtype=torch.bfloat16,
                         requires_grad=training)
    # Match the noncontiguous gate view produced by packed projections.
    packed = torch.randn(2, length, 96, device="cuda", dtype=torch.bfloat16,
                         requires_grad=training)
    gate = packed[..., :32].unflatten(-1, (2, 16))
    calls = []

    def before(module, args):
        calls.append("before")
        return args[0] * 0.5, args[1]

    def after(module, args, result):
        calls.append("after")
        return result * 2

    norm.register_forward_pre_hook(before)
    norm.register_forward_hook(after)
    with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
        expected = norm(output, gate)
        calls.clear()
        actual = rms_norm_with_projected_gate(norm, output, gate)
        assert isinstance(actual, torch.Tensor)
        assert calls == ["before", "after"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if training:
            inputs = (output, packed, norm.weight)
            expected_grads = torch.autograd.grad(expected.sum(), inputs)
            actual_grads = torch.autograd.grad(actual.sum(), inputs)
            for actual_grad, expected_grad in zip(actual_grads, expected_grads):
                torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def layer_and_projection(mode):
    layer = _tiny_layer(
        hidden_size=64, head_qk_dim=16, head_v_dim=16, qk_norm=False,
        decay_type="Mamba2" if mode == "mamba" else "default",
    ).cuda().to(torch.float32 if mode == "fp32" else torch.bfloat16)
    layer.train(mode == "training")
    x = torch.randn(2, 7 if mode == "prefill" else 1, 64, device="cuda", dtype=layer.input_proj.q_proj.weight.dtype)
    return layer, x, project_ark(layer, x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("stats_enabled", [False, True])
@pytest.mark.parametrize("route_shift", [0., .5])
@pytest.mark.parametrize("mode", [
    "prefill", "training", "grad", "fp32", "mamba", "unsupported_sm",
    "negative_normalizer", "fused",
])
def test_decay_routing_config_and_cache_fusion_eligibility(mode, stats_enabled, monkeypatch, precision_policy, route_shift):
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Hopper fused dispatch contract")
    with torch.set_grad_enabled(mode == "grad"):
        layer, x, projected = layer_and_projection(mode)
        layer.set_metrics_enabled(router_stats=stats_enabled)
        if mode == "unsupported_sm":
            monkeypatch.setattr("fla.utils._is_hopper_device", lambda *args: False)
        if mode == "negative_normalizer":
            layer.gate_logit_normalizer = -16.0
        assert can_fuse_decode_postprocessing(layer, x) == (mode in ("fused", "prefill"))
        logf = log_decay(projected.decay_logits, layer.gate_logit_normalizer,
                         decay_type=layer.decay_type, a_log=layer.A_log, dt_bias=layer.dt_bias,
                         is_decode=mode != "prefill")
        logits = projected.router_logits + route_shift
        _, soft, linear_mask = routing_masks_from_logits(
            logits, layer.router_threshold, layer.num_state_heads, return_scores=False)
        expected_mask = logits.double() > logit_threshold(layer.router_threshold)
        assert torch.equal(soft, expected_mask)
        assert torch.equal(linear_mask, (~expected_mask).unsqueeze(-1))
        raw = projected.decay_logits
        if mode == "mamba":
            expected = -layer.A_log.double().exp() * F.softplus(raw.double() + layer.dt_bias.double())
            baseline = -layer.A_log.float().exp() * F.softplus(raw.float() + layer.dt_bias)
        else:
            expected = F.logsigmoid(raw.double())
            baseline = F.logsigmoid(raw.float())
        precision_policy.assert_close(
            logf.double(), expected / layer.gate_logit_normalizer,
            baseline=(baseline / layer.gate_logit_normalizer).double(), kind="forward",
        )
        assert layer.router_stats.step.item() == 0
        if mode == "grad":
            gradient, = torch.autograd.grad(logf.sum(), raw)
            assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0

@pytest.mark.parametrize("is_decode", (False, True), ids=("prefill", "decode"))
@pytest.mark.parametrize("feature_map", ("relu", "1+elu", "exp"))
@pytest.mark.usefixtures("ark_cuda_defaults")
def test_projection_prepares_algorithm_feature_representation(
    feature_map,
    is_decode,
):
    layer = _tiny_layer(
        feature_map=feature_map,
    ).eval()

    x = torch.randn(1, 2, layer.hidden_size)
    projected = project_ark(layer, x)
    _, soft, linear_mask = routing_masks_from_logits(
        projected.router_logits, layer.router_threshold, layer.num_state_heads, return_scores=False)
    features = _prepare_features(
        projected, normalize_ark(layer, projected, is_decode=is_decode),
        log_decay(projected.decay_logits, layer.gate_logit_normalizer,
                  decay_type=layer.decay_type, a_log=layer.A_log, dt_bias=layer.dt_bias, is_decode=is_decode),
        projected.router_logits, soft, linear_mask,
    )

    assert features.q_feature_preactivation.shape[:3] == (1, 2, layer.num_heads)
    assert features.k_feature_preactivation.shape[:3] == (
        1,
        2,
        layer.num_state_heads,
    )
    transform = layer.log_feature_fn
    torch.testing.assert_close(features.recurrent_features[0], transform(features.q_feature_preactivation), rtol=0, atol=0)
    torch.testing.assert_close(features.recurrent_features[1], transform(features.k_feature_preactivation), rtol=0, atol=0)


def test_qk_norms_are_separate_across_attention_paths():
    layer = _tiny_layer(qk_norm=True)

    assert layer.q_norm_lin is not layer.q_norm_attn
    assert layer.k_norm_lin is not layer.k_norm_attn


@pytest.mark.parametrize("training, retain", [(True, False), (False, True), (False, False)])
@pytest.mark.usefixtures("ark_cuda_defaults")
def test_log_feature_preparation_retains_required_preactivations(training, retain, precision_policy):
    layer = _tiny_layer(qk_norm=True, feature_map="1+elu")
    layer.train(training)
    x = torch.randn(1, 64, layer.hidden_size)
    # Inference can omit the linear normalization outputs, but auxiliary loss
    # and requested attention diagnostics must still receive preactivations.
    with torch.no_grad():
        projected = project_ark(layer, x)
        _, soft, linear_mask = routing_masks_from_logits(
            projected.router_logits, layer.router_threshold, layer.num_state_heads, return_scores=False)
        features = _prepare_features(
            projected, normalize_ark(layer, projected, is_decode=False, retain_preactivations=retain),
            log_decay(projected.decay_logits, layer.gate_logit_normalizer,
                      decay_type=layer.decay_type, a_log=layer.A_log, dt_bias=layer.dt_bias, is_decode=False),
            projected.router_logits, soft, linear_mask,
        )
        expected_q = layer.q_norm_lin(layer.input_proj.q_proj(x).unflatten(-1, (4, 4)))
        expected_k = layer.k_norm_lin(layer.input_proj.k_proj(x).unflatten(-1, (2, 4)))
        for got, expected in zip(features.recurrent_features, (expected_q, expected_k)):
            precision_policy.assert_close(got, layer.log_feature_fn(expected), kind="log")
        torch.testing.assert_close(features.recurrent_features[0], layer.log_feature_fn(expected_q))
        torch.testing.assert_close(features.recurrent_features[1], layer.log_feature_fn(expected_k))
        if training or retain:
            precision_policy.assert_close(features.q_feature_preactivation, expected_q, kind="state")
            precision_policy.assert_close(features.k_feature_preactivation, expected_k, kind="state")
            torch.testing.assert_close(features.q_feature_preactivation, expected_q)
            torch.testing.assert_close(features.k_feature_preactivation, expected_k)
        else:
            assert features.q_feature_preactivation is None
            assert features.k_feature_preactivation is None


@pytest.mark.parametrize("output_fp32", [False, True])
@pytest.mark.parametrize("trainable", ["both", "input", "weight"])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_amp_projection_gradient_precision(output_fp32, trainable, strided, precision_policy, prepared, *, shape=(2, 17, 64, 96)):
    torch.manual_seed(808)
    batch, tokens, width, outputs = shape
    layer = torch.nn.Linear(width, outputs, bias=False).cuda().float().train()
    layer.weight.requires_grad_(trainable != "input")
    x = torch.randn(batch, tokens, width * (2 if strided else 1), device="cuda")
    if strided:
        x = x[..., ::2]
    x.requires_grad_(trainable != "weight")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prepared_input = x.bfloat16() if prepared else None
        actual = project_linear(layer, x, output_fp32=output_fp32, prepared_input=prepared_input)
        baseline = layer(x)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        replay = project_linear(layer, x, output_fp32=output_fp32)
    assert torch.equal(actual, replay)
    assert actual.dtype == (torch.float32 if output_fp32 else torch.bfloat16)
    xr = x.detach().double().requires_grad_(x.requires_grad)
    wr = layer.weight.detach().double().requires_grad_(layer.weight.requires_grad)
    expected = torch.nn.functional.linear(xr, wr)
    go = torch.randn_like(actual)
    leaves = tuple(t for t in (x, layer.weight) if t.requires_grad)
    refs = tuple(t for t in (xr, wr) if t.requires_grad)
    gradients = torch.autograd.grad(actual, leaves, go, retain_graph=True)
    repeated = torch.autograd.grad(actual, leaves, go)
    baseline_gradients = torch.autograd.grad(baseline, leaves, go.to(baseline.dtype))
    expected_gradients = torch.autograd.grad(expected, refs, go.double())
    precision_policy.assert_close(actual.double(), expected, baseline=baseline.double(), kind="forward")
    for got, again, want, base in zip(gradients, repeated, expected_gradients, baseline_gradients):
        assert got.dtype == torch.float32
        assert torch.equal(got, again)
        precision_policy.assert_close(got.double(), want, baseline=base.double(), kind="backward")


@pytest.mark.parametrize("output_fp32", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_amp_projection_mixed_second_derivative(output_fp32, prepared, precision_policy):
    torch.manual_seed(809)
    layer = torch.nn.Linear(32, 48, bias=False).cuda().float().train()
    x = torch.randn(2, 17, 32, device="cuda", requires_grad=True)
    vx, vw = torch.randn_like(x), torch.randn_like(layer.weight)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prepared_input = x.bfloat16() if prepared else None
        out = project_linear(layer, x, output_fp32=output_fp32, prepared_input=prepared_input)
        baseline = layer(x)
    go = torch.randn_like(out)
    def second(y, cotangent):
        first = torch.autograd.grad(y, (x, layer.weight), cotangent, create_graph=True)
        return torch.autograd.grad(first, (x, layer.weight), (vx, vw))
    actual, base = second(out, go), second(baseline, go.to(baseline.dtype))
    # Independent mixed Hessian of <G, X W^T>: H_x = G V_w,
    # H_w = G^T V_x, using FP64 contractions only in this reference.
    expected = (
        go.double() @ vw.double(),
        go.reshape(-1, 48).double().t() @ vx.reshape(-1, 32).double(),
    )
    for got, want, low in zip(actual, expected, base):
        precision_policy.assert_close(got.double(), want, baseline=low.double(), kind="backward")


@pytest.mark.parametrize("output_fp32", [False, True])
def test_amp_projection_graph_updates_inputs_and_weights(output_fp32, precision_policy):
    # Create leaves, warm up, capture and consume gradients on one stream.
    # Mixing their creation stream with capture requires forbidden legacy-stream
    # synchronization under compute-sanitizer.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.manual_seed(810)
        layer = torch.nn.Linear(64, 96, bias=False).cuda().float().train()
        x = torch.randn(2, 17, 64, device="cuda", requires_grad=True)
        go = torch.randn(2, 17, 96, device="cuda",
                         dtype=torch.float32 if output_fp32 else torch.bfloat16)
        def step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = project_linear(layer, x, output_fp32=output_fp32)
            return (out, *torch.autograd.grad(out, (x, layer.weight), go))
        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = step()
        for scale in (0.75, -0.5):
            with torch.no_grad():
                x.copy_(torch.randn_like(x))
                layer.weight.mul_(scale)
                go.copy_(torch.randn_like(go))
            graph.replay()
            eager = step()
            for got, want in zip(captured, eager):
                torch.testing.assert_close(got.double(), want.double(), rtol=0, atol=0)
                assert torch.equal(got, want)
    torch.cuda.current_stream().wait_stream(stream)


def test_amp_projection_finite_large_cotangent(precision_policy):
    layer = torch.nn.Linear(64, 32, bias=False).cuda().float().train()
    with torch.no_grad():
        layer.weight.fill_(2.0 ** -80)
    x = torch.full((1, 1, 64), 2.0 ** -80, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = project_linear(layer, x, output_fp32=True)
    go = torch.full_like(out, torch.finfo(torch.float32).max)
    actual = torch.autograd.grad(out, (x, layer.weight), go)
    # The FP32 eager baseline keeps the finite cotangent; rounding it to BF16
    # would overflow even though these products and gradients are finite.
    baseline = torch.autograd.grad(layer(x), (x, layer.weight), go)
    xr = x.detach().double().requires_grad_()
    wr = layer.weight.detach().double().requires_grad_()
    expected = torch.autograd.grad(torch.nn.functional.linear(xr, wr), (xr, wr), go.double())
    for got, want, base in zip(actual, expected, baseline):
        assert torch.isfinite(got).all()
        precision_policy.assert_close(got.double(), want, baseline=base.double(), kind="backward")


@pytest.mark.parametrize("tokens", [511, 512, 513, 1024, 2047, 2048, 2049, 4096])
def test_amp_projection_production_shapes(tokens, precision_policy):
    test_amp_projection_gradient_precision(
        True, "both", False, precision_policy, False, shape=(1, tokens, 2560, 2560),
    )


@pytest.mark.parametrize("width", [2049, 2113])
def test_amp_projection_prepared_partial_tiles(width, precision_policy):
    # Exercise all three partial dimensions in the prepared long-product path,
    # including a final one-row tile for the transposed weight gradient.
    test_amp_projection_gradient_precision(
        True, "both", False, precision_policy, False, shape=(1, width, width, width),
    )


def _qkv_test_owner():
    from types import SimpleNamespace
    return SimpleNamespace(**{
        name: torch.nn.Linear(32, width, bias=False).cuda().float().train()
        for name, width in zip(("q_proj", "k_proj", "v_proj"), (48, 24, 24))
    })


@pytest.mark.parametrize("count,used", [
    *((3, used) for used in [(0,), (1,), (2,), (0, 2), (0, 1, 2)]),
    *((2, used) for used in [(0,), (1,), (0, 1)]),
])
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("trainable", ["all", "input", "weights", "mixed"])
def test_qkv_shared_input_gradient(count, used, prepared, trainable, precision_policy):
    torch.manual_seed(815)
    owner = _qkv_test_owner()
    modules = (owner.q_proj, owner.k_proj, owner.v_proj)[:count]
    for index, module in enumerate(modules):
        module.weight.requires_grad_(trainable != "input" and not (trainable == "mixed" and index == 1))
    x = torch.randn(2, 17, 32, device="cuda", requires_grad=trainable != "weights")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = project_linear(
            modules, x, prepared_input=x.bfloat16() if prepared else None)
        baseline = tuple(module(x) for module in modules)
    for got, expected in zip(actual, baseline):
        assert torch.equal(got, expected)
    leaves = (x, *(module.weight for module in modules))
    refs = tuple(t.detach().double().requires_grad_(t.requires_grad) for t in leaves)
    expected = tuple(torch.nn.functional.linear(refs[0], weight) for weight in refs[1:])
    selected_leaves = tuple(t for t in leaves if t.requires_grad)
    selected_refs = tuple(t for t in refs if t.requires_grad)
    go = tuple(torch.randn_like(actual[index]) for index in used)
    gradients = torch.autograd.grad(tuple(actual[i] for i in used), selected_leaves, go,
                                    allow_unused=True, retain_graph=True)
    repeated = torch.autograd.grad(tuple(actual[i] for i in used), selected_leaves, go, allow_unused=True)
    low = torch.autograd.grad(tuple(baseline[i] for i in used), selected_leaves, go, allow_unused=True)
    reference = torch.autograd.grad(tuple(expected[i] for i in used), selected_refs,
                                   tuple(g.double() for g in go), allow_unused=True)
    for got, again, want, base in zip(gradients, repeated, reference, low):
        assert (got is None) == (want is None)
        if got is not None:
            assert got.dtype == torch.float32
            assert torch.equal(got, again)
            precision_policy.assert_close(got.double(), want, baseline=base.double(), kind="backward")


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("prepared", [False, True])
def test_qkv_shared_input_mixed_second_derivative(count, prepared, precision_policy):
    torch.manual_seed(816)
    owner = _qkv_test_owner()
    modules = (owner.q_proj, owner.k_proj, owner.v_proj)[:count]
    x = torch.randn(2, 17, 32, device="cuda", requires_grad=True)
    leaves = (x, *(module.weight for module in modules))
    vectors = tuple(torch.randn_like(t) for t in leaves)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = project_linear(
            modules, x, prepared_input=x.bfloat16() if prepared else None)
        baseline = tuple(module(x) for module in modules)
    go = tuple(torch.randn_like(y) for y in output)
    def second(outputs):
        first = torch.autograd.grad(outputs, leaves, go, create_graph=True)
        return torch.autograd.grad(first, leaves, vectors)
    actual, low = second(output), second(baseline)
    expected_x = sum(g.double() @ vector.double() for g, vector in zip(go, vectors[1:]))
    expected_weights = tuple(
        g.reshape(-1, g.shape[-1]).double().t() @ vectors[0].reshape(-1, 32).double()
        for g in go
    )
    for got, want, base in zip(actual, (expected_x, *expected_weights), low):
        precision_policy.assert_close(got.double(), want, baseline=base.double(), kind="backward")


def test_qkv_graph_replay_updates_inputs_and_weights(precision_policy):
    torch.manual_seed(817)
    owner = _qkv_test_owner()
    modules = (owner.q_proj, owner.k_proj, owner.v_proj)
    x = torch.randn(2, 17, 32, device="cuda", requires_grad=True)
    leaves = (x, *(module.weight for module in modules))
    go = tuple(torch.randn(2, 17, module.out_features, device="cuda", dtype=torch.bfloat16)
               for module in modules)
    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = project_linear(modules, x, prepared_input=x.bfloat16())
        return outputs, torch.autograd.grad(outputs, leaves, go)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured_outputs, captured_grads = step()
    for _ in range(3):
        with torch.no_grad():
            for leaf in leaves:
                leaf.copy_(torch.randn_like(leaf))
        graph.replay()
        eager_outputs, eager_grads = step()
        for got, want in zip((*captured_outputs, *captured_grads), (*eager_outputs, *eager_grads)):
            torch.testing.assert_close(got.double(), want.double(), rtol=0, atol=0)
            assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("name", ["q_norm_lin", "k_norm_lin", "q_norm_attn", "k_norm_attn"])
@torch.inference_mode()
def test_ark_qk_normalization_forward_hook(name):
    torch.manual_seed(923)
    layer = _layer(qk_norm=True, feature_map="1+elu").eval()
    x = torch.randn(1, 64, 64, device="cuda", dtype=torch.bfloat16)
    module = getattr(layer, name)
    calls = []

    def zero_output(mod, args, output):
        calls.append(mod)
        return torch.zeros_like(output)

    handle = module.register_forward_hook(zero_output)
    try:
        actual = layer(x)[0]
    finally:
        handle.remove()
    assert calls == [module]
    module.weight.zero_()
    if module.bias is not None:
        module.bias.zero_()
    torch.testing.assert_close(actual, layer(x)[0], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("name", ["q_norm_lin", "k_norm_lin", "q_norm_attn", "k_norm_attn"])
@pytest.mark.parametrize("kind", ["pre", "global", "backward", "backward_pre", "override"])
def test_ark_qk_module_contract(name, kind, monkeypatch):
    layer = _layer(qk_norm=True, feature_map="1+elu")
    module = getattr(layer, name)
    x = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
    projected = project_ark(layer, x)
    inputs = (projected.q_feature_preactivation, projected.k_feature_preactivation,
              projected.q, projected.k)
    index = ("q_norm_lin", "k_norm_lin", "q_norm_attn", "k_norm_attn").index(name)
    calls = []

    def zero(tensor):
        calls.append(name)
        return torch.zeros_like(tensor)

    handle = None
    if kind == "pre":
        handle = module.register_forward_pre_hook(lambda m, args: (zero(args[0]),))
    elif kind == "global":
        handle = torch.nn.modules.module.register_module_forward_hook(
            lambda m, args, out: zero(out) if m is module else None
        )
    elif kind == "backward":
        handle = module.register_full_backward_hook(lambda m, gi, go: (zero(gi[0]),))
    elif kind == "backward_pre":
        handle = module.register_full_backward_pre_hook(lambda m, go: (zero(go[0]),))
    else:
        monkeypatch.setattr(module, "forward", zero)
    try:
        features = normalize_ark(layer, projected, is_decode=False)
        result = (*features.recurrent_features, features.q, features.k)[index]
        if kind.startswith("backward"):
            result, = torch.autograd.grad(result.sum(), inputs[index])
    finally:
        if handle is not None:
            handle.remove()
    assert calls == [name]
    torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)


def test_ark_qk_replaced_modules_and_global_pre_hook():
    layer = _tiny_layer(qk_norm=True, feature_map="exp")
    names = ("q_norm_lin", "k_norm_lin", "q_norm_attn", "k_norm_attn")
    for name in names:
        setattr(layer, name, torch.nn.Identity())
    x = torch.ones(1, 2, 4, 4)
    k = x[:, :, :2]
    projected = projections.ArkProjectionOutputs(x, k, k, x, k, k, k, None)
    calls = []

    def replace_input(module, args):
        calls.append(module)
        return (args[0] * 2,)

    handle = torch.nn.modules.module.register_module_forward_pre_hook(replace_input)
    try:
        features = normalize_ark(layer, projected, is_decode=False)
    finally:
        handle.remove()
    assert calls == [getattr(layer, name) for name in names]
    for output, source in zip((*features.recurrent_features, features.q, features.k), (x, k, x, k)):
        torch.testing.assert_close(output, source * 2, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("norm", ["rmsnorm", "layernorm"])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_ark_passive_qk_hook_preserves_normalization(norm, decode, dtype):
    torch.manual_seed(23)
    layer = _layer(qk_norm=True, feature_map="1+elu", qk_norm_type=norm).eval().to(dtype)
    x = torch.randn(2, 1 if decode else 512, 64, device="cuda", dtype=dtype)
    projected = project_ark(layer, x)
    if dtype == torch.float32:
        projected.q_feature_preactivation[..., ::2] = 1e20

    def run():
        features = normalize_ark(layer, projected, is_decode=decode, retain_preactivations=True)
        return (features.q, features.k, *features.recurrent_features,
                features.q_feature_preactivation, features.k_feature_preactivation)

    expected = run()
    calls = []
    with layer.q_norm_lin.register_forward_hook(lambda m, args, y: calls.append(y)):
        actual = run()
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], expected[4], atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
