"""Ark decay routing coverage."""

import math

import pytest
import torch
import torch.nn.functional as F

from fla.models.ark.ark_aux_loss import AuxLoss
from fla.ops.ark.routing import RouterStats
from fla.ops.utils.decay import scaled_log_sigmoid
from fla.ops.utils.decay import log_decay
from fla.ops.ark.routing import logit_threshold, routing_masks_from_logits

def _check_decay(actual, x, divisor, precision_policy):
    expected = F.logsigmoid(x.double()) / divisor
    baseline = F.logsigmoid(x.float()) / divisor
    finite = torch.isfinite(expected)
    assert torch.equal(torch.isfinite(actual), finite)
    if finite.any():
        precision_policy.assert_close(actual[finite].double(), expected[finite],
                                      baseline=baseline[finite], kind="forward")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decay_prefix_extremes_preserve_outputs(dtype):
    from fla.ops.utils.decay import log_decay_prefix
    from fla.ops.utils.cumsum import chunk_global_cumsum_autograd
    values = torch.tensor([100., 90., 80., -100., 0., -torch.inf, torch.inf],
                          device="cuda", dtype=dtype)
    raw = values.repeat(77).reshape(1, -1, 1)
    expected = scaled_log_sigmoid(raw, 4.)
    decay, prefix = log_decay_prefix(raw, 4.)
    torch.testing.assert_close(decay, expected, rtol=0, atol=0)
    torch.testing.assert_close(prefix, chunk_global_cumsum_autograd(expected), rtol=0, atol=0)

# Fused default-decay gradients keep the existing precision policies.

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("threshold", [0., .5, .7, 1.])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_logit_masks_and_optional_scores(threshold, dtype, precision_policy):
    boundary = logit_threshold(threshold)
    center = 0. if not math.isfinite(boundary) else boundary
    x = torch.tensor([center-.01, center, center+.01, -.001, .001, -100., 100., 0.], device="cuda", dtype=dtype).reshape(2,1,4)
    expected = x.double() > boundary
    scores, mask, linear = routing_masks_from_logits(x, threshold, 8, return_scores=False)
    assert scores is None
    assert torch.equal(mask, expected)
    assert torch.equal(linear, (~expected).repeat_interleave(2,-1).unsqueeze(-1))
    gate = log_decay(torch.zeros(2,1,8,device="cuda",dtype=dtype), 4., is_decode=True)
    _, dm, dl = routing_masks_from_logits(x, threshold, 8, return_scores=False)
    assert torch.equal(dm, expected) and torch.equal(dl, linear)
    scores, _, _ = routing_masks_from_logits(x, threshold, 8)
    assert scores.dtype == torch.float32
    precision_policy.assert_close(scores.double(), x.double().sigmoid(), baseline=x.float().sigmoid().double(), kind="forward")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_disabled_statistics_do_not_compute_probabilities(monkeypatch):
    stats = RouterStats(4, enabled=False).cuda()
    def unexpected(*args, **kwargs):
        raise AssertionError("disabled statistics must not compute sigmoid")
    monkeypatch.setattr(torch, "sigmoid", unexpected)
    stats.update_from_logits(torch.zeros(1,1,4,device="cuda"), torch.zeros(1,1,4,device="cuda",dtype=torch.bool))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("threshold", [0., .5, .7, 1.])
def test_aux_logit_budget_matches_routes(threshold, precision_policy):
    torch.manual_seed(742)
    z = torch.tensor([-.001, .001, 0., -4., 4., .84375, .84765625, .8515625],device="cuda",dtype=torch.bfloat16).reshape(1,8,1).requires_grad_()
    q = torch.randn(1,8,2,16,device="cuda",dtype=torch.bfloat16)
    k = torch.randn(1,8,1,16,device="cuda",dtype=torch.bfloat16)
    f = torch.zeros(1,8,2,device="cuda")
    aux = AuxLoss(detach_inputs_for_aux_loss=True,num_aux_queries=2,feature_map="relu",router_threshold=threshold).cuda()
    out = aux(q=q,k=k,q_feature=q.relu(),k_feature=k.relu(),logf_cumsum=f,router_logits=z,linear_scale=.25,idx_override=torch.tensor([[0,7]],device="cuda"))
    _, mask, _ = routing_masks_from_logits(z,threshold,2,return_scores=False)
    assert torch.equal(out["linear_sum"], (~mask).sum((1,2)).float())
    grad = torch.autograd.grad(out["linear_sum"].sum(), z)[0]
    oracle = -z.double().sigmoid() * (-z.double()).sigmoid()
    baseline = (-z.float().sigmoid() * (-z.float()).sigmoid()).to(z.dtype)
    precision_policy.assert_close(grad.double(),oracle,baseline=baseline.double(),kind="backward")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("stats_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_enabled_statistics_use_masks_and_fp32_probabilities(precision_policy, stats_dtype):
    z = torch.tensor([-.001, .001, -1., 1.], device="cuda", dtype=torch.bfloat16).reshape(1,1,4)
    _, mask, _ = routing_masks_from_logits(z, .5, 4, return_scores=False)
    # Converting the complete model also converts its floating-point buffers.
    stats = RouterStats(4).cuda().to(stats_dtype)
    stats.update_from_logits(z, mask)
    assert torch.equal(stats.head_linear_frac, (~mask).float().mean((0,1)))
    assert stats.stats[0] == (~mask).float().mean()
    precision_policy.assert_close(stats.stats[1].double(), (-z.double()).sigmoid().mean(), baseline=(-z.float()).sigmoid().mean().to(stats_dtype).double(), kind="forward")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("feature_map", ["relu", "1+elu", "exp"])
def test_bf16_model_prefill_and_cached_decode_do_not_materialize_scores(feature_map, monkeypatch):
    from tests.models.ark_test_helpers import _small_config
    from fla.models.ark.modeling_ark import ArkForCausalLM
    config = _small_config(feature_map)
    config.eos_token_id = None
    config.pad_token_id = 0
    model = ArkForCausalLM(config).cuda().bfloat16().eval()
    attn = model.model.layers[0].attn
    from fla.ops.ark import attention as attention_module
    original = attention_module._prepare_features
    captured = []
    def observe(*args, **kwargs):
        features = original(*args, **kwargs)
        captured.append(features)
        return features
    monkeypatch.setattr(attention_module, "_prepare_features", observe)
    with torch.inference_mode():
        output = model.generate(input_ids=torch.ones(1,8,device="cuda",dtype=torch.long), max_new_tokens=2, do_sample=False, use_cache=True)
    captured = captured[::config.num_hidden_layers]
    assert output.shape == (1,10) and len(captured) == 2
    for features in captured:
        assert not hasattr(features, "router_scores")
        expected = features.router_logits.float() > logit_threshold(attn.router_threshold)
        assert torch.equal(features.is_softmax, expected)
        assert torch.equal(features.is_linear, (~expected).unsqueeze(-1))


@pytest.mark.parametrize('shape',[(1,),(33,),(8,1,4),(65,1,4),(0,)])
@pytest.mark.parametrize('div',[1.,4.,16.])
def test_scaled_log_sigmoid_matches_native_reference(shape,div,precision_policy):
    x=(torch.randn(shape,device='cuda')*30).bfloat16()
    with torch.no_grad():a=scaled_log_sigmoid(x,div,is_decode=True)
    ref=F.logsigmoid(x.double())/div
    _check_decay(a, x, div, precision_policy)
    if x.numel():
        # Preserve the earlier joint limits in addition to the CLI budget.
        from tests.modules.decode_test_utils import policy_check
        policy_check(a, ref, F.logsigmoid(x.float()) / div)
    assert a.shape==x.shape and a.dtype==torch.float32


def test_scaled_log_sigmoid_preserves_nonfinite_behavior(precision_policy):
    x=torch.tensor([float('-inf'),float('inf'),float('nan'),-100,0,100],device='cuda',dtype=torch.bfloat16)
    a=scaled_log_sigmoid(x,4,is_decode=True);b=F.logsigmoid(x.float())/4
    _check_decay(a, x, 4, precision_policy)
    torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7,equal_nan=True)


@pytest.mark.parametrize('batch',[0,1,8,16,65])
@pytest.mark.parametrize('hs,hk',[(4,4),(8,4)])
@pytest.mark.parametrize('threshold',[0.,.5,.7,1.])
@torch.inference_mode()
def test_decode_decay_and_routing_match_references(batch,hs,hk,threshold,precision_policy):
    torch.manual_seed(123)
    raw=(torch.randn(batch,1,hs*2,device='cuda')*30).bfloat16()[...,::2]
    router=(torch.randn(batch,1,hk*2,device='cuda')*5).bfloat16()[...,::2]
    gate = log_decay(raw, 4., is_decode=True)
    _, sm, linear = routing_masks_from_logits(router, threshold, hs, return_scores=False)
    mask=router.float()>logit_threshold(threshold)
    torch.testing.assert_close(sm,mask,rtol=0,atol=0)
    torch.testing.assert_close(linear,(~mask).repeat_interleave(hs//hk,-1).unsqueeze(-1),rtol=0,atol=0)
    torch.testing.assert_close(gate,torch.nn.functional.logsigmoid(raw.float())/4,rtol=1e-6,atol=1e-7)
    _check_decay(gate, raw, 4, precision_policy)
    if raw.numel():
        ref=torch.nn.functional.logsigmoid(raw.double())/4
        counterpart=torch.nn.functional.logsigmoid(raw.float())/4
        assert (gate.double()-ref).abs().max()<=2*(counterpart.double()-ref).abs().max()+1e-7


@torch.inference_mode()
def test_decode_decay_and_routing_preserve_nonfinite_and_threshold_rounding(precision_policy):
    x=torch.tensor([-float('inf'),float('inf'),float('nan'),0.],device='cuda',dtype=torch.bfloat16).view(1,1,4)
    gate = log_decay(x, 4., is_decode=True)
    _, sm, linear = routing_masks_from_logits(x, .7, 4, return_scores=False)
    _check_decay(gate, x, 4, precision_policy)
    torch.testing.assert_close(gate,torch.nn.functional.logsigmoid(x.float())/4,rtol=1e-6,atol=1e-7,equal_nan=True)
    torch.testing.assert_close(sm,torch.sigmoid(x)>.7,rtol=0,atol=0)
    torch.testing.assert_close(linear,(~sm).unsqueeze(-1),rtol=0,atol=0)


@pytest.mark.parametrize('div',[1.,4.,16.])
@pytest.mark.parametrize('clamp',[None,-5.,-.125,0.])
@pytest.mark.parametrize('is_decode', [False, True])
@torch.inference_mode()
def test_gla_gate_rounding_and_subnormals(div,clamp,is_decode):
    from fla.ops.utils.decay import scaled_log_sigmoid
    x=torch.cat([torch.linspace(-120,120,4097,device='cuda'),torch.tensor([float('nan'),float('inf'),-float('inf')],device='cuda') ]).bfloat16().view(1, 1, -1)
    actual=scaled_log_sigmoid(x,div,is_decode=is_decode,storage_rounding=True,clamp_min=clamp)
    expected=torch.nn.functional.logsigmoid(x)/div
    if clamp is not None:expected=expected.clamp_min(clamp)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('div',[1.,4.,16.])
@pytest.mark.parametrize('strided',[False,True])
def test_decay_gradients_match_oracle_at_extremes_across_execution_modes(dtype,div,strided, precision_policy, ark_execution):
    values=[-float('inf'),-1000.,-100.,-20.,-1.,0.,1.,20.,80.,100.,1000.,float('inf')]
    x=torch.tensor(values,device='cuda',dtype=dtype).repeat(2).requires_grad_()
    if strided:x=x[::2]
    grad=torch.linspace(-1.,1.,x.numel(),device='cuda')
    if strided:grad=torch.stack((grad,grad),dim=-1)[:,0]
    run = ark_execution.operator(lambda x: scaled_log_sigmoid(x, div), (x,))
    y=run(x);dx,=torch.autograd.grad(y,x,grad)
    ref=(grad.double()/div)*torch.sigmoid(-x.double())
    baseline=((grad/div)*torch.sigmoid(-x.float())).to(dtype)
    precision_policy.assert_close(dx.double(),ref,baseline=baseline.double(),kind='backward')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
def test_decay_empty_and_reuse(dtype):
    for n in (0,1,17,257):
        x=torch.randn(n,device='cuda',dtype=dtype,requires_grad=True)
        for _ in range(2):
            dx,=torch.autograd.grad(scaled_log_sigmoid(x,4),x,torch.ones_like(x,dtype=torch.float32))
            assert dx.shape==x.shape and torch.isfinite(dx).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_decay_double_backward(precision_policy):
    x=torch.randn(33,device='cuda',requires_grad=True)
    first,=torch.autograd.grad(scaled_log_sigmoid(x,4).sum(),x,create_graph=True)
    second,=torch.autograd.grad(first.sum(),x)
    s=torch.sigmoid(-x)
    ref = (-x.double()).sigmoid()
    precision_policy.assert_close(second.double(), -ref * (1 - ref) / 4, baseline=-s*(1-s)/4, kind="backward")
    torch.testing.assert_close(second,-s*(1-s)/4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('inference',[False,True])
def test_one_token_prefill_does_not_select_decode_decay(monkeypatch,inference):
    import importlib
    def forbidden(*args,**kwargs):
        raise AssertionError('prefill dispatched the decode-only decay kernel')
    monkeypatch.setattr(importlib.import_module('fla.ops.utils.decay'), '_decode_logsigmoid', forbidden)
    context=torch.inference_mode() if inference else torch.enable_grad()
    with context:
        raw=torch.randn(2,1,4,device='cuda',dtype=torch.bfloat16,requires_grad=not inference)
        actual=log_decay(raw,4.,is_decode=False)
        torch.testing.assert_close(actual,scaled_log_sigmoid(raw,4.),rtol=0,atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("t", [1, 17, 64])
def test_decay_and_routing_projection_forward_and_gradients_match_oracle_across_execution_modes(dtype, t, precision_policy, ark_execution):
    torch.manual_seed(4)
    x = torch.randn(2, t, 4, device="cuda", dtype=dtype, requires_grad=True)
    for name in ["routing_masks_from_logits", "decay"]:
        if name == "routing_masks_from_logits":
            run = ark_execution.operator(lambda x: routing_masks_from_logits(x, 0.7, 8), (x,))
            actual, m, linear = run(x)
            base = x.sigmoid()
            oracle = x.double().sigmoid()
            assert torch.equal(m, x.double() > __import__("math").log(0.7 / 0.3))
            assert torch.equal(linear, (~m).repeat_interleave(2, -1).unsqueeze(-1))
        else:
            run = ark_execution.operator(lambda x: scaled_log_sigmoid(x, 4), (x,))
            actual = run(x)
            base = torch.nn.functional.logsigmoid(x.float()) / 4
            oracle = torch.nn.functional.logsigmoid(x.double()) / 4
        g = torch.randn_like(actual)
        ag = torch.autograd.grad(actual, x, g, retain_graph=True)[0]
        bg = torch.autograd.grad(base, x, g, retain_graph=True)[0]
        z = x.detach().double().requires_grad_()
        o = z.sigmoid() if name == "routing_masks_from_logits" else torch.nn.functional.logsigmoid(z) / 4
        og = torch.autograd.grad(o, z, g.double())[0]
        p = precision_policy
        p.assert_close(
            actual.double(), oracle.double(), baseline=base.double(), kind="forward"
        )
        p.assert_close(ag.double(), og, baseline=bg.double(), kind="backward")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_decay_and_routing_projection_preserves_extremes_and_strides(dtype, precision_policy):
    raw = torch.tensor(
        [
            -float("inf"),
            -10000.0,
            -100.0,
            -20.0,
            0.0,
            20.0,
            100.0,
            10000.0,
            float("inf"),
            float("nan"),
        ],
        device="cuda",
        dtype=dtype,
    )
    x = raw.repeat(4, 1).t().unsqueeze(0)  # noncontiguous
    scores, mask, linear = routing_masks_from_logits(x, 1.0, 4)
    finite = torch.isfinite(x)
    precision_policy.assert_close(scores[finite].double(), x[finite].double().sigmoid(),
                                  baseline=x[finite].float().sigmoid(), kind="forward")
    _check_decay(scaled_log_sigmoid(x, 4), x, 4, precision_policy)
    torch.testing.assert_close(scores, x.float().sigmoid(), equal_nan=True)
    assert torch.equal(mask, x.sigmoid() > 1.0)
    assert torch.equal(linear, (~mask).unsqueeze(-1))
    torch.testing.assert_close(
        scaled_log_sigmoid(x, 4), torch.nn.functional.logsigmoid(x.float()) / 4, equal_nan=True
    )


@pytest.mark.parametrize('shape', [(2, 1, 8), (1, 17, 8), (0, 1, 8), (2, 1, 2, 4)])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('storage_rounding', [False, True])
@pytest.mark.parametrize('clamp_min', [None, -0.125])
def test_decay_gradients_match_oracle_across_options_and_execution_modes(shape, dtype, storage_rounding, clamp_min, ark_execution, precision_policy):
    torch.manual_seed(734)
    x = torch.randn((*shape[:-1], shape[-1] * 2), device='cuda', dtype=dtype)[..., ::2].requires_grad_()
    def operation(value):
        return scaled_log_sigmoid(value, 4., is_decode=True,
                                  storage_rounding=storage_rounding, clamp_min=clamp_min)
    run = ark_execution.operator(operation, (x,))
    actual = run(x)
    baseline = F.logsigmoid(x if storage_rounding else x.float()) / 4.
    oracle_input = x.detach().double().requires_grad_()
    oracle = F.logsigmoid(oracle_input) / 4.
    if clamp_min is not None:
        baseline = baseline.clamp_min(clamp_min)
        oracle = oracle.clamp_min(clamp_min)
    assert actual.dtype == (dtype if storage_rounding else torch.float32)
    assert actual.shape == x.shape
    upstream = torch.randn_like(actual)
    dx, = torch.autograd.grad(actual, x, upstream)
    baseline_dx, = torch.autograd.grad(baseline, x, upstream)
    oracle_dx, = torch.autograd.grad(oracle, oracle_input, upstream.double())
    if x.numel():
        precision_policy.assert_close(actual.double(), oracle, baseline=baseline.double(), kind='forward')
        precision_policy.assert_close(dx.double(), oracle_dx, baseline=baseline_dx.double(), kind='backward')
    else:
        assert dx.shape == x.shape and dx.numel() == 0


@pytest.mark.parametrize('storage_rounding', [False, True])
@pytest.mark.parametrize('clamp_min', [None, -0.125, 0.])
def test_decay_decode_preserves_updates_across_execution_modes(storage_rounding, clamp_min, ark_execution, precision_policy):
    x = torch.linspace(-120, 120, 258, device='cuda').bfloat16().reshape(2, 1, 129)[..., ::2]
    def operation(value):
        return scaled_log_sigmoid(value, 4., is_decode=True,
                                  storage_rounding=storage_rounding, clamp_min=clamp_min)
    with torch.inference_mode():
        actual = ark_execution.inference_operator(operation, {'value': x})
        baseline = F.logsigmoid(x if storage_rounding else x.float()) / 4.
        oracle = F.logsigmoid(x.double()) / 4.
        if clamp_min is not None:
            baseline = baseline.clamp_min(clamp_min)
            oracle = oracle.clamp_min(clamp_min)
        if storage_rounding:
            torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
        else:
            precision_policy.assert_close(actual.double(), oracle, baseline=baseline.double(), kind='forward')


@pytest.mark.parametrize('storage_rounding', [False, True])
def test_decay_preserves_clamp_boundary_and_second_derivative(storage_rounding, precision_policy):
    x = torch.tensor([-2., 0., 2.], device='cuda', requires_grad=True)
    boundary = (F.logsigmoid(x.detach()) / 4.)[1].item()
    y = scaled_log_sigmoid(x, 4., is_decode=True, storage_rounding=storage_rounding, clamp_min=boundary)
    raw = F.logsigmoid(x) / 4.
    clamped = raw.clamp_min(boundary)
    # Ark includes equality in the active region. PyTorch releases differ
    # on the derivative of clamp_min at equality, so probe it directly.
    clamp_grad, = torch.autograd.grad(clamped.sum(), raw, retain_graph=True)
    assert clamp_grad[1].item() in (0., 1.)
    baseline = torch.where((raw == boundary) & (clamp_grad == 0), raw, clamped)
    dx, = torch.autograd.grad(y.sum(), x, create_graph=True)
    expected_dx, = torch.autograd.grad(baseline.sum(), x, create_graph=True)
    ddx, = torch.autograd.grad(dx.sum(), x)
    expected_ddx, = torch.autograd.grad(expected_dx.sum(), x)
    slope = (-x.double()).sigmoid()
    active = x >= 0
    precision_policy.assert_close(dx.double(), torch.where(active, slope / 4, 0.), baseline=expected_dx, kind="backward")
    precision_policy.assert_close(ddx.double(), torch.where(active, -slope * (1-slope) / 4, 0.),
                                  baseline=expected_ddx, kind="backward")
    torch.testing.assert_close(dx, expected_dx)
    torch.testing.assert_close(ddx, expected_ddx)


@pytest.mark.parametrize('layout', ['transposed', 'sliced', 'expanded'])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('storage_rounding', [False, True])
def test_decay_strided_gradients_match_oracle_across_execution_modes(layout, dtype, storage_rounding, ark_execution, precision_policy):
    torch.manual_seed(735)
    source = torch.randn((2, 3, 16), device='cuda', dtype=dtype)
    if layout == 'transposed':
        x = source.transpose(0, 1).detach().requires_grad_()
    elif layout == 'sliced':
        x = source[..., ::2].detach().requires_grad_()
    else:
        x = source[:1].detach().requires_grad_()

    def prepare(value):
        # Replay copies into the owning tensor; construct the overlapping read
        # view inside the captured operation rather than copying into that view.
        return value.expand(2, -1, -1) if layout == 'expanded' else value

    def operation(value):
        return scaled_log_sigmoid(prepare(value), 4., storage_rounding=storage_rounding, clamp_min=-0.125)

    actual = ark_execution.operator(operation, (x,))(x)
    baseline = (F.logsigmoid(prepare(x) if storage_rounding else prepare(x).float()) / 4.).clamp_min(-0.125)
    oracle_input = x.detach().double().requires_grad_()
    oracle = (F.logsigmoid(prepare(oracle_input)) / 4.).clamp_min(-0.125)
    upstream = torch.randn((*actual.shape[:-1], actual.shape[-1] * 2), device=x.device, dtype=actual.dtype)[..., ::2]
    dx, = torch.autograd.grad(actual, x, upstream)
    baseline_dx, = torch.autograd.grad(baseline, x, upstream)
    oracle_dx, = torch.autograd.grad(oracle, oracle_input, upstream.double())
    precision_policy.assert_close(actual.double(), oracle, baseline=baseline.double(), kind='forward')
    precision_policy.assert_close(dx.double(), oracle_dx, baseline=baseline_dx.double(), kind='backward')


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["eager", "compile", "cudagraph", "compile_cudagraph",
                                  "fullgraph_compile", "fullgraph_compile_cudagraph"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mamba2_decay_forward_and_gradients_match_oracle_across_execution_modes(mode, dtype, precision_policy):
    from fla.ops.utils.decay import log_decay
    from tests.ark_execution_modes import TrainingExecution
    torch.manual_seed(1803)
    raw = torch.randn(2, 17, 4, device="cuda", dtype=dtype).requires_grad_()
    a_log = torch.randn(4, device="cuda", requires_grad=True)
    bias = torch.randn(4, device="cuda", requires_grad=True)
    with torch.no_grad():
        raw[0, 0] = raw.new_tensor([-100., -1., 1., 100.])
    def forward(x):
        return (log_decay(x, 4., decay_type="Mamba2", a_log=a_log, dt_bias=bias),)
    def ordinary(x):
        return (a_log.float().exp() * (-F.softplus(x.float() + bias)) / 4.,)
    execution = TrainingExecution(forward, (raw,), (a_log, bias), mode)
    baseline = TrainingExecution(ordinary, (raw,), (a_log, bias), "eager")
    for change in (.01, -.02):
        with torch.no_grad():
            raw.add_(change)
            a_log.add_(change)
            bias.sub_(change)
        actual, expected = execution.run(), baseline.run()
        operands = tuple(value.detach().double().requires_grad_() for value in (raw, a_log, bias))
        x, rate, offset = operands
        reference = rate.exp() * (-F.softplus(x + offset)) / 4.
        gradients = torch.autograd.grad(reference, operands, torch.ones_like(reference))
        for kind, aa, ee, rr in zip(("forward", "backward"), actual, expected, ((reference,), gradients)):
            for a, e, r in zip(aa, ee, rr):
                precision_policy.assert_close(a.double(), r, baseline=e.double(), kind=kind)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(0, 1, 4), (1, 1, 4), (2, 17, 4)])
@pytest.mark.parametrize("requires", [(True, True, True), (True, False, False),
                                    (False, True, False), (False, False, True)])
def test_mamba2_partial_and_second_gradients(shape, requires, precision_policy):
    torch.manual_seed(1804)
    raw = torch.randn(*shape, 2, device="cuda")[..., 0]
    values = (raw, torch.randn(4, device="cuda"), torch.randn(4, device="cuda"))

    def derivatives(custom, dtype=torch.float32):
        operands = tuple(value.detach().to(dtype).requires_grad_(needed) for value, needed in zip(values, requires))
        x, rate, bias = operands
        result = (log_decay(x, 4., decay_type="Mamba2", a_log=rate, dt_bias=bias) if custom
                  else rate.exp() * (-F.softplus(x + bias)) / 4.)
        active = tuple(value for value in operands if value.requires_grad)
        first = torch.autograd.grad(result, active, torch.ones_like(result), create_graph=True)
        second = torch.autograd.grad(sum(value.sum() for value in first), active, allow_unused=True)
        return first, second

    actual, reference = derivatives(True), derivatives(False)
    for produced, expected, oracle in zip(actual, reference, derivatives(False, torch.float64)):
        for value, target, ref in zip(produced, expected, oracle):
            if value is not None and value.numel():
                precision_policy.assert_close(value.double(), ref, baseline=target, kind="backward")
            assert (value is None) == (target is None)
            if value is not None:
                torch.testing.assert_close(value, target)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [0, 1, 17, 257, 2048])
def test_decay_prefix_preserves_scan_and_gradients(dtype, tokens):
    from fla.ops.utils.decay import log_decay_prefix
    from fla.ops.utils.cumsum import chunk_global_cumsum_autograd
    torch.manual_seed(1857)
    raw = (torch.randn(2, tokens, 4, device="cuda", dtype=dtype) * 10).requires_grad_()
    actual = log_decay_prefix(raw, 4.)
    expected_decay = scaled_log_sigmoid(raw, 4.)
    expected_prefix = chunk_global_cumsum_autograd(expected_decay)
    torch.testing.assert_close(actual.log_decay, expected_decay, rtol=0, atol=0)
    torch.testing.assert_close(actual.prefix, expected_prefix, rtol=0, atol=0)
    upstream = tuple(torch.randn_like(value) for value in actual)
    ag = torch.autograd.grad(actual, raw, upstream, create_graph=True)[0]
    bg = torch.autograd.grad((expected_decay, expected_prefix), raw, upstream, create_graph=True)[0]
    torch.testing.assert_close(ag, bg, rtol=0, atol=0)
    if tokens:
        aa = torch.autograd.grad(ag, raw, torch.ones_like(ag))[0]
        bb = torch.autograd.grad(bg, raw, torch.ones_like(bg))[0]
        torch.testing.assert_close(aa, bb, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["eager", "compile", "cudagraph", "compile_cudagraph",
                                  "fullgraph_compile", "fullgraph_compile_cudagraph"])
@pytest.mark.parametrize("tokens", [17, 257])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decay_prefix_matches_reference_across_execution_modes(mode, tokens, dtype, precision_policy):
    from fla.ops.utils.decay import log_decay_prefix
    from fla.ops.utils.cumsum import chunk_global_cumsum_autograd
    from tests.ark_execution_modes import TrainingExecution
    torch.manual_seed(1858)
    raw = torch.randn(2, tokens, 4, device="cuda", dtype=dtype).requires_grad_()

    def forward(x):
        return tuple(log_decay_prefix(x, 4.))

    def ordinary(x):
        value = scaled_log_sigmoid(x, 4.)
        return value, chunk_global_cumsum_autograd(value)

    run = TrainingExecution(forward, (raw,), (), mode)
    baseline = TrainingExecution(ordinary, (raw,), (), "eager")
    for change in (.01, -.02):
        with torch.no_grad():
            raw.add_(change)
        actual, expected = run.run(), baseline.run()
        reference_input = raw.detach().double().requires_grad_()
        decay = F.logsigmoid(reference_input) / 4.
        prefix = decay.cumsum(1)
        gradients = torch.autograd.grad((decay, prefix), reference_input,
                                        (torch.ones_like(decay), torch.ones_like(prefix)))
        for kind, aa, ee, rr in zip(("forward", "backward"), actual, expected,
                                   ((decay, prefix), gradients)):
            for a, e, r in zip(aa, ee, rr):
                precision_policy.assert_close(a.double(), r, baseline=e.double(), kind=kind)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("samples", ["extremes", "unit_interval", "positive_tail"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_shared_logsigmoid_primitive(dtype, paired, samples, precision_policy):
    import triton
    import triton.language as tl
    from fla.ops.utils.op import logsigmoid_triton

    @triton.jit
    def pair_kernel(X, PLUS, MINUS, N: tl.constexpr, BLOCK: tl.constexpr, PAIRED: tl.constexpr):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + index, index < N, 0).to(tl.float32)
        if PAIRED:
            plus, minus = logsigmoid_triton(x, return_pair=True)
        else:
            plus, minus = logsigmoid_triton(x), logsigmoid_triton(-x)
        tl.store(PLUS + index, plus, index < N)
        tl.store(MINUS + index, minus, index < N)

    if samples == "extremes":
        x = torch.tensor([-torch.inf, -100., -90., -20., -1., -0., 0., 1., 20., 90., 100.,
                          torch.inf, torch.nan], device="cuda", dtype=dtype)
    else:
        # Positive-only samples prevent large negative outputs from hiding
        # errors in the small log1p correction or its subnormal tail.
        end = 1. if samples == "unit_interval" else 104.
        x = torch.linspace(0., end, 4097, device="cuda", dtype=dtype)
    outputs = [torch.full_like(x, torch.nan, dtype=torch.float32) for _ in range(2)]
    pair_kernel[(triton.cdiv(x.numel(), 256),)](x, *outputs, x.numel(), 256,
                     enable_reflect_ftz=False, PAIRED=paired)
    for actual, sign in zip(outputs, (1, -1)):
        expected = F.logsigmoid(sign * x.double())
        baseline = F.logsigmoid(sign * x.float())
        assert torch.equal(torch.isnan(actual), torch.isnan(expected))
        assert torch.equal(torch.isneginf(actual), torch.isneginf(expected))
        finite = torch.isfinite(expected)
        precision_policy.assert_close(actual[finite].double(), expected[finite],
                                      baseline=baseline[finite].double(), kind="forward")
        tail = (sign * x >= 20) & (sign * x <= 100)
        assert torch.count_nonzero(actual[tail]) == tail.sum()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_decay_bf16_singleton_error_budget(precision_policy):
    from tests.precision_policy import RelativeErrorBudget
    # Every BF16 value in this interval can occur as a one-head decode logit.
    # Check each independently: a vector-wide maximum hides singleton failures.
    bits = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16)
    values = bits.view(torch.bfloat16)
    values = values[torch.isfinite(values) & (values.abs() < 20)]
    actual = scaled_log_sigmoid(values.reshape(1, 1, -1), 4., is_decode=True,
                               storage_rounding=False).flatten().double()
    expected = F.logsigmoid(values.double()) / 4.
    baseline = (F.logsigmoid(values.float()) / 4.).double()
    criterion = precision_policy.criterion("forward")
    if isinstance(criterion, RelativeErrorBudget):
        error = (actual - expected).abs()
        limit = criterion.multiplier * (baseline - expected).abs()
        assert torch.all(error <= limit), values[error > limit]
    else:
        precision_policy.assert_close(actual, expected, baseline=baseline, kind="forward")
