"""Ark autograd contracts coverage."""

import os
import sys
from pathlib import Path
from contextlib import nullcontext
from unittest import mock

import pytest
import torch

from fla.ops.ark.auxiliary.positive_feature_log_dot import log_positive_feature_dot_from_preactivations
from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill
from fla.ops.ark.packed_forgetting_attention.packed_causal import packed_causal_attention

from tests.ops.packed_attention_reference import packed_attention_reference

# Parity and fullgraph checks for the production custom-op paths.
#
# Packed attention uses an independent FP64 mathematical oracle. Numden and blend
# retain their existing autograd-boundary references. Checks cover:
#   1. forward outputs and every gradient against the appropriate reference;
#   2. compiled (fullgraph=True) vs eager production — must compile with ZERO graph
#      breaks and match outputs/grads;
#
# Ark prefill checks strict-positive and structural-zero log features in eager
# and compiled fullgraph mode. The layer-level test covers one Ark block fwd+bwd through the
# independent mathematical reference, eager production, and compiled production paths.
#
# Run: python tests/ops/test_ark_autograd_contracts.py  (single GPU required)

# Frozen inputs omit core gradient outputs while preserving requested VJPs.

ATOL_EXACT = 0.0          # identical kernels and order -> bitwise


ATOL_COMPILE = 5e-3       # compiled surroundings may reorder reductions


FAILURES = []


@pytest.fixture
def _assert_recorded_parity_failures():
    """Give pytest the same failure contract as the standalone entry point."""
    first = len(FAILURES)
    yield
    failures = FAILURES[first:]
    assert not failures, "\n".join(failures)


def check(name, a, b, atol, rtol=0.0):
    if a is None and b is None:
        print(f"  {name:34s} both None  OK")
        return
    if (a is None) != (b is None):
        FAILURES.append(f"{name}: one side None")
        print(f"  {name:34s} MISMATCH (None vs tensor)")
        return
    af, bf = a.float(), b.float()
    # Matching values (incl. +-inf at the same positions, e.g. log_norm rows
    # with no valid keys) count as zero diff; matching nans likewise.
    eq = (af == bf) | (af.isnan() & bf.isnan())
    d = (af - bf).abs().masked_fill(eq, 0.0)
    if d.isnan().any() or d.isinf().any():
        FAILURES.append(f"{name}: one-sided inf/nan")
        print(f"  {name:34s} MISMATCH (one-sided inf/nan)  FAIL")
        return
    dmax = d.max().item()
    tol = atol + rtol * bf.abs().masked_fill(~bf.isfinite(), 0.0)
    ok = bool((d <= tol).all())
    if not ok:
        i = d.argmax()
        FAILURES.append(f"{name}: max|diff|={dmax} at ref={af.flatten()[i].item():.4f}")
        print(f"  {name:34s} max|diff|={dmax:.3e} at ref={af.flatten()[i].item():.4f}  FAIL")
    else:
        print(f"  {name:34s} max|diff|={dmax:.3e}  OK")


def _packed_attention_inputs(dtype, with_logf, n_valid_mode, G):
    torch.manual_seed(7)
    B, T, Hq, D, Dv = 2, 192, 8, 64, 64
    Hk = Hq // G
    q = torch.randn(B, T, Hq, D, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(B, T, Hk, D, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(B, T, Hk, Dv, device="cuda", dtype=dtype, requires_grad=True)
    key_idx = torch.arange(T, device="cuda").view(1, T, 1).expand(B, T, Hk).contiguous()
    if n_valid_mode == "full":
        n_valid = None
    elif n_valid_mode == "partial":
        n_valid = torch.randint(1, T, (B, Hk), device="cuda", dtype=torch.int32)
    else:  # zero rows for one head
        n_valid = torch.full((B, Hk), T, device="cuda", dtype=torch.int32)
        n_valid[:, 0] = 0
    logf = None
    if with_logf:
        logf_raw = -torch.rand(B, T, Hq, device="cuda", dtype=torch.float32) * 0.1
        logf = torch.cumsum(logf_raw, dim=1).requires_grad_(True)
    return q, k, v, key_idx, n_valid, logf


@pytest.mark.skipif(not torch.cuda.is_available(), reason='custom-op parity requires CUDA')
@pytest.mark.usefixtures('_assert_recorded_parity_failures')
def test_packed_attention_forward_and_gradients_match_oracle_and_fullgraph(precision_policy, monkeypatch):
    from fla.ops.ark.packed_forgetting_attention.packed_causal import (
        _apply_packed_causal_attention,
    )
    # BF16 outputs and cotangents against independently widened FP32 math.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    for dtype in (torch.bfloat16,):
        for with_logf in (True, False):
            for nv in ("full", "partial", "zero"):
                tag = f"attention[{dtype} logf={with_logf} n_valid={nv}]"
                print(tag)
                q, k, v, key_idx, n_valid, logf = _packed_attention_inputs(dtype, with_logf, nv, G=4)
                scaling = q.shape[-1] ** -0.5
                go = torch.randn(q.shape[0], q.shape[1], q.shape[2], v.shape[-1],
                                 device="cuda", dtype=torch.bfloat16)
                gl = torch.randn(q.shape[0], q.shape[1], q.shape[2],
                                 device="cuda", dtype=torch.float32)

                def run(fn, input_dtype=dtype):
                    qq, kk, vv = (t.detach().to(dtype=input_dtype, copy=True).requires_grad_(True) for t in (q, k, v))
                    lf = logf.detach().clone().requires_grad_(True) if logf is not None else None
                    out, log_norm = fn(qq, kk, vv, lf)
                    valid = torch.isfinite(log_norm)
                    loss = (out * go).sum() + (log_norm.masked_fill(~valid, 0.0) * gl).sum()
                    loss.backward()
                    return (out, log_norm, qq.grad, kk.grad, vv.grad,
                            lf.grad if lf is not None else None)

                def math_reference_fn(qq, kk, vv, lf):
                    return packed_attention_reference(
                        qq, kk, vv, None, lf, scaling, key_idx, n_valid=n_valid,
                        compute_dtype=torch.float32)

                def new_fn(qq, kk, vv, lf):
                    return _apply_packed_causal_attention(
                        qq, kk, vv, None, lf, scaling, key_idx, n_valid=n_valid)

                ref = run(math_reference_fn, torch.float32)
                new = run(new_fn)
                def low_precision_fn(qq, kk, vv, lf):
                    return packed_attention_reference(
                        qq, kk, vv, None, lf, scaling, key_idx,
                        n_valid=n_valid, compute_dtype=qq.dtype)
                low = run(low_precision_fn)
                for nm, actual, expected, baseline in zip(
                    ("out", "log_norm", "dq", "dk", "dv", "dlogf"), new, ref, low
                ):
                    if actual is None:
                        assert expected is None
                        continue
                    if nm == "log_norm":
                        finite = torch.isfinite(expected)
                        torch.testing.assert_close(torch.isfinite(actual), finite)
                        precision_policy.assert_close(actual[finite], expected[finite], kind="log")
                    else:
                        precision_policy.assert_close(
                            actual.float(), expected.float(), baseline=baseline.float(),
                            kind="forward" if nm == "out" else "backward")

                cfn = torch.compile(new_fn, fullgraph=True)
                comp = run(cfn)
                for nm, a, b in zip(("out", "log_norm", "dq", "dk", "dv", "dlogf"), new, comp):
                    check(f"{tag} compiled {nm}", a, b, ATOL_COMPILE)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='custom-op parity requires CUDA')
@pytest.mark.usefixtures('_assert_recorded_parity_failures')
def test_logstate_prefill_forward_and_gradients_match_reference_under_fullgraph(precision_policy):
    """Both log-feature domains must support fullgraph forward and backward."""
    from fla.ops.ark.log_state_recurrence.chunk import (normalized_ark_log_feature_prefill)
    from tests.ops.ark_log_feature_reference import structural_zero_log_prefill

    torch.manual_seed(4701)
    B, T, HQ, HS, D, V = 1, 64, 2, 1, 16, 16
    route = torch.ones((B, T, HS), device="cuda", dtype=torch.bool)
    value = torch.randn((B, T, HS, V), device="cuda", dtype=torch.bfloat16)
    gate = -0.03 * torch.rand((B, T, HS), device="cuda", dtype=torch.float32)
    attention_mean = torch.randn(
        (B, T, HQ, V), device="cuda", dtype=torch.bfloat16
    )
    attention_log = torch.randn((B, T, HQ), device="cuda", dtype=torch.float32)
    q_log = 0.3 * torch.randn(
        (B, T, HQ, D), device="cuda", dtype=torch.bfloat16
    )
    k_log = 0.3 * torch.randn(
        (B, T, HS, D), device="cuda", dtype=torch.bfloat16
    )

    def run_case(name, fn, q, k):
        upstream = torch.randn_like(attention_mean)

        def call(qq, kk, vv, gg, rr, tm, tl):
            return fn(
                qq,
                kk,
                vv,
                gg,
                rr,
                tm,
                tl,
                scale=0.25,
                layer_idx=0,
            )

        def execute(callable_, *, widen=False):
            inputs = tuple(
                (tensor.detach().double() if widen else tensor.detach().clone()).requires_grad_(True)
                for tensor in (q, k, value, gate, attention_mean, attention_log)
            )
            qq, kk, vv, gg, tm, tl = inputs
            output = callable_(qq, kk, vv, gg, route, tm, tl)
            output.backward(upstream)
            return output.detach(), tuple(tensor.grad.detach() for tensor in inputs)

        expected = execute(call)
        torch._dynamo.reset()
        actual = execute(torch.compile(call, fullgraph=True))
        torch.testing.assert_close(actual[0], expected[0], rtol=2e-2, atol=5e-3)
        for got, want in zip(actual[1], expected[1]):
            torch.testing.assert_close(got, want, rtol=3e-2, atol=5e-3)
        # Compare the compiled result to independent recurrent math, including
        # the retained/linear mixture, rather than only the eager custom op.
        from tests.ops.ark_log_feature_reference import normalized_log_feature_gla_reference

        def reference(qq, kk, vv, gg, rr, tm, tl):
            if fn is structural_zero_log_prefill:
                qq, kk = qq.log(), kk.log()
            linear = normalized_log_feature_gla_reference(
                qq.double(), kk.double(), vv.double(), gg.double(), rr, scale=0.25
            )
            weight = torch.sigmoid(linear.log_mass - tl.double())
            return weight[..., None] * linear.mean + (1 - weight[..., None]) * tm.double()

        from tests.ark_low_precision_baseline import eager_log_feature_prefill

        def baseline(qq, kk, vv, gg, rr, tm, tl):
            if fn is structural_zero_log_prefill:
                qq, kk = qq.float().log(), kk.float().log()
            return eager_log_feature_prefill(qq, kk, vv, gg, rr, tm, tl, scale=0.25)

        oracle, gradients = execute(reference, widen=True)
        low, low_gradients = execute(baseline)
        for result, grads in (expected, actual):
            precision_policy.assert_close(result, oracle, baseline=low, kind="forward")
            for got, ref, base in zip(grads, gradients, low_gradients):
                precision_policy.assert_close(got, ref, baseline=base, kind="backward")

        reference_output, reference_grads = execute(reference)
        torch.testing.assert_close(actual[0].float(), reference_output.float(), rtol=2e-2, atol=5e-3)
        for got, want in zip(actual[1], reference_grads):
            torch.testing.assert_close(got, want, rtol=3e-2, atol=5e-3)
        with torch.inference_mode():
            inference_inputs = (q, k, value, gate, route, attention_mean, attention_log)
            eager_inference = call(*inference_inputs)
            compiled_inference = torch.compile(call, fullgraph=True)(*inference_inputs)
            precision_policy.assert_close(compiled_inference, oracle, baseline=low, kind="forward")
            torch.testing.assert_close(compiled_inference, eager_inference, rtol=2e-2, atol=5e-3)
        print(f"  {name:34s} fullgraph fwd+bwd and inference OK")

    run_case(
        "exact log-feature prefill",
        normalized_ark_log_feature_prefill,
        q_log,
        k_log,
    )
    run_case(
        "structural-zero log prefill",
        structural_zero_log_prefill,
        torch.exp(q_log),
        torch.exp(k_log),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='custom-op parity requires CUDA')
@pytest.mark.usefixtures('_assert_recorded_parity_failures')
@pytest.mark.parametrize("compile_model", [False, True])
def test_ark_layer_forward_and_gradients_preserve_reference_and_compile_parity(compile_model, precision_policy):
    """One Ark block through reference, eager, and compiled production paths."""
    import json
    from fla.models.ark.configuration_ark import ArkConfig
    from fla.layers.ark import Ark
    import importlib
    attention = importlib.import_module("fla.ops.ark.attention")


    cfg_path = os.environ.get("ARK_CONFIG")
    if cfg_path is None:
        default_config = Path(__file__).resolve().parents[2] / "configs/ark_400M_lora0.json"
        config = json.loads(default_config.read_text())
        config.update(feature_map="relu", target_budget=0.95)
    else:
        config = json.loads(Path(cfg_path).read_text())
    cfg = ArkConfig(**config)
    torch.manual_seed(3)
    layer = Ark(
        hidden_size=cfg.hidden_size,
        num_heads=cfg.num_heads,
        num_kv_heads=cfg.num_kv_heads,
        num_state_heads=cfg.num_state_heads,
        head_qk_dim=cfg.head_qk_dim,
        head_v_dim=cfg.head_v_dim,
        feature_map=cfg.feature_map,
        lora_rank_q=cfg.lora_rank_q,
        lora_rank_k=cfg.lora_rank_k,
        use_output_gate=cfg.use_output_gate,
        norm_eps=cfg.norm_eps,
        gate_logit_normalizer=cfg.gate_logit_normalizer,
        layer_idx=0,
        router_threshold=cfg.router_threshold,
        router_bias=cfg.router_bias,
        decay_type=cfg.decay_type,
        qk_norm=cfg.qk_norm,
        qk_norm_type=cfg.qk_norm_type,
        num_aux_queries=cfg.num_aux_queries,
        use_nope=cfg.use_nope,
    ).cuda().float().train()
    x = torch.randn(4, 512, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)

    def run(*, use_math_reference=False, compiled=False, fullgraph=True, compute_dtype=torch.float64, amp=True):
        # Training bypasses packed_causal_attention and calls the joint op.
        # Replace that boundary so the reference really differentiates the
        # independent attention equation, including the packed K/V gather.
        def reference(q, k, v, indices, position, log_cum, valid, counts,
                      q_log, k_log, value, gate, route, scale, layer_idx,
                      strict, output_fp32, retain_mask=None):
            if retain_mask is not None:
                k, v, indices, valid, counts = attention.compress_kv(
                    k, v, retain_mask, shrink=False, return_causal_counts=True,
                )
            mean, log_mass = packed_attention_reference(
                q, k, v, position, log_cum, scale, indices, n_valid=valid,
                causal_counts=counts, compute_dtype=compute_dtype,
            )
            return normalized_ark_log_feature_prefill(
                q_log, k_log, value, gate, route, mean, log_mass,
                scale=scale, layer_idx=layer_idx, strict_positive=strict,
                output_fp32=output_fp32, output_final_state=False,
            )

        patch = mock.patch.object(attention._JointAttention, "apply", reference) if use_math_reference else nullcontext()
        with patch:
            layer.zero_grad(set_to_none=True)
            xx = x.detach().to(x.dtype if amp else torch.float32).clone().requires_grad_(True)
            f = layer
            if compiled:
                f = torch.compile(layer, fullgraph=fullgraph)
            assert all(p.dtype == torch.float32 for p in layer.parameters())
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                out = f(xx)
            o = out[0] if isinstance(out, tuple) else out
            o.float().square().mean().backward()
            grads = {n: (p.grad.detach().clone() if p.grad is not None else None)
                     for n, p in layer.named_parameters()}
            return o.detach(), xx.grad.detach().clone(), grads

    print("layer[FP32 weights, BF16 autocast]")
    route = attention.routing_masks_from_logits
    routes = []

    def checked_route(logits, threshold, heads, **kwargs):
        result = route(logits, threshold, heads, **kwargs)
        selected = logits.double().sigmoid() > threshold
        assert torch.equal(result[1], selected)
        assert torch.equal(result[2], (~selected).repeat_interleave(heads // selected.shape[-1], -1).unsqueeze(-1))
        routes.append(result)
        return result

    # Check the Boolean decisions independently at both input precisions.
    with mock.patch.object(attention, "routing_masks_from_logits", checked_route):
        o_ref, dx_ref, g_ref = run(use_math_reference=True)
        wide_ref, _, _ = run(use_math_reference=True, amp=False)
        wide_actual, _, _ = run(amp=False)
        wide_low, _, _ = run(use_math_reference=True, compute_dtype=torch.bfloat16, amp=False)
    assert len(routes) == 4
    for other in routes[2:]:
        assert all(torch.equal(a, b) for a, b in zip(routes[1][1:], other[1:]))
    precision_policy.assert_close(wide_actual, wide_ref, baseline=wide_low, kind="forward")

    # Widen arithmetic while keeping the AMP route fixed for the precision check.
    with mock.patch.object(attention, "routing_masks_from_logits", return_value=routes[0]):
        o_wide, _, _ = run(use_math_reference=True, amp=False)
    o_low, dx_low, g_low = run(use_math_reference=True, compute_dtype=torch.bfloat16)

    def check_layer(out, dx, grads):
        # Isolate attention at common AMP projections and routes in addition
        # to the end-to-end no-autocast comparison.
        precision_policy.assert_close(out, o_ref, baseline=o_low, kind="forward")
        precision_policy.assert_close(out, o_wide, baseline=o_low, kind="forward")
        # Compiled backward may materialize zeros for unused parameters.
        for name, ref in g_ref.items():
            if ref is None:
                assert grads[name] is None or not torch.count_nonzero(grads[name])
                assert g_low[name] is None or not torch.count_nonzero(g_low[name])
        def flatten(dx, grads):
            return torch.cat([dx.double().flatten(), *(grads[n].double().flatten()
                              for n in g_ref if g_ref[n] is not None)])
        precision_policy.assert_close(flatten(dx, grads), flatten(dx_ref, g_ref),
                                      baseline=flatten(dx_low, g_low), kind="backward")

    o_new, dx_new, g_new = run()
    check_layer(o_new, dx_new, g_new)
    check("layer out (reference vs custom op)", o_ref, o_new, 5e-3, rtol=5e-3)
    # dx/param grads flow through the v2 dkdv (reordered fp32 accumulation).
    check("layer dx (reference vs custom op)", dx_ref, dx_new, 2e-3, rtol=2e-3)
    worst = max(((g_ref[n].float() - g_new[n].float()).abs().max().item())
                for n in g_ref if g_ref[n] is not None)
    print(f"  layer param-grads worst diff (reference vs custom op): {worst:.3e}")
    if worst > 5e-2:
        FAILURES.append(f"layer param grads reference vs custom op: {worst}")

    if not compile_model:
        return
    o_c, dx_c, g_c = run(compiled=True)
    check_layer(o_c, dx_c, g_c)
    # Compare against the independently computed attention path with the same
    # surrounding layer operations. Packed-op fullgraph parity is tested
    # separately; the reference layer may use graph breaks.
    import torch._dynamo as _dynamo
    _dynamo.reset()
    o_cl, dx_cl, _ = run(
        use_math_reference=True, compiled=True, fullgraph=False
    )
    env_out = (o_new.float() - o_cl.float()).abs().max().item()
    env_dx = (dx_new.float() - dx_cl.float()).abs().max().item()
    new_out = (o_new.float() - o_c.float()).abs().max().item()
    new_dx = (dx_new.float() - dx_c.float()).abs().max().item()
    print(f"  compiled noise envelope: reference out={env_out:.3e} dx={env_dx:.3e} | "
          f"new out={new_out:.3e} dx={new_dx:.3e}")
    if new_out > max(env_out * 1.5, 1e-6):
        FAILURES.append(
            f"layer compiled out exceeds reference envelope: {new_out} vs {env_out}"
        )
    if new_dx > max(env_dx * 1.5, 1e-6):
        FAILURES.append(
            f"layer compiled dx exceeds reference envelope: {new_dx} vs {env_dx}"
        )
    worst_c = max(((g_new[n].float() - g_c[n].float()).abs().max().item())
                  for n in g_new if g_new[n] is not None)
    print(f"  layer param-grads worst diff (new vs compiled): {worst_c:.3e}")
    if worst_c > 0.1:
        FAILURES.append(f"layer param grads new vs compiled: {worst_c}")


def compare_partial(fn, inputs, selected, compiled, *, reference_fn=None, precision_policy=None):
    full = [x.detach().requires_grad_() for x in inputs]
    partial = [x.detach().requires_grad_(i in selected) for i, x in enumerate(inputs)]
    out = fn(*full)
    out = (out,) if isinstance(out, torch.Tensor) else out
    cotangents = tuple(torch.randn_like(x) for x in out)
    expected = torch.autograd.grad(out, full, cotangents)
    if compiled:
        torch._dynamo.reset()
        fn = torch.compile(fn, fullgraph=True)
    actual = fn(*partial)
    actual = (actual,) if isinstance(actual, torch.Tensor) else actual
    for a, b in zip(actual, out):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    gradients = torch.autograd.grad(actual, [partial[i] for i in selected], cotangents)
    atomic_indices = [i for i in selected if i < 3] if reference_fn is not None else []
    if atomic_indices:
        # Q/K/V may use FP32 atomic accumulation. Both full and selective
        # backward must meet the unchanged policy against an independent oracle.
        refs = [x.detach().double().requires_grad_() for x in inputs]
        low = [x.detach().clone().requires_grad_() for x in inputs]
        oracle_gradients = torch.autograd.grad(
            reference_fn(*refs), [refs[i] for i in atomic_indices], cotangents)
        baseline_gradients = torch.autograd.grad(
            reference_fn(*low), [low[i] for i in atomic_indices], cotangents)
        oracle = dict(zip(atomic_indices, oracle_gradients))
        baseline = dict(zip(atomic_indices, baseline_gradients))
        for i in atomic_indices:
            precision_policy.assert_close(
                expected[i], oracle[i], baseline=baseline[i], kind="backward")
    for i, g in zip(selected, gradients):
        if i in atomic_indices:
            precision_policy.assert_close(g, oracle[i], baseline=baseline[i], kind="backward")
        else:
            torch.testing.assert_close(g, expected[i], atol=0, rtol=0)

@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('which', range(6))
@pytest.mark.parametrize('t', [64, 128])
def test_logstate_prefill_partial_output_gradients_match_reference(t, which, compiled):
    torch.manual_seed(42)
    args = [torch.randn(1,t,2,16,device='cuda'), torch.randn(1,t,1,16,device='cuda'),
            torch.randn(1,t,1,16,device='cuda'), -torch.rand(1,t,1,device='cuda'),
            torch.randn(1,t,2,16,device='cuda'), torch.randn(1,t,2,device='cuda')]
    route = torch.ones(1,t,1,device='cuda',dtype=torch.bool)
    def run(q,k,v,g,a,l):
        return normalized_ark_log_feature_prefill(q,k,v,g,route,a,l,scale=.25,layer_idx=0)
    compare_partial(run,args,[which],compiled)


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('which', range(4))
def test_packed_attention_partial_output_gradients_match_reference(which, compiled):
    torch.manual_seed(42)
    args = [torch.randn(1,17,4,16,device='cuda'), torch.randn(1,17,2,16,device='cuda'),
            torch.randn(1,17,2,16,device='cuda'), -torch.rand(1,17,2,device='cuda').cumsum(1)]
    def run(q,k,v,g):
        return packed_causal_attention(q,k,v,logf_cumsum=g,scaling=.25)
    compare_partial(run,args,[which],compiled)


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('feature_map', ['exp','1+elu'])
@pytest.mark.parametrize('which', [0,1])
def test_auxiliary_partial_input_gradients_match_reference(which, feature_map, compiled):
    args = [torch.randn(1,3,2,2,16,device='cuda'),torch.randn(1,17,2,1,16,device='cuda')]
    def run(q,k):
        return log_positive_feature_dot_from_preactivations(q,k,linear_scale=.25,feature_map=feature_map)
    compare_partial(run,args,[which],compiled)


@pytest.mark.parametrize('compiled', [False, True])
def test_packed_attention_default_indices_preserve_outputs_and_gradients(compiled):
    q,k,v = [torch.randn(1,17,2,16,device='cuda',requires_grad=True) for _ in range(3)]
    idx = torch.arange(17,device='cuda',dtype=torch.int32).view(1,17,1).expand(1,17,2).contiguous()
    expected = packed_causal_attention(q,k,v,key_idx=idx,scaling=.25)
    fn = torch.compile(packed_causal_attention,fullgraph=True) if compiled else packed_causal_attention
    actual = fn(q,k,v,scaling=.25)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
    g = [torch.randn_like(x) for x in actual]
    want = torch.autograd.grad(expected,(q,k,v),g)
    got = torch.autograd.grad(actual,(q,k,v),g)
    for a,b in zip(got,want):torch.testing.assert_close(a,b,atol=0,rtol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('t,dim', [(128,16), (256,64)])
def test_logstate_prefill_input_gradient_combinations_match_reference(dtype, t, dim):
    torch.manual_seed(7)
    inputs = [torch.randn(1,t,2,dim,device='cuda'), torch.randn(1,t,1,dim,device='cuda'),
              torch.randn(1,t,1,dim,device='cuda',dtype=dtype), -torch.rand(1,t,1,device='cuda'),
              torch.randn(1,t,2,dim,device='cuda',dtype=dtype), torch.randn(1,t,2,device='cuda')]
    inputs[3][:,63] = -torch.inf
    route = torch.rand(1,t,1,device='cuda') > .4
    def run(q,k,v,g,a,l):
        return normalized_ark_log_feature_prefill(q,k,v,g,route,a,l,scale=dim**-.5,layer_idx=0)
    for mask in range(1,64):
        compare_partial(run, inputs, [i for i in range(6) if mask & (1 << i)], False)


@pytest.mark.parametrize('t,dim,tk', [(1,16,1), (4096,64,65), (4096,64,512)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_packed_attention_input_gradient_combinations_match_oracle(t, dim, tk, dtype, precision_policy):
    torch.manual_seed(7)
    inputs = [torch.randn(1,t,4,dim,device='cuda',dtype=dtype),
              torch.randn(1,tk,2,dim,device='cuda',dtype=dtype),
              torch.randn(1,tk,2,dim,device='cuda',dtype=dtype),
              -torch.rand(1,t,2,device='cuda').cumsum(1)*.01]
    def run(q,k,v,g):
        return packed_causal_attention(q,k,v,logf_cumsum=g,scaling=dim**-.5)
    from tests.ops.packed_attention_reference import bounded_attention_reference as reference
    idx = torch.arange(tk, device='cuda').view(1, tk, 1).expand(1, tk, 2)
    pos = torch.zeros(1, 4, device='cuda', dtype=torch.int32)
    def oracle(q, k, v, g):
        return reference(q, k, v, idx, pos, g.repeat_interleave(2, -1))
    for mask in range(1,16):
        compare_partial(run, inputs, [i for i in range(4) if mask & (1 << i)], False,
                        reference_fn=oracle, precision_policy=precision_policy)

def test_frozen_aux_q_skips_reduction(monkeypatch):
    from fla.ops.ark.auxiliary import positive_feature_log_dot as impl
    class Forbidden:
        def __getitem__(self, grid):
            raise AssertionError('frozen Q must not launch its reduction')
    monkeypatch.setattr(impl, '_exp_aux_log_bwd_q_partial_kernel', Forbidden())
    monkeypatch.setattr(impl, '_exp_aux_log_bwd_q_finalize_kernel', Forbidden())
    q = torch.randn(1,3,2,2,16,device='cuda')
    k = torch.randn(1,17,2,1,16,device='cuda',requires_grad=True)
    impl.log_positive_feature_dot_from_preactivations(q,k,.25,'exp').sum().backward()
    assert k.grad is not None


@pytest.mark.parametrize('which', [0,4])
def test_log_prefill_skips_unneeded_state_backward(which, monkeypatch):
    from fla.ops.ark.log_state_recurrence import chunk_bwd_kernels as impl
    def forbidden(*args, **kwargs):
        raise AssertionError('these gradients do not require boundary-state backward')
    monkeypatch.setattr(impl, 'chunk_log_state_bwd_boundary', forbidden)
    t=128
    inputs=[torch.randn(1,t,2,16,device='cuda'),torch.randn(1,t,1,16,device='cuda'),
            torch.randn(1,t,1,16,device='cuda'),-torch.rand(1,t,1,device='cuda'),
            torch.randn(1,t,2,16,device='cuda'),torch.randn(1,t,2,device='cuda')]
    inputs[which].requires_grad_()
    route=torch.ones(1,t,1,device='cuda',dtype=torch.bool)
    normalized_ark_log_feature_prefill(*inputs[:4],route,*inputs[4:],scale=.25,layer_idx=0).sum().backward()
    assert inputs[which].grad is not None


@pytest.mark.parametrize('context', [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize('compiled', [False, True])
def test_packed_attention_default_indices_preserve_inference_outputs(context, compiled):
    q=torch.randn(2,1,4,16,device='cuda')
    k=torch.randn(2,17,2,16,device='cuda')
    v=torch.randn_like(k)
    pos=torch.full((2,),16,device='cuda',dtype=torch.int32)
    idx=torch.arange(17,device='cuda',dtype=torch.int32).view(1,17,1).expand(2,17,2).contiguous()
    fn=torch.compile(packed_causal_attention,fullgraph=True) if compiled else packed_causal_attention
    with context():
        expected=packed_causal_attention(q,k,v,key_idx=idx,q_pos_start=pos,scaling=.25)
        actual=fn(q,k,v,q_pos_start=pos,scaling=.25)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)


if __name__ == "__main__":
    assert torch.cuda.is_available(), "GPU required"
    from tests.precision_policy import get_precision_policy
    policy = get_precision_policy("fixed-budget")
    with pytest.MonkeyPatch.context() as patch:
        test_packed_attention_forward_and_gradients_match_oracle_and_fullgraph(policy, patch)
    test_logstate_prefill_forward_and_gradients_match_reference_under_fullgraph(policy)
    test_ark_layer_forward_and_gradients_preserve_reference_and_compile_parity(False, policy)
    test_ark_layer_forward_and_gradients_preserve_reference_and_compile_parity(True, policy)
    print()
    if FAILURES:
        print(f"PARITY: {len(FAILURES)} FAILURES")
        for f in FAILURES[:20]:
            print("  -", f)
        sys.exit(1)
    print("PARITY: ALL OK")
