# -*- coding: utf-8 -*-
"""Fused alignment/budget kernels versus independent PyTorch references.

Validates the complete v2 contract of
fla/ops/ark/auxiliary/alignment_budget.py::materialized_feature_alignment_and_budget
(ops ark::fused_aux_v2_fwd/bwd: in-kernel query gather from FULL q/q_lin,
full-shape atomically-scattered dq/dq_lin, and the logit-space budget STE)
against the eager math of
tests/ops/auxiliary_reference.py:

  1. fp64 EAGER ORACLE of the whole contract: gather q/q_lin at idx with
     advanced indexing, decay from logf_cumsum, logits_att, logits_lin
     (eps-free log_zero_absent semantics of ark_aux_loss.py: exact -inf
     absent mass, -inf masked fill — RE-SCOPED from the old safe_log clamp
     semantics per the aux-eps-free contract), causal mask from idx,
     mix_vs_quadratic_KL (the test-owned reference, run in fp64), plus
     linear_sum = sum(soft + (hard - soft).detach()) with
     hard = (router_logits <= logit(router_threshold)) and
     soft = sigmoid(-router_logits).
  2. Self-calibrating tolerances: the SAME eager math run at bf16 gives the
     rounding envelope vs the oracle; the fused path's error vs the oracle
     must stay within ENV_FACTOR x that envelope (+ tiny floor). Checked:
     alignment value, linear_sum value (count semantics: < 0.5 absolute vs
     the oracle, so a wrong <=/< comparison direction shifts the pinned
     at-threshold logits and fails), and ALL grads: full-shape dq/dq_lin
     (rows never pointed to by idx checked exactly zero - the atomic scatter
     must not touch them), dk, dk_lin, dlogf_cumsum, and the router-logit
     gradient including the budget term.
  3. Matrix: B=2 T=512 Hq=8 Hkv=2 (G=4) D=64 D_lin=32; Qn in (1, 16); k_lin
     HQ-headed and Hkv-headed; router_threshold in (0.5, 1.0); a forced
     duplicate-idx case (idx[0,1]=idx[0,0], strong decay) exercising the
     atomic scatter; alignment-only and budget-only backward (None incoming
     grad on the other wrapper output must not crash or leak).
  4. Test-side spies verify one fused custom-op invocation.
  5. INTEGRATION: the real AuxLoss fused path versus its explicit eager
     reference at the same sampled indices: total loss
     (alignment + linear_sum/token_count) and grads into q/k/q_lin/k_lin/
     logf_cumsum/router_logits match within a bf16 envelope, and a test-side spy
     proves the fused path actually dispatched.

Run: python tests/ops/test_alignment_budget.py  (single GPU required)
Exits nonzero on any failure; prints a PASS/FAIL line per check.
"""
from tests.ops.auxiliary_reference import compute_alignment_eager
from tests.ops.auxiliary_test_utils import (
    auxiliary_dispatch_spy, auxiliary_dispatch_count, isolated_auxiliary_diagnostics,
)
import math
import sys
import traceback
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="the fused auxiliary kernel requires CUDA",
)

FAILURES = []


@pytest.fixture(autouse=True)
def _isolate_eager_path_and_assert_records(monkeypatch):
    cuda_devices = [torch.cuda.current_device()]
    with isolated_auxiliary_diagnostics(FAILURES, cuda_devices=cuda_devices):
        yield


# Self-calibrating tolerance: the fused-vs-oracle error must stay within
# ENV_FACTOR x the bf16-eager-vs-oracle error (both follow the same bf16 cast
# pipeline, so their rounding regimes match) plus a tiny floor for quantities
# the bf16 eager path happens to land on exactly.
ENV_FACTOR = 6.0
ENV_REL_FLOOR = 1e-4
ENV_ABS_FLOOR = 1e-9

LS_COEF = 0.7  # non-unit linear_sum weight in the combined loss: catches an
               # unscaled (-1 instead of -grad) STE backward

# Integration check (no fp64 oracle there; v1-dispatch-style bf16 tolerances).
INT_ATOL = 2e-3
INT_RTOL = 2e-3
FRAC_ATOL = 6e-3   # eager linear_sum is a bf16 scalar: rounding <= 4/2048 + margin
TOTAL_ATOL = 8e-3


def record(case, name, ok, detail):
    print(f"  {name:16s} {detail}  {'PASS' if ok else 'FAIL'}")
    if not ok:
        FAILURES.append(f"{case}/{name}: {detail}")


def check_env(case, name, fused, eager, oracle, precision_policy):
    """fused-vs-fp64 error bounded by the bf16-eager-vs-fp64 envelope."""
    f = fused.detach().double()
    e = eager.detach().double()
    o = oracle.detach().double()
    if o.numel():
        precision_policy.assert_close(
            f, o, baseline=e, kind="backward" if name.startswith("d_") else "forward",
            msg=lambda detail: f"{case}/{name}: {detail}",
        )
    err = (f - o).abs().max().item() if o.numel() else 0.0
    env = (e - o).abs().max().item() if o.numel() else 0.0
    scale = o.abs().max().item() if o.numel() else 0.0
    bound = ENV_FACTOR * env + ENV_REL_FLOOR * scale + ENV_ABS_FLOOR
    ok = math.isfinite(err) and err <= bound
    record(case, name, ok,
           f"err(vs fp64)={err:.3e} envelope(bf16 eager)={env:.3e} bound={bound:.3e}")


def check_count(case, f_lsum, o_lsum):
    """Per-sample linear_sum ([B]) has count semantics (sum of 0/1 hard gates):
    fp32 is exact at these sizes, so any miscount (e.g. < vs <= at the pinned
    at-threshold scores, or a wrong per-b scatter) is >= 1.0 in some element."""
    err = (f_lsum.double() - o_lsum.double()).abs().max().item()
    ok = err < 0.5
    record(case, "linear_sum", ok,
           f"fused_sum={float(f_lsum.detach().sum()):.1f} ({f_lsum.dtype}) "
           f"oracle_sum={float(o_lsum.detach().sum()):.1f} "
           f"max|per-b err|={err:.3e}")


def check_offidx_zero(case, name, grad_full, idx):
    """Rows of the full-shape scattered grad that idx never points to must be
    exactly zero (torch.zeros + tl.atomic_add only at gathered rows)."""
    B, T = grad_full.shape[0], grad_full.shape[1]
    mask = torch.zeros(B, T, dtype=torch.bool, device=grad_full.device)
    mask.scatter_(1, idx, True)
    off = grad_full[~mask]
    ok = bool((off == 0).all().item()) if off.numel() else True
    maxoff = off.abs().max().item() if off.numel() else 0.0
    record(case, name, ok, f"max|off-idx|={maxoff:.3e} ({int((~mask).sum())} rows)")


def check_dispatch(case, calls):
    record(case, "dispatch", calls == 1, f"fused custom-op calls={calls} (expected exactly 1)")


def check_abs(case, name, got, ref, atol=INT_ATOL, rtol=INT_RTOL):
    g, r = got.detach().float(), ref.detach().float()
    maxdiff = (g - r).abs().max().item() if r.numel() else 0.0
    ok = torch.allclose(g, r, atol=atol, rtol=rtol)
    record(case, name, ok, f"max|diff|={maxdiff:.3e} (ref max {r.abs().max().item():.3e})")


# ---------------------------------------------------------------------------
# Eager v2 reference (dtype-generic: bf16/fp32 leaves reproduce the module's
# eager pipeline cast-for-cast; fp64 leaves give the oracle).
# ---------------------------------------------------------------------------


def reference_alignment_and_budget(q, k, q_lin, k_lin, logf, rz, idx, linear_scale, threshold):
    from fla.ops.ark.routing import logit_threshold
    from tests.ops.auxiliary_reference import mix_vs_quadratic_KL, log_zero_absent

    B, T, Hq, D = q.shape
    Hkv = k.shape[2]
    assert Hq % Hkv == 0
    G = Hq // Hkv
    Qn = idx.shape[1]
    Dl = q_lin.shape[-1]
    dev = q.device
    bidx = torch.arange(B, device=dev)[:, None]
    causal_mask = (
        torch.arange(T, device=dev)[None, None, :, None, None]
        <= idx[:, :, None, None, None]
    )
    neg_inf = torch.finfo(q.dtype).min
    # decay inherits logf's dtype: fp32 for the bf16 path (the module's
    # .float() is a no-op there), fp64 for the oracle.
    decay = (
        logf[bidx, idx].reshape(B, Qn, Hkv, G).unsqueeze(2)
        - logf.reshape(B, T, Hkv, G).unsqueeze(1)
    )
    q_sel = q[bidx, idx].reshape(B, Qn, Hkv, G, D)
    logits_att = torch.einsum("bqhgd,bthd->bqthg", q_sel, k) / math.sqrt(D)
    logits_att = torch.where(causal_mask, logits_att + decay, neg_inf)
    if k_lin.shape[2] == Hq:
        k_lin_g = k_lin.reshape(B, T, Hkv, G, Dl)
    elif k_lin.shape[2] == Hkv:
        k_lin_g = k_lin.unsqueeze(3).expand(B, T, Hkv, G, Dl)
    else:
        raise ValueError(f"bad k_lin heads {k_lin.shape[2]}")
    q_lin_sel = q_lin[bidx, idx].reshape(B, Qn, Hkv, G, Dl)
    # eps-free contract: exact -inf absent mass, -inf masked fill (was:
    # safe_log + dtype-min fill).
    logits_lin = log_zero_absent(
        torch.einsum("bqhgd,bthgd->bqthg", q_lin_sel, k_lin_g) * float(linear_scale)
    )
    logits_lin = torch.where(causal_mask, logits_lin + decay, float("-inf"))
    z = rz if rz.dtype == torch.float64 else rz.float()
    p_softmax = z.sigmoid().unsqueeze(1).unsqueeze(-1)
    p_linear = (-z).sigmoid().unsqueeze(1).unsqueeze(-1)
    alignment = mix_vs_quadratic_KL(p_softmax, p_linear, logits_att, logits_lin)
    hard_linear = (z <= logit_threshold(threshold)).to(z.dtype)
    soft_linear = (-z).sigmoid()
    linear_sum = (soft_linear + (hard_linear - soft_linear).detach()).reshape(B, -1).sum(dim=1)
    return alignment, linear_sum


def combine(align, lsum, mode):
    # lsum is per sample. Reduce over the batch for backward.
    if mode == "both":
        return align + LS_COEF * lsum.sum()
    if mode == "align":
        return align
    if mode == "budget":
        return LS_COEF * lsum.sum()
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def make_inputs(B, T, Hq, Hkv, Qn, D, Dl, *, klin_heads, threshold, decay_scale,
                dup_idx, seed):
    torch.manual_seed(seed)
    dev = "cuda"
    bf16 = torch.bfloat16
    q = torch.randn(B, T, Hq, D, device=dev).to(bf16)
    k = torch.randn(B, T, Hkv, D, device=dev).to(bf16)
    # positive-leaning linear features; sparse element zeros plus whole-row
    # zeros so some dot products are exactly 0 (engages the exact
    # absent-mass gate: v == 0 -> -inf log-mass, zero grad by algebra).
    q_lin = torch.rand(B, T, Hq, Dl, device=dev).to(bf16)
    q_lin[torch.rand_like(q_lin.float()) < 0.05] = 0.0
    k_lin = torch.rand(B, T, klin_heads, Dl, device=dev).to(bf16)
    k_lin[torch.rand_like(k_lin.float()) < 0.05] = 0.0
    k_lin[:, 5:9] = 0.0  # zero key rows -> zero products at valid columns
    logf = (-torch.rand(B, T, Hq, device=dev) * decay_scale).cumsum(dim=1).float()
    rs = torch.rand(B, T, Hkv, device=dev).to(bf16)
    # Pin a few scores exactly AT the threshold (0.5 / 1.0 are exact in bf16):
    # the <= vs < direction moves linear_sum by >= 8 if implemented wrong.
    rs[0, :4, 0] = threshold
    rs[1, :4, 1] = threshold
    idx = torch.randint(0, T, (B, Qn), device=dev, dtype=torch.int64)
    if dup_idx:
        idx[0, 1] = idx[0, 0]  # forced duplicate -> atomic scatter collision
        if Qn > 3:
            idx[0, 3] = idx[0, 0]
    # Zero one GATHERED q_lin row in batch 1 (query-side absent-mass gate:
    # the whole sampled row has v == 0, so the row's lin branch is absent and
    # the mixture reduces to pure softmax per the eps-free contract) while
    # the batch-0 duplicates keep nonzero rows so the dup atomics stay live.
    q_lin[1, idx[1, 0]] = 0.0
    return dict(q=q, k=k, q_lin=q_lin, k_lin=k_lin, logf=logf, rz=rs.float().logit().to(bf16)), idx


def make_leaves(base, *, double=False):
    out = {}
    for nm, t in base.items():
        tt = t.detach().clone()
        if double:
            tt = tt.double()
        out[nm] = tt.requires_grad_(True)
    return out


# ---------------------------------------------------------------------------
# Kernel-level case: fused wrapper vs fp64 oracle, bf16 eager envelope
# ---------------------------------------------------------------------------


def run_case(
    *,
    precision_policy,
    name,
    Qn,
    klin_layout,
    threshold,
    dup_idx=False,
    decay_scale=0.05,
    mode="both",
    seed,
    linear_scale=0.37,
    B=2,
    T=512,
    Hq=8,
    Hkv=2,
    D=64,
    Dl=32,
    execution=None,
):
    from fla.ops.ark.auxiliary.alignment_budget import materialized_feature_alignment_and_budget

    kh = Hq if klin_layout == "hq" else Hkv
    print(f"{name} [B={B} T={T} Hq={Hq} Hkv={Hkv} Qn={Qn} D={D} Dl={Dl} "
          f"klin={klin_layout} thr={threshold} decay={decay_scale} dup={dup_idx} bwd={mode}]")
    base, idx = make_inputs(B, T, Hq, Hkv, Qn, D, Dl, klin_heads=kh,
                            threshold=threshold, decay_scale=decay_scale,
                            dup_idx=dup_idx, seed=seed)
    assert idx.dtype == torch.int64

    def run_path(kind, *, use_execution=True):
        lv = make_leaves(base, double=(kind == "oracle"))
        if kind == "fused":
            def operation(q, k, q_lin, k_lin, logf, router_logits):
                return materialized_feature_alignment_and_budget(
                    q, k, q_lin, k_lin, logf, idx, float(linear_scale), float(threshold),
                    router_logits=router_logits,
                )
            inputs = tuple(lv[name] for name in ("q", "k", "q_lin", "k_lin", "logf", "rz"))
            run = execution.operator(operation, inputs) if execution is not None and use_execution else operation
            align, lsum = run(*inputs)
        else:
            align, lsum = reference_alignment_and_budget(
                lv["q"], lv["k"], lv["q_lin"], lv["k_lin"], lv["logf"], lv["rz"],
                idx, linear_scale, threshold,
            )
        combine(align, lsum, mode).backward()
        grads = {
            nm: (t.grad.detach().clone() if t.grad is not None else torch.zeros_like(t))
            for nm, t in lv.items()
        }
        return align.detach(), lsum.detach(), grads

    o_align, o_lsum, o_g = run_path("oracle")
    e_align, e_lsum, e_g = run_path("eager")
    with auxiliary_dispatch_spy() as dispatch:
        f_align, f_lsum, f_g = run_path("fused", use_execution=False)
        c_after = auxiliary_dispatch_count(dispatch)
    # Observe eager dispatch separately; compilation is checked through its graph.
    if execution is not None:
        f_align, f_lsum, f_g = run_path("fused")
        if execution.compiled:
            execution.assert_operator("ark.fused_aux_v2_fwd")

    check_env(name, "alignment", f_align, e_align, o_align, precision_policy)
    check_count(name, f_lsum, o_lsum)
    for nm in ("q", "k", "q_lin", "k_lin", "logf", "rz"):
        check_env(name, f"d_{nm}", f_g[nm], e_g[nm], o_g[nm], precision_policy)
    if mode != "budget":
        # the scattered full-shape grads must be untouched off the sampled rows
        check_offidx_zero(name, "d_q offidx", f_g["q"], idx)
        check_offidx_zero(name, "d_q_lin offidx", f_g["q_lin"], idx)
    check_dispatch(name, c_after)
    print()


def _make_kernel_cases():
    cases = []
    seed = 1
    for query_count in (1, 16):
        for layout in ("hq", "hkv"):
            for threshold in (0.5, 1.0):
                cases.append(
                    dict(
                        name=f"v2-q{query_count}-{layout}-thr{threshold}",
                        Qn=query_count,
                        klin_layout=layout,
                        threshold=threshold,
                        seed=seed,
                    )
                )
                seed += 1
    cases.append(
        dict(
            name="v2-dup-idx-strong-decay",
            Qn=16,
            klin_layout="hq",
            threshold=0.5,
            dup_idx=True,
            decay_scale=6.0,
            seed=seed,
        )
    )
    seed += 1
    cases.append(
        dict(
            name="v2-align-only-bwd",
            Qn=16,
            klin_layout="hkv",
            threshold=0.5,
            mode="align",
            seed=seed,
        )
    )
    seed += 1
    cases.append(
        dict(
            name="v2-budget-only-bwd",
            Qn=16,
            klin_layout="hq",
            threshold=0.5,
            mode="budget",
            dup_idx=True,
            seed=seed,
        )
    )
    seed += 1
    cases.append(
        dict(
            name="v2-single-group-direct-cast",
            Qn=4,
            klin_layout="hkv",
            threshold=0.5,
            seed=seed,
            T=64,
            Hq=2,
            Hkv=2,
            D=32,
            Dl=16,
        )
    )
    return tuple(cases)


KERNEL_CASES = _make_kernel_cases()


@pytest.mark.parametrize(
    "case",
    KERNEL_CASES,
    ids=lambda case: case["name"],
)
def test_kernel_case(case, ark_execution, precision_policy):
    run_case(**case, execution=ark_execution, precision_policy=precision_policy)


def test_all_linear_all_relu_features_zero_extends_fused_alignment_and_vjp():
    """The exact ReLU zero-denominator state is a zero-valued, zero-VJP row."""

    from fla.ops.ark.auxiliary.alignment_budget import materialized_feature_alignment_and_budget

    B, T, Hq, Hkv, Qn, D, Dl = 1, 64, 4, 1, 2, 16, 16
    generator = torch.Generator(device="cuda").manual_seed(74021)
    q = torch.randn(
        (B, T, Hq, D),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    ).requires_grad_(True)
    k = torch.randn(
        (B, T, Hkv, D),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    ).requires_grad_(True)
    # These are the exact materialized outputs of ReLU for all-negative
    # preactivations.
    q_lin = torch.zeros(
        (B, T, Hq, Dl),
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    k_lin = torch.zeros(
        (B, T, Hkv, Dl),
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    logf = (
        -0.01
        * torch.arange(T, device="cuda", dtype=torch.float32)[None, :, None]
    ).expand(B, T, Hq).contiguous().requires_grad_(True)
    # A negative infinite logit routes every token to the linear path.
    router_logits = torch.full(
        (B, T, Hkv), -torch.inf,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    idx = torch.tensor([[T // 2 - 1, T - 1]], device="cuda", dtype=torch.int64)

    alignment, linear_sum = materialized_feature_alignment_and_budget(
        q,
        k,
        q_lin,
        k_lin,
        logf,
        idx,
        D**-0.5,
        0.5,
        router_logits=router_logits,
    )
    alignment.backward()

    torch.testing.assert_close(
        alignment,
        torch.zeros_like(alignment),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        linear_sum,
        torch.full_like(linear_sum, T * Hkv),
        rtol=0.0,
        atol=0.0,
    )
    for value in (q, k, q_lin, k_lin, logf, router_logits):
        assert value.grad is not None
        assert torch.isfinite(value.grad).all()
        assert torch.count_nonzero(value.grad) == 0


def test_production_tile_geometry_fits_device_resources_forward_and_backward(precision_policy):
    """Compile the production Qn/G/D/DL specialization without its large T/B."""

    from fla.ops.ark.auxiliary.alignment_budget import materialized_feature_alignment_and_budget

    # Qn=10 -> QB=16 and G=8 -> aggregate ROWS=128; D=Dl=128.  These
    # dimensions reproduce the production specialization that exceeded the
    # GB300 resource limits before v2 was decomposed into per-group launches.
    B, T, Hq, Hkv, Qn, D, Dl = 1, 33, 32, 4, 10, 128, 128
    generator = torch.Generator(device="cuda").manual_seed(74022)

    def normal(shape):
        return torch.randn(
            shape,
            generator=generator,
            device="cuda",
            dtype=torch.bfloat16,
        ).requires_grad_(True)

    q = normal((B, T, Hq, D))
    k = normal((B, T, Hkv, D))
    # Materialized ReLU features are nonnegative; keep this resource
    # regression away from the separately tested exact-zero semantic edge.
    q_lin = torch.rand(
        (B, T, Hq, Dl),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    k_lin = torch.rand(
        (B, T, Hkv, Dl),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    logf = (
        -0.01
        * torch.arange(T, device="cuda", dtype=torch.float32)[None, :, None]
    ).expand(B, T, Hq).contiguous().requires_grad_(True)
    router_logits = torch.randn(
        (B, T, Hkv),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    idx = torch.linspace(
        0,
        T - 1,
        Qn,
        device="cuda",
        dtype=torch.float32,
    ).round().to(torch.int64).reshape(B, Qn)

    alignment, linear_sum = materialized_feature_alignment_and_budget(
        q,
        k,
        q_lin,
        k_lin,
        logf,
        idx,
        D**-0.5,
        0.5,
        router_logits=router_logits,
    )
    budget_coefficient = 1.0 / (T * Hkv)
    gradients = torch.autograd.grad(
        alignment + budget_coefficient * linear_sum.sum(),
        (q, k, q_lin, k_lin, logf, router_logits),
    )

    assert torch.isfinite(alignment)
    assert torch.isfinite(linear_sum).all()
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) > 0

    def run_fresh_fused():
        leaves = tuple(
            value.detach().clone().requires_grad_(True)
            for value in (q, k, q_lin, k_lin, logf, router_logits)
        )
        fresh_alignment, fresh_linear_sum = materialized_feature_alignment_and_budget(
            *leaves[:4],
            leaves[4],
            idx,
            D**-0.5,
            0.5,
            router_logits=leaves[5],
        )
        fresh_gradients = torch.autograd.grad(
            fresh_alignment
            + budget_coefficient * fresh_linear_sum.sum(),
            leaves,
        )
        return fresh_alignment, fresh_linear_sum, fresh_gradients

    # The shared cross-group reductions are deliberately load/add/store in
    # fixed host-launch order.  Their outputs must therefore repeat bitwise;
    # dq/dq_lin are excluded because duplicate-index scatter is atomic.
    repeat_alignment, repeat_linear_sum, repeat_gradients = run_fresh_fused()
    assert torch.equal(alignment, repeat_alignment)
    assert torch.equal(linear_sum, repeat_linear_sum)
    assert torch.equal(gradients[1], repeat_gradients[1])  # dk
    assert torch.equal(gradients[5], repeat_gradients[5])  # drouter

    def run_reference(double):
        leaves = tuple(
            (
                value.detach().clone().double()
                if double
                else value.detach().clone()
            ).requires_grad_(True)
            for value in (q, k, q_lin, k_lin, logf, router_logits)
        )
        ref_alignment, ref_linear_sum = reference_alignment_and_budget(
            *leaves[:4],
            leaves[4],
            leaves[5],
            idx,
            D**-0.5,
            0.5,
        )
        ref_gradients = torch.autograd.grad(
            ref_alignment + budget_coefficient * ref_linear_sum.sum(),
            leaves,
        )
        return ref_alignment, ref_linear_sum, ref_gradients

    eager_alignment, eager_linear_sum, eager_gradients = run_reference(False)
    oracle_alignment, oracle_linear_sum, oracle_gradients = run_reference(True)
    case_name = "production-specialization"
    check_env(
        case_name,
        "alignment",
        alignment,
        eager_alignment,
        oracle_alignment,
        precision_policy,
    )
    check_count(case_name, linear_sum, oracle_linear_sum)
    for name, got, eager, oracle in zip(
        ("q", "k", "q_lin", "k_lin", "logf", "router"),
        gradients,
        eager_gradients,
        oracle_gradients,
    ):
        check_env(case_name, f"d_{name}", got, eager, oracle, precision_policy)


@pytest.mark.parametrize(
    ("dtype", "query_count", "groups", "attention_dim", "feature_dim", "supported"),
    (
        (torch.bfloat16, 10, 8, 128, 128, True),
        (torch.bfloat16, 64, 2, 128, 128, True),
        (torch.bfloat16, 65, 1, 128, 128, False),
        (torch.bfloat16, 10, 16, 128, 128, True),
        (torch.bfloat16, 10, 17, 128, 128, False),
        (torch.bfloat16, 10, 8, 129, 128, False),
        (torch.bfloat16, 10, 8, 128, 129, False),
        (torch.float32, 4, 4, 64, 64, True),
        (torch.float32, 10, 8, 64, 64, True),
        (torch.float32, 4, 4, 65, 64, False),
        (torch.float32, 4, 4, 64, 65, False),
    ),
)
def test_fused_aux_resource_safe_geometry_contract(
    dtype,
    query_count,
    groups,
    attention_dim,
    feature_dim,
    supported,
):
    from fla.ops.ark.auxiliary.alignment_budget import alignment_budget_kernel_geometry_supported

    assert (
        alignment_budget_kernel_geometry_supported(
            dtype,
            query_count,
            groups,
            attention_dim,
            feature_dim,
        )
        is supported
    )


def test_direct_fused_aux_rejects_resource_unsafe_geometry_before_launch():
    from fla.ops.ark.auxiliary.alignment_budget import materialized_feature_alignment_and_budget

    B, T, Hq, Hkv, Qn, D = 1, 2, 1, 1, 65, 16
    q = torch.zeros((B, T, Hq, D), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((B, T, Hkv, D), device="cuda", dtype=torch.bfloat16)
    q_lin = torch.ones_like(q)
    k_lin = torch.ones_like(k)
    logf = torch.zeros((B, T, Hq), device="cuda", dtype=torch.float32)
    router_logits = torch.full(
        (B, T, Hkv),
        0.0,
        device="cuda",
        dtype=torch.bfloat16,
    )
    idx = torch.arange(Qn, device="cuda", dtype=torch.int64).remainder(T)[None]

    with pytest.raises(ValueError, match="resource-safe Triton envelope"):
        materialized_feature_alignment_and_budget(
            q,
            k,
            q_lin,
            k_lin,
            logf,
            idx,
            D**-0.5,
            0.5,
            router_logits=router_logits,
        )


def test_auxloss_fused_max_groups_has_finite_relu_vjp():
    """The maximum supported group count has a finite fused VJP."""

    from fla.models.ark.ark_aux_loss import AuxLoss

    B, T, Hq, Hkv, Qn, D = 1, 8, 16, 1, 10, 16
    generator = torch.Generator(device="cuda").manual_seed(74023)

    def normal(shape):
        return torch.randn(
            shape,
            generator=generator,
            device="cuda",
            dtype=torch.bfloat16,
        ).requires_grad_(True)

    q = normal((B, T, Hq, D))
    k = normal((B, T, Hkv, D))
    q_preactivation = normal((B, T, Hq, D))
    k_preactivation = normal((B, T, Hkv, D))
    q_lin = torch.relu(q_preactivation)
    k_lin = torch.relu(k_preactivation)
    logf = (
        -0.01
        * torch.arange(T, device="cuda", dtype=torch.float32)[None, :, None]
    ).expand(B, T, Hq).contiguous().requires_grad_(True)
    router_logits = normal((B, T, Hkv))
    idx = torch.arange(Qn, device="cuda", dtype=torch.int64).remainder(T)[None]

    aux = AuxLoss(
        detach_inputs_for_aux_loss=False,
        num_aux_queries=Qn,
        feature_map="relu",
    ).to("cuda")
    with auxiliary_dispatch_spy() as dispatch:
        output = aux(
            q=q,
            k=k,
            q_feature=q_lin,
            k_feature=k_lin,
            logf_cumsum=logf,
            router_logits=router_logits,
            linear_scale=D**-0.5,
            idx_override=idx,
        )
        gradients = torch.autograd.grad(
            output["alignment"],
            (q, k, q_preactivation, k_preactivation, logf, router_logits),
        )

        assert (
            auxiliary_dispatch_count(dispatch)
            == 1
        )
    assert torch.isfinite(output["alignment"])
    for gradient in gradients:
        assert torch.isfinite(gradient).all()


def test_fused_logit_router_vjp_survives_opposed_branch_extremes():
    """BF16 score saturation plus opposed branch logits stays finite."""

    B, T, Hq, Hkv, Qn, D = 1, 4, 2, 1, 1, 16
    q_data = torch.zeros((B, T, Hq, D), device="cuda", dtype=torch.bfloat16)
    q_data[0, T - 1, 0] = 16.0
    q_data[0, T - 1, 1] = -16.0
    q = q_data.requires_grad_(True)
    k_data = torch.zeros((B, T, Hkv, D), device="cuda", dtype=torch.bfloat16)
    k_data[0, 0, 0] = -16.0
    k_data[0, 1, 0] = 16.0
    k = k_data.requires_grad_(True)
    linear_logits = torch.tensor(
        [[[[[1024.0, -1024.0]], [[-1024.0, 1024.0]], [[-1024.0, -1024.0]], [[-1024.0, -1024.0]]]]],
        device="cuda",
        dtype=torch.float32,
    ).reshape(B, Qn, T, Hkv, Hq // Hkv).requires_grad_(True)
    logf = torch.zeros((B, T, Hq), device="cuda", dtype=torch.float32, requires_grad=True)
    router_logits = torch.full(
        (B, T, Hkv),
        10.0,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    router_scores = torch.sigmoid(router_logits).detach()
    assert bool((router_scores == 1.0).all())
    idx = torch.tensor([[T - 1]], device="cuda", dtype=torch.int64)

    kl_row, _, _, _, _, linear_sum = torch.ops.ark.fused_aux_log_v2_fwd(
        q,
        k,
        linear_logits,
        logf,
        router_logits,
        idx,
        D**-0.5,
        0.5,
    )
    gradients = torch.autograd.grad(
        kl_row.mean() + linear_sum.sum() / (T * Hkv),
        (q, k, linear_logits, logf, router_logits),
    )
    assert torch.isfinite(kl_row).all()
    assert torch.isfinite(linear_sum).all()
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradients[-1]) > 0


def test_auxloss_logit_router_fused_matches_eager(precision_policy):
    """The public fused logit path matches its independent eager oracle."""

    from fla.models.ark.ark_aux_loss import AuxLoss

    generator = torch.Generator(device="cuda").manual_seed(1927)
    B, T, Hq, Hkv, D, Qn = 1, 16, 4, 1, 16, 3
    base = {
        "q": torch.randn((B, T, Hq, D), generator=generator, device="cuda"),
        "k": torch.randn((B, T, Hkv, D), generator=generator, device="cuda"),
        "q_log": torch.randn((B, T, Hq, D), generator=generator, device="cuda"),
        "k_log": torch.randn((B, T, Hkv, D), generator=generator, device="cuda"),
        "logf": (
            -0.05
            * torch.rand((B, T, Hq), generator=generator, device="cuda")
        ).cumsum(1),
        "router_logits": torch.randn(
            (B, T, Hkv), generator=generator, device="cuda"
        ),
    }
    base["router_logits"][0, 0, 0] = 10.0
    base["router_logits"][0, 1, 0] = -10.0
    idx = torch.tensor([[5, 11, 15]], device="cuda", dtype=torch.int64)
    aux = AuxLoss(
        detach_inputs_for_aux_loss=False,
        num_aux_queries=Qn,
        router_threshold=0.5,
        feature_map="exp",
    ).cuda()

    def run(fused, *, dtype=torch.float32):
        leaves = {
            name: value.detach().to(dtype).clone().requires_grad_(True)
            for name, value in base.items()
        }
        scores = torch.sigmoid(leaves["router_logits"])
        common = dict(
            q=leaves["q"],
            k=leaves["k"],
            q_feature=None,
            k_feature=None,
            q_feature_preactivation=leaves["q_log"],
            k_feature_preactivation=leaves["k_log"],
            logf_cumsum=leaves["logf"],
            router_logits=leaves["router_logits"],
            linear_scale=D**-0.5,
        )
        if fused:
            output = aux(idx_override=idx, **common)
            alignment = output["alignment"]
            linear_sum = output["linear_sum"]
        else:
            alignment = compute_alignment_eager(aux,idx=idx, **common)
            hard = (scores <= 0.5).to(scores.dtype)
            soft_linear = torch.sigmoid(-leaves["router_logits"])
            linear = soft_linear + (hard - soft_linear).detach()
            linear_sum = linear.reshape(B, -1).sum(dim=1)
        total = alignment + 0.17 * linear_sum.sum()
        gradients = torch.autograd.grad(total, tuple(leaves.values()))
        return alignment.detach(), linear_sum.detach(), gradients

    fused_alignment, fused_sum, fused_gradients = run(True)
    eager_alignment, eager_sum, eager_gradients = run(False)
    oracle, _, oracle_gradients = run(False, dtype=torch.float64)
    precision_policy.assert_close(fused_alignment.double(), oracle, kind="forward", baseline=eager_alignment)
    for actual, expected, baseline in zip(fused_gradients, oracle_gradients, eager_gradients):
        precision_policy.assert_close(actual.double(), expected, kind="backward", baseline=baseline)
    torch.testing.assert_close(
        fused_alignment, eager_alignment, rtol=3e-4, atol=1e-6
    )
    torch.testing.assert_close(fused_sum, eager_sum, rtol=0.0, atol=0.0)
    for fused_gradient, eager_gradient in zip(
        fused_gradients, eager_gradients
    ):
        assert torch.isfinite(fused_gradient).all()
        torch.testing.assert_close(
            fused_gradient,
            eager_gradient,
            rtol=3e-3,
            atol=3e-5,
        )


# ---------------------------------------------------------------------------
# Integration: fused implementation vs explicit eager reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "klin_layout", "seed_inputs", "seed_fwd"),
    (
        ("integration-hq", "hq", 31, 123),
        ("integration-hkv", "hkv", 32, 124),
    ),
)
def test_integration(precision_policy, *, name, klin_layout, seed_inputs, seed_fwd):
    from fla.models.ark.ark_aux_loss import AuxLoss

    B, T, Hq, Hkv, Qn, D, Dl = 2, 512, 8, 2, 6, 64, 32
    kh = Hq if klin_layout == "hq" else Hkv
    print(f"{name} [B={B} T={T} Hq={Hq} Hkv={Hkv} Qn={Qn} bf16 klin={klin_layout} "
          f"via AuxLoss.forward]")
    torch.manual_seed(seed_inputs)
    dev = "cuda"
    bf16 = torch.bfloat16
    q = torch.randn(B, T, Hq, D, device=dev, dtype=bf16).requires_grad_(True)
    k = torch.randn(B, T, Hkv, D, device=dev, dtype=bf16).requires_grad_(True)
    q_lin = torch.rand(B, T, Hq, Dl, device=dev, dtype=bf16).requires_grad_(True)
    k_lin = torch.rand(B, T, kh, Dl, device=dev, dtype=bf16).requires_grad_(True)
    logf = (-torch.rand(B, T, Hq, device=dev) * 0.05).cumsum(dim=1).detach().requires_grad_(True)
    rs0 = torch.rand(B, T, Hkv, device=dev).to(bf16)
    rs0[0, :4, 0] = 0.5  # exactly at router_threshold
    rz = rs0.float().logit().to(bf16).requires_grad_()
    leaves = dict(d_q=q, d_k=k, d_q_lin=q_lin, d_k_lin=k_lin, d_logf=logf, d_rz=rz)

    aux = AuxLoss(
        detach_inputs_for_aux_loss=False,
        num_aux_queries=Qn,
        router_threshold=0.5,
    ).to(dev)

    generator = torch.Generator(device=dev).manual_seed(seed_fwd)
    idx = torch.randint(0, T, (B, Qn), generator=generator, device=dev)

    def run(fused):
        for t in leaves.values():
            t.grad = None
        if fused:
            out = aux(
                q=q, k=k, q_feature=q_lin, k_feature=k_lin, logf_cumsum=logf,
                router_logits=rz, linear_scale=0.37, idx_override=idx,
            )
        else:
            alignment = compute_alignment_eager(aux,
                q=q, k=k, q_feature=q_lin, k_feature=k_lin,
                logf_cumsum=logf, router_logits=rz,
                linear_scale=0.37, idx=idx,
            )
            hard = (rz <= 0).float()
            soft = (-rz.float()).sigmoid()
            linear = soft + (hard - soft).detach()
            out = {
                "alignment": alignment,
                "linear_sum": linear.reshape(B, -1).sum(dim=1, dtype=torch.float32),
                "token_count": torch.full(
                    (B,), rz.numel() // B, device=dev, dtype=torch.float32
                ),
            }
        # linear_sum / token_count are per-sample [B]; pool over the batch
        # to the global fraction for this parity check (a single scalar).
        frac = out["linear_sum"].sum().float() / out["token_count"].sum().float()
        total = out["alignment"].float() + frac
        total.backward()
        grads = {n: t.grad.detach().clone() for n, t in leaves.items()}
        return out["alignment"].detach(), frac.detach(), total.detach(), grads

    align_e, frac_e, total_e, g_e = run(False)
    with auxiliary_dispatch_spy() as dispatch:
        align_f, frac_f, total_f, g_f = run(True)
        c1 = auxiliary_dispatch_count(dispatch)

    inputs = tuple(x.detach().double().requires_grad_() for x in leaves.values())
    alignment, count = reference_alignment_and_budget(*inputs, idx, 0.37, 0.5)
    fraction = count.sum() / rz.numel()
    total = alignment + fraction
    oracle_grads = torch.autograd.grad(total, inputs)
    for actual, expected, baseline in zip((align_f, frac_f, total_f),
                                          (alignment, fraction, total), (align_e, frac_e, total_e)):
        precision_policy.assert_close(actual.double(), expected, baseline=baseline, kind="forward")
    for key, expected in zip(leaves, oracle_grads):
        precision_policy.assert_close(g_f[key].double(), expected, baseline=g_e[key], kind="backward")

    # The spy proves the fused custom operator ran.
    check_dispatch(name, c1)
    check_abs(name, "alignment", align_f, align_e)
    check_abs(name, "linear_frac", frac_f, frac_e, atol=FRAC_ATOL, rtol=0.0)
    check_abs(name, "total", total_f, total_e, atol=TOTAL_ATOL, rtol=INT_RTOL)
    for n in leaves:
        check_abs(name, n, g_f[n], g_e[n])
    print()


def guarded(fn, **kwargs):
    label = kwargs.get("name", getattr(fn, "__name__", "check"))
    try:
        fn(**kwargs)
    except Exception as exc:  # noqa: BLE001 - report and keep going
        traceback.print_exc()
        FAILURES.append(f"{label}: exception: {type(exc).__name__}: {exc}")
        print(f"  {label}: exception ({type(exc).__name__})  FAIL\n")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "GPU required"

    for c in KERNEL_CASES:
        guarded(run_case, **c)

    guarded(test_integration, name="integration-hq", klin_layout="hq",
            seed_inputs=31, seed_fwd=123)
    guarded(test_integration, name="integration-hkv", klin_layout="hkv",
            seed_inputs=32, seed_fwd=124)

    print()
    if FAILURES:
        print(f"AUX KERNEL V2: {len(FAILURES)} FAILURES")
        for f in FAILURES[:30]:
            print("  -", f)
        sys.exit(1)
    print("AUX KERNEL V2: ALL OK")
