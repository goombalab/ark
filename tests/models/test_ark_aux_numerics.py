"""Ark aux numerics coverage."""

from __future__ import annotations

from tests.ops.auxiliary_test_utils import isolated_auxiliary_diagnostics
from tests.ops.auxiliary_reference import compute_alignment_eager

import math
import sys

import pytest
import torch
import torch.nn.functional as F

from fla.models.ark.ark_aux_loss import AuxLoss, _LOG_FEATURE_CODES
from tests.ops.auxiliary_reference import _LogFeatureLinearEager

# Stable EXP auxiliary alignment coverage.

# Eager eps-free aux alignment loss (mix_vs_quadratic_KL) vs an fp64 oracle.
#
# CPU-capable regression suite for the aux-eps-free contract
# (fla/models/ark/ark_aux_loss.py module docstring). Checks:
#
#   1. ONE-SIDED dp AT SATURATION — THE sticky-saturation regression test:
#      positions with p_linear == 0 exactly must receive a FINITE, NONZERO
#      d(alignment)/d(p_linear) equal to the exp(ll - mix)-form one-sided
#      derivative:  dp_l_t = (Sq * sigma_t - w_t) * exp(ll_t - mix_t).
#      Verified three ways: closed form in fp64, one-sided numerical
#      difference in fp64, and the fp32 autograd grad within rounding of the
#      fp64 one. The OLD clamped semantics (safe_log(p)) returned exact 0
#      here (gradient freeze; a frozen copy of the old math is run alongside
#      to document the change): a zero grad at the bind FAILS this test.
#   2. fp64 oracle for the full eager path: alignment value + ALL input grads
#      (q, k, q_lin, k_lin, logf_cumsum, router_scores) of a dtype-generic
#      replica (module math: mix_vs_quadratic_KL + log_zero_absent) in fp32 vs
#      fp64, on control / saturation / zeromass / steep-decay constructions
#      adapted from scripts/claude_aux_parity_probe.py.
#   3. Absent-mass algebra: v == 0 keys and all-absent rows give exactly zero
#      q_lin/k_lin grads (by algebra, not clamp); a fully lin-absent batch
#      reduces to the pure-softmax mixture (KL == 0, zero router grads); no
#      NaN/Inf anywhere.
# Run: python tests/models/test_ark_aux_numerics.py    (CPU is sufficient; the
#      same checks rerun on CUDA when available)
# Exits nonzero on any failure.

def _log_feature_linear_eager(q_log, k_log, linear_scale):
    return _LogFeatureLinearEager.apply(
        q_log,
        k_log,
        float(linear_scale),
        _LOG_FEATURE_CODES["exp"],
    )


def test_log_feature_linear_log_eager_exp_matches_fp64_value_and_vjp(precision_policy):
    generator = torch.Generator().manual_seed(48001)
    q_log = (
        3.0 * torch.randn((1, 3, 1, 2, 8), generator=generator)
    ).requires_grad_()
    k_log = (
        3.0 * torch.randn((1, 7, 1, 2, 8), generator=generator)
    ).requires_grad_()
    upstream = torch.randn((1, 3, 7, 1, 2), generator=generator)
    scale = 8**-0.5

    actual = _log_feature_linear_eager(q_log, k_log, scale)
    actual_gradients = torch.autograd.grad(
        torch.sum(actual * upstream),
        (q_log, k_log),
    )

    q64 = q_log.detach().double().requires_grad_()
    k64 = k_log.detach().double().requires_grad_()
    expected = (
        torch.logsumexp(
            q64[:, :, None] + k64[:, None],
            dim=-1,
        )
        + math.log(scale)
    )
    expected_gradients = torch.autograd.grad(
        torch.sum(expected * upstream.double()),
        (q64, k64),
    )

    torch.testing.assert_close(
        actual.double(),
        expected,
        rtol=2e-5,
        atol=2e-5,
    )
    low = torch.logsumexp(q_log[:, :, None] + k_log[:, None], -1) + math.log(scale)
    low_grads = torch.autograd.grad(low, (q_log, k_log), upstream)
    precision_policy.assert_close(actual.double(), expected, baseline=low, kind="forward")
    for got, want, baseline in zip(actual_gradients, expected_gradients, low_grads):
        precision_policy.assert_close(got.double(), want, baseline=baseline, kind="backward")
        assert torch.isfinite(got).all()
        torch.testing.assert_close(
            got.double(),
            want,
            rtol=5e-5,
            atol=5e-5,
        )


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.float16],
)
def test_log_feature_linear_log_eager_exp_disjoint_extrema_vjp_stays_finite(dtype, precision_policy):
    # The independent query/key maxima occupy different feature dimensions.
    # Their shifted dot is positive but subnormal in FP32, so a decomposed
    # log(dot) VJP materializes 1/dot=inf before the EXP Jacobian can cancel it.
    q_log = torch.tensor(
        [0.0, -100.0, -200.0, -200.0],
        dtype=dtype,
    ).reshape(1, 1, 1, 1, 4).requires_grad_()
    k_log = torch.tensor(
        [-100.0, 0.0, -200.0, -200.0],
        dtype=dtype,
    ).reshape(1, 1, 1, 1, 4).requires_grad_()

    actual = _log_feature_linear_eager(q_log, k_log, 1.0)
    dq, dk = torch.autograd.grad(actual.sum(), (q_log, k_log))

    q64 = q_log.detach().double().requires_grad_()
    k64 = k_log.detach().double().requires_grad_()
    expected = torch.logsumexp(q64[:, :, None] + k64[:, None], dim=-1)
    expected_dq, expected_dk = torch.autograd.grad(
        expected.sum(),
        (q64, k64),
    )

    assert torch.isfinite(actual).all()
    assert torch.isfinite(dq).all()
    assert torch.isfinite(dk).all()
    low = torch.logsumexp(q_log.float()[:, :, None] + k_log.float()[:, None], -1)
    low_grads = torch.autograd.grad(low.sum(), (q_log, k_log))
    precision_policy.assert_close(actual.double(), expected, baseline=low, kind="forward")
    for got, want, baseline in zip((dq, dk), (expected_dq, expected_dk), low_grads):
        precision_policy.assert_close(got.double(), want, baseline=baseline, kind="backward")
    torch.testing.assert_close(actual.double(), expected, rtol=0.0, atol=2e-2)
    torch.testing.assert_close(
        dq.double(), expected_dq, rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(
        dk.double(), expected_dk, rtol=2e-2, atol=2e-2
    )


def test_exp_aux_alignment_disjoint_extrema_is_finite():
    batch, tokens, h_kv, groups, dim = 1, 16, 1, 2, 8
    h_q = h_kv * groups
    generator = torch.Generator().manual_seed(48109)
    q = torch.randn(
        (batch, tokens, h_q, dim),
        generator=generator,
        dtype=torch.float32,
        requires_grad=True,
    )
    k = torch.randn(
        (batch, tokens, h_kv, dim),
        generator=generator,
        dtype=torch.float32,
        requires_grad=True,
    )
    q_log = torch.full((batch, tokens, h_q, dim), -200.0)
    k_log = torch.full((batch, tokens, h_kv, dim), -200.0)
    q_log[..., 0] = 0.0
    q_log[..., 1] = -100.0
    k_log[..., 0] = -100.0
    k_log[..., 1] = 0.0
    q_log.requires_grad_()
    k_log.requires_grad_()
    logf_cumsum = torch.zeros(
        (batch, tokens, h_q),
        dtype=torch.float32,
        requires_grad=True,
    )
    router_scores = torch.full(
        (batch, tokens, h_kv),
        0.5,
        dtype=torch.float32,
        requires_grad=True,
    )
    idx = torch.tensor([[3, 15]], dtype=torch.int64)
    aux = AuxLoss(num_aux_queries=idx.shape[1], feature_map="exp")
    loss = compute_alignment_eager(aux,
        q=q,
        k=k,
        q_feature=None,
        k_feature=None,
        q_feature_preactivation=q_log,
        k_feature_preactivation=k_log,
        logf_cumsum=logf_cumsum,
        router_scores=router_scores,
        linear_scale=dim**-0.5,
        idx=idx,
    )
    gradients = torch.autograd.grad(
        loss,
        (q, k, q_log, k_log, logf_cumsum, router_scores),
    )

    assert torch.isfinite(loss)
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradients[2]) > 0
    assert torch.count_nonzero(gradients[3]) > 0


@pytest.mark.parametrize("preactivation_peak", [45.0, 83.0])
def test_exp_aux_alignment_extreme_is_finite(preactivation_peak: float):
    batch, tokens, h_kv, groups, dim = 1, 16, 1, 2, 8
    h_q = h_kv * groups
    generator = torch.Generator().manual_seed(
        48010 + int(preactivation_peak)
    )
    q = torch.randn(
        (batch, tokens, h_q, dim),
        generator=generator,
        dtype=torch.float32,
        requires_grad=True,
    )
    k = torch.randn(
        (batch, tokens, h_kv, dim),
        generator=generator,
        dtype=torch.float32,
        requires_grad=True,
    )
    q_log = torch.full(
        (batch, tokens, h_q, dim),
        -20.0,
        dtype=torch.float32,
    )
    k_log = torch.full(
        (batch, tokens, h_kv, dim),
        -20.0,
        dtype=torch.float32,
    )
    q_log[..., 0] = preactivation_peak
    k_log[..., 0] = preactivation_peak
    q_log.requires_grad_()
    k_log.requires_grad_()
    q_feature = torch.exp(q_log)
    k_feature = torch.exp(k_log)
    assert torch.isfinite(q_feature).all()
    assert torch.isfinite(k_feature).all()
    assert torch.isinf(
        torch.sum(q_feature[0, 0, 0] * k_feature[0, 0, 0])
    )

    logf_cumsum = torch.zeros(
        (batch, tokens, h_q),
        dtype=torch.float32,
        requires_grad=True,
    )
    router_scores = torch.full(
        (batch, tokens, h_kv),
        0.5,
        dtype=torch.float32,
        requires_grad=True,
    )
    idx = torch.tensor([[3, 15]], dtype=torch.int64)
    aux = AuxLoss(num_aux_queries=idx.shape[1], feature_map="exp")
    loss = compute_alignment_eager(aux,
        q=q,
        k=k,
        q_feature=None,
        k_feature=None,
        q_feature_preactivation=q_log,
        k_feature_preactivation=k_log,
        logf_cumsum=logf_cumsum,
        router_scores=router_scores,
        linear_scale=dim**-0.5,
        idx=idx,
    )
    gradients = torch.autograd.grad(
        loss,
        (q, k, q_log, k_log, logf_cumsum, router_scores),
    )

    assert torch.isfinite(loss)
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradients[2]) > 0
    assert torch.count_nonzero(gradients[3]) > 0


@pytest.fixture(
    params=("cpu", "cuda") if torch.cuda.is_available() else ("cpu",),
)
def device(request):
    """Exercise the legacy oracle tests on every available backend."""

    return request.param


FAILURES = []


ORACLE_SCENARIOS = ("control", "saturation", "zeromass", "steep-decay")


@pytest.fixture
def _isolate_diagnostics_and_assert_records():
    cuda_devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with isolated_auxiliary_diagnostics(FAILURES, cuda_devices=cuda_devices):
        yield


RTOL = 2e-4


ATOL = 1e-7


def record(case, name, ok, detail=""):
    print(f"  {case}/{name}: {detail}  {'PASS' if ok else 'FAIL'}")
    if not ok:
        FAILURES.append(f"{case}/{name}: {detail}")


def check_close(case, name, got, oracle, rtol=RTOL, atol=ATOL):
    g = got.detach().double()
    o = oracle.detach().double()
    err = (g - o).abs().max().item() if o.numel() else 0.0
    scale = o.abs().max().item() if o.numel() else 0.0
    ok = math.isfinite(err) and err <= atol + rtol * scale
    record(case, name, ok, f"err={err:.3e} scale={scale:.3e}")


def reference_alignment(q, k, q_lin, k_lin, logf, rs, idx, linear_scale):
    from tests.ops.auxiliary_reference import mix_vs_quadratic_KL, log_zero_absent

    B, T, Hq, D = q.shape
    Hkv = k.shape[2]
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
    decay = (
        logf[bidx, idx].reshape(B, Qn, Hkv, G).unsqueeze(2)
        - logf.reshape(B, T, Hkv, G).unsqueeze(1)
    )
    q_sel = q[bidx, idx].reshape(B, Qn, Hkv, G, D)
    logits_att = torch.einsum("bqhgd,bthd->bqthg", q_sel, k) / math.sqrt(D)
    logits_att = torch.where(causal_mask, logits_att + decay, neg_inf)
    if k_lin.shape[2] == Hq:
        k_lin_g = k_lin.reshape(B, T, Hkv, G, Dl)
    else:
        k_lin_g = k_lin.unsqueeze(3).expand(B, T, Hkv, G, Dl)
    q_lin_sel = q_lin[bidx, idx].reshape(B, Qn, Hkv, G, Dl)
    logits_lin = log_zero_absent(
        torch.einsum("bqhgd,bthgd->bqthg", q_lin_sel, k_lin_g) * float(linear_scale)
    )
    logits_lin = torch.where(causal_mask, logits_lin + decay, float("-inf"))
    p_softmax = rs.unsqueeze(1).unsqueeze(-1)
    p_linear = (1.0 - rs).unsqueeze(1).unsqueeze(-1)
    return mix_vs_quadratic_KL(p_softmax, p_linear, logits_att, logits_lin)


def old_mix_vs_quadratic_KL(p_softmax, p_linear, logits_att, logits_lin):
    """Frozen copy of the PRE-contract clamped math (documentation only):
    safe_log(p) freezes the p-gradient at the simplex boundary and the -1e4
    clamp floors the tails. Used to demonstrate the semantics change."""
    def safe_log(x):
        return torch.log(x.clamp_min(torch.finfo(x.dtype).tiny))

    def kl(x, y):
        return F.kl_div(x, y, reduction="none", log_target=True)

    mix_neg_inf = -1e4
    log_quad_probs = F.log_softmax(logits_att.detach(), dim=2).clamp(min=mix_neg_inf)
    log_att_probs = F.log_softmax(logits_att, dim=2).clamp(min=mix_neg_inf)
    log_lin_probs = (
        logits_lin - torch.logsumexp(logits_lin, dim=2, keepdim=True)
    ).clamp(min=mix_neg_inf)
    mix_logp = torch.logaddexp(
        safe_log(p_softmax) + log_att_probs,
        safe_log(p_linear) + log_lin_probs,
    )
    mix_logp = mix_logp - torch.logsumexp(mix_logp, dim=2, keepdim=True)
    return kl(mix_logp, log_quad_probs).sum(dim=2).mean()


@pytest.mark.usefixtures('_isolate_diagnostics_and_assert_records')
def test_one_sided_dp(device, precision_policy):
    from tests.ops.auxiliary_reference import mix_vs_quadratic_KL

    case = f"one-sided-dp[{device}]"
    print(case)
    # [B=1, Qn=1, T=3, Hkv=1, G=1]; key 0 is saturated (p_l = 0 exactly),
    # keys 1..2 keep mixed routing so the row mixture differs from quad and
    # the one-sided derivative is nonzero.
    att64 = torch.tensor([0.2, -0.4, 0.1], dtype=torch.float64, device=device).view(1, 1, 3, 1, 1)
    lin64 = torch.tensor([-0.7, -1.6, -1.1], dtype=torch.float64, device=device).view(1, 1, 3, 1, 1)
    ps_vals = [1.0, 0.7, 0.4]
    pl_vals = [0.0, 0.3, 0.6]

    # closed form (fp64): dp_l_t = (Sq*sigma_t - w_t) * exp(ll_t - mix_t)
    la = F.log_softmax(att64.squeeze(), dim=0)
    ll = lin64.squeeze() - torch.logsumexp(lin64.squeeze(), dim=0)
    psq = torch.tensor(ps_vals, dtype=torch.float64, device=device)
    plq = torch.tensor(pl_vals, dtype=torch.float64, device=device)
    mix = torch.log(psq * la.exp() + plq * ll.exp())
    Z = torch.logsumexp(mix, dim=0)
    w = la.exp()
    dmix = w.sum() * (mix - Z).exp() - w
    dp_l_closed = dmix * (ll - mix).exp()
    dp_s_closed = dmix * (la - mix).exp()

    grads = {}
    for dt in (torch.float64, torch.float32):
        ps = torch.tensor(ps_vals, dtype=dt, device=device).view(1, 1, 3, 1, 1).requires_grad_(True)
        pl = torch.tensor(pl_vals, dtype=dt, device=device).view(1, 1, 3, 1, 1).requires_grad_(True)
        loss = mix_vs_quadratic_KL(ps, pl, att64.to(dt), lin64.to(dt))
        loss.backward()
        grads[dt] = (ps.grad.flatten(), pl.grad.flatten())
        tag = "fp64" if dt == torch.float64 else "fp32"
        finite = torch.isfinite(pl.grad).all().item()
        nonzero = pl.grad.flatten()[0].item() != 0.0
        record(case, f"{tag} dp_l finite+NONZERO at p_l=0", finite and nonzero,
               f"dp_l[0]={pl.grad.flatten()[0].item():.6e}")
    for actual, target, base in zip(grads[torch.float64], (dp_s_closed, dp_l_closed), grads[torch.float32]):
        precision_policy.assert_close(actual, target, baseline=base, kind="backward")
    check_close(case, "fp64 dp_l vs closed form", grads[torch.float64][1], dp_l_closed,
                rtol=1e-12, atol=1e-15)
    check_close(case, "fp64 dp_s vs closed form", grads[torch.float64][0], dp_s_closed,
                rtol=1e-12, atol=1e-15)
    check_close(case, "fp32 dp_l vs fp64", grads[torch.float32][1], grads[torch.float64][1],
                rtol=1e-5, atol=1e-9)

    # one-sided numerical difference in fp64 along the saturated coordinate
    def f(pl0):
        pl_v = torch.tensor([pl0, pl_vals[1], pl_vals[2]], dtype=torch.float64,
                            device=device).view(1, 1, 3, 1, 1)
        ps_v = torch.tensor(ps_vals, dtype=torch.float64, device=device).view(1, 1, 3, 1, 1)
        from tests.ops.auxiliary_reference import mix_vs_quadratic_KL as mvk
        return mvk(ps_v, pl_v, att64, lin64).item()

    h = 1e-7
    num = (f(h) - f(0.0)) / h
    ana = grads[torch.float64][1][0].item()
    ok = abs(num - ana) <= 1e-4 * max(abs(ana), 1e-12)
    record(case, "fp64 one-sided numdiff", ok, f"numeric={num:.9e} autograd={ana:.9e}")

    # the OLD clamped math froze this gradient to exact 0 (documentation)
    ps = torch.tensor(ps_vals, dtype=torch.float32, device=device).view(1, 1, 3, 1, 1).requires_grad_(True)
    pl = torch.tensor(pl_vals, dtype=torch.float32, device=device).view(1, 1, 3, 1, 1).requires_grad_(True)
    old_mix_vs_quadratic_KL(ps, pl, att64.float(), lin64.float()).backward()
    record(case, "old semantics froze dp_l (info)", pl.grad.flatten()[0].item() == 0.0,
           f"old dp_l[0]={pl.grad.flatten()[0].item():.3e} (frozen) vs new "
           f"{grads[torch.float32][1][0].item():.3e}")
    print()


@pytest.mark.usefixtures('_isolate_diagnostics_and_assert_records')
def test_logit_space_router_vjp_survives_bf16_probability_saturation(device, precision_policy):
    """Opposed branch supports must not create an endpoint score VJP NaN."""

    from tests.ops.auxiliary_reference import mix_logits_vs_quadratic_KL

    case = f"logit-vjp-saturation[{device}]"
    # Two query rows place their attention and linear distributions on
    # opposite keys.  z=10 rounds sigmoid(z) to exactly 1 in BF16, while the
    # exact linear weight sigmoid(-z) is still live and representable in log
    # space.  This is the combination the old score-space tests never joined.
    att = torch.tensor(
        (
            [[-1024.0], [1024.0], [-1024.0]],
            [[1024.0], [-1024.0], [-1024.0]],
        ),
        device=device,
    ).reshape(1, 2, 3, 1, 1)
    lin = torch.tensor(
        (
            [[1024.0], [-1024.0], [-1024.0]],
            [[-1024.0], [1024.0], [-1024.0]],
        ),
        device=device,
    ).reshape(1, 2, 3, 1, 1)

    z = torch.full(
        (1, 3, 1),
        10.0,
        dtype=torch.bfloat16,
        device=device,
        requires_grad=True,
    )
    assert bool((torch.sigmoid(z) == 1.0).all())
    loss = mix_logits_vs_quadratic_KL(z, att, lin)
    loss.backward()
    finite_nonzero = bool(torch.isfinite(z.grad).all() and torch.count_nonzero(z.grad))
    record(
        case,
        "BF16 saturated-logit VJP finite+nonzero",
        finite_nonzero,
        f"loss={float(loss):.6e} max|dz|={float(z.grad.float().abs().max()):.6e}",
    )

    z64 = torch.full(
        (1, 3, 1), 10.0, dtype=torch.float64, device=device, requires_grad=True
    )
    loss64 = mix_logits_vs_quadratic_KL(z64, att.double(), lin.double())
    loss64.backward()
    low_z = z.detach().float().requires_grad_()
    low = mix_logits_vs_quadratic_KL(low_z, att, lin)
    low_grad, = torch.autograd.grad(low, low_z)
    precision_policy.assert_close(loss.double(), loss64, baseline=low, kind="forward")
    precision_policy.assert_close(z.grad.double(), z64.grad, baseline=low_grad.to(z.dtype), kind="backward")
    check_close(case, "loss vs fp64", loss, loss64, rtol=2e-4, atol=1e-7)
    check_close(case, "dlogit vs fp64", z.grad, z64.grad, rtol=8e-3, atol=2e-5)
    print()


def make_scenario(name, device, seed=20260710):
    g = torch.Generator(device="cpu").manual_seed(seed)
    B, T, Hq, Hkv, D, Dl, Qn = 2, 128, 8, 2, 32, 32, 6
    td = {
        "q": torch.randn(B, T, Hq, D, generator=g),
        "k": torch.randn(B, T, Hkv, D, generator=g),
        # 1+elu-style strictly positive feature maps
        "q_lin": F.elu(torch.randn(B, T, Hq, Dl, generator=g)) + 1.0,
        "k_lin": F.elu(torch.randn(B, T, Hkv, Dl, generator=g)) + 1.0,
    }
    steps = -0.05 - 0.10 * torch.rand(B, T, Hq, generator=g)
    td["logf_cumsum"] = steps.cumsum(dim=1).float()
    td["router_scores"] = torch.sigmoid(0.75 * torch.randn(B, T, Hkv, generator=g))
    idx = torch.stack([torch.randperm(T, generator=g)[:Qn] for _ in range(B)]).long()
    bind = {}

    if name == "saturation":
        m = torch.zeros(B, T, Hkv, dtype=torch.bool)
        m[0, 32:64, :] = True
        m[1, 16:48, 1] = True
        rs = td["router_scores"].clone()
        rs[m] = 1.0  # p_linear = 1 - rs == 0 exactly
        td["router_scores"] = rs
        bind["rs_mask"] = m
    elif name == "zeromass":
        td["q_lin"] = F.relu(torch.randn(B, T, Hq, Dl, generator=g)) + 0.05
        td["k_lin"] = F.relu(torch.randn(B, T, Hkv, Dl, generator=g)) + 0.05
        km = torch.zeros(B, T, dtype=torch.bool)
        km[0, 50:70] = True
        km[1, 5:25] = True
        td["k_lin"][km] = 0.0
        qm = torch.zeros(B, T, dtype=torch.bool)
        for b in range(B):
            qm[b, idx[b, 0]] = True   # whole sampled row absent
            qm[b, idx[b, 1]] = True
        td["q_lin"][qm] = 0.0
        bind["klin_rows"] = km
        bind["qlin_rows"] = qm
    elif name == "steep-decay":
        G_ = Hq // Hkv
        steps = -0.05 - 0.10 * torch.rand(B, T, Hq, generator=g)
        steps[:, :, :G_] = -(70.0 + 20.0 * torch.rand(B, T, G_, generator=g))
        td["logf_cumsum"] = steps.cumsum(dim=1).float()
        idx = torch.stack(
            [100 + torch.randperm(T - 100, generator=g)[:Qn] for _ in range(B)]
        ).long()
    elif name != "control":
        raise ValueError(name)

    td = {k_: v_.to(device) for k_, v_ in td.items()}
    return td, idx.to(device), bind


def run_oracle_case(name, device, linear_scale=32 ** -0.5):
    case = f"oracle[{name}][{device}]"
    print(case)
    td, idx, bind = make_scenario(name, device)

    def run(double):
        leaves = {}
        for nm, t in td.items():
            tt = t.detach().clone()
            if double:
                tt = tt.double()
            leaves[nm] = tt.requires_grad_(True)
        loss = reference_alignment(
            leaves["q"], leaves["k"], leaves["q_lin"], leaves["k_lin"],
            leaves["logf_cumsum"], leaves["router_scores"], idx, linear_scale,
        )
        loss.backward()
        grads = {nm: t.grad.detach().clone() for nm, t in leaves.items()}
        return loss.detach(), grads

    o_loss, o_g = run(double=True)
    f_loss, f_g = run(double=False)

    finite = torch.isfinite(f_loss).item() and all(
        torch.isfinite(t).all().item() for t in f_g.values()
    )
    record(case, "fp32 finite", finite, f"loss={float(f_loss):.6e}")
    check_close(case, "loss", f_loss, o_loss)
    for nm in td:
        check_close(case, f"d_{nm}", f_g[nm], o_g[nm])

    if name == "saturation":
        m = bind["rs_mask"].to(device)
        gmax32 = f_g["router_scores"][m].abs().max().item()
        gmax64 = o_g["router_scores"][m].abs().max().item()
        record(case, "drs at p_l==0 bind NONZERO", gmax32 > 0.0 and gmax64 > 0.0,
               f"fp32 max={gmax32:.3e} fp64 max={gmax64:.3e}")
    if name == "zeromass":
        km, qm = bind["klin_rows"].to(device), bind["qlin_rows"].to(device)
        z32 = (f_g["k_lin"][km] == 0).all().item() and (f_g["q_lin"][qm] == 0).all().item()
        z64 = (o_g["k_lin"][km] == 0).all().item() and (o_g["q_lin"][qm] == 0).all().item()
        record(case, "absent-mass grads EXACTLY zero", z32 and z64,
               f"fp32={z32} fp64={z64}")
    print()


@pytest.mark.usefixtures('_isolate_diagnostics_and_assert_records')
@pytest.mark.parametrize("scenario", ORACLE_SCENARIOS)
def test_full_path_matches_fp64_oracle(device, scenario):
    run_oracle_case(scenario, device)


@pytest.mark.usefixtures('_isolate_diagnostics_and_assert_records')
def test_all_absent_pure_softmax(device, precision_policy):
    """A fully lin-absent batch (q_lin == 0 everywhere) must reduce to the
    PURE-SOFTMAX MIXTURE of the contract: mix_k = log(p_s) + la_k exactly
    (p_s still weights per key; the LIN TERM is the exact algebraic zero).
    Checked against an independent softmax(la + log p_s) reference, with
    d/dp_l == 0 EXACTLY by algebra (the masked limit) at the function level,
    and exactly-zero q_lin/k_lin grads at the path level."""
    from tests.ops.auxiliary_reference import mix_vs_quadratic_KL

    case = f"all-absent[{device}]"
    print(case)
    td, idx, _ = make_scenario("control", device)

    # -- function level: logits_lin = -inf everywhere; dp_l == 0 exactly --
    B, Qn, T, Hkv, G = 1, 2, 32, 1, 1
    gen = torch.Generator(device="cpu").manual_seed(7)
    att = torch.randn(B, Qn, T, Hkv, G, generator=gen).to(device)
    lin = torch.full((B, Qn, T, Hkv, G), float("-inf"), device=device)
    rs = torch.rand(B, 1, T, Hkv, 1, generator=gen).to(device)
    ps = rs.clone().requires_grad_(True)
    pl = (1 - rs).clone().requires_grad_(True)
    loss = mix_vs_quadratic_KL(ps, pl, att, lin)
    loss.backward()
    # independent pure-softmax-mixture reference
    la = F.log_softmax(att, dim=2)
    mix = la + torch.log(rs)
    mix = mix - torch.logsumexp(mix, dim=2, keepdim=True)
    ref = (la.exp() * (la - mix)).sum(dim=2).mean()
    la64 = att.double().log_softmax(dim=2)
    mix64 = (la64 + rs.double().log()).log_softmax(dim=2)
    oracle = (la64.exp() * (la64 - mix64)).sum(dim=2).mean()
    precision_policy.assert_close(loss.double(), oracle, baseline=ref, kind="forward")
    check_close(case, "KL == pure-softmax-mixture ref", loss, ref)
    record(case, "dp_l == 0 EXACTLY by algebra", (pl.grad == 0).all().item(),
           f"max|dp_l|={pl.grad.abs().max().item():.3e}")
    record(case, "dp_s finite", torch.isfinite(ps.grad).all().item(),
           f"max|dp_s|={ps.grad.abs().max().item():.3e}")

    # -- path level: exactly-zero q_lin/k_lin grads, everything finite --
    td = dict(td)
    td["q_lin"] = torch.zeros_like(td["q_lin"])
    leaves = {nm: t.detach().clone().requires_grad_(True) for nm, t in td.items()}
    loss = reference_alignment(
        leaves["q"], leaves["k"], leaves["q_lin"], leaves["k_lin"],
        leaves["logf_cumsum"], leaves["router_scores"], idx, 32 ** -0.5,
    )
    loss.backward()
    record(case, "zero q_lin/k_lin grads", (leaves["q_lin"].grad == 0).all().item()
           and (leaves["k_lin"].grad == 0).all().item(), "")
    record(case, "finite", torch.isfinite(loss).item()
           and all(torch.isfinite(t.grad).all().item() for t in leaves.values()),
           f"loss={float(loss):.6e}")
    print()


if __name__ == "__main__":
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    torch.set_float32_matmul_precision("highest")
    for dev in devices:
        test_one_sided_dp(dev)
        test_logit_space_router_vjp_survives_bf16_probability_saturation(dev)
        for scen in ORACLE_SCENARIOS:
            run_oracle_case(scen, dev)
        test_all_absent_pure_softmax(dev)

    print()
    if FAILURES:
        print(f"AUX EPS-FREE (eager): {len(FAILURES)} FAILURES")
        for f in FAILURES[:30]:
            print("  -", f)
        sys.exit(1)
    print("AUX EPS-FREE (eager): ALL OK")
