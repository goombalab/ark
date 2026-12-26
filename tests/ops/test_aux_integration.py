"""Aux integration coverage."""

from tests.ops.auxiliary_reference import compute_alignment_eager

from tests.ops.auxiliary_test_utils import (
    auxiliary_dispatch_spy, auxiliary_dispatch_count, isolated_auxiliary_diagnostics,
)
import math
import sys

import pytest
import torch
import torch.nn.functional as F

from fla.models.ark.ark_aux_loss import AuxLoss
from fla.ops.ark.auxiliary import alignment_budget
from fla.utils import device

# Kernel-vs-eager parity at the epsilon-guard bind points under the
# EPS-FREE semantics (aux-eps-free contract; ark_aux_loss.py module
# docstring), adapting the constructions of
# ~/storage/ark/scripts/claude_aux_parity_probe.py into gated tests.
#
# Phase-1 (job 1724462) verified fused == eager at these bind points under the
# OLD clamped semantics; this suite re-establishes the gate under the new
# contract, where the bind subsets now carry REAL gradients — so unlike the
# probe, the bind subsets are INCLUDED in the gated comparison:
#
#   saturation  sigmoid rounds to one in FP32 on a controlled subset.
#               The logits path retains the small linear weight and gradient.
#   zeromass    exact-zero q_lin/k_lin rows -> linear mass v == 0.  Both paths
#               must produce EXACTLY zero q_lin/k_lin grads on the bind rows
#               (zero by algebra, not clamp) and match elsewhere.
#   neg1e4      steep decay pushing normalized log-probs far below the old
#               -1e4 clamp.  Full-range tails now: parity gated everywhere.
#   control     healthy inputs; tolerance calibration.
#
# Also REPORTED (not gated): the old-vs-new eager delta per input tensor,
# using a frozen copy of the old clamped math — documents the semantics
# change the aux-eps campaign ships (blend-campaign rule: never re-scope
# silently).
#
# Gates per scenario: alignment value (rel 1e-4), linear_sum (abs < 0.5),
# every gradient entry |fused - eager| <= ATOL + RTOL*|eager| (RTOL=1e-4,
# ATOL=1e-8, fp32 inputs), fused determinism (two runs bitwise equal), fused
# engagement through test-side custom-op spies.
#
# Run: python tests/ops/test_aux_integration.py   (single GPU required)
# Exits nonzero on any failure.

# Detached auxiliary inputs must skip their VJPs without changing router gradients.

# Shared KV decay must match explicit query-head expansion, including VJPs.

FAILURES = []


RTOL = 1e-4


ATOL = 1e-8


INPUT_NAMES = ["q", "k", "q_lin", "k_lin", "logf_cumsum", "router_logits"]


SCENARIOS = ("control", "saturation", "zeromass", "neg1e4")


@pytest.fixture
def _isolate_eager_path_and_assert_records(monkeypatch):
    cuda_devices = [torch.cuda.current_device()]
    with isolated_auxiliary_diagnostics(FAILURES, cuda_devices=cuda_devices):
        yield


class Cfg:
    """400M ark_fm_1elu_t085-style shapes (probe defaults, pinned)."""
    B, T, HQ, HKV, D, DLIN = 2, 256, 16, 4, 64, 64
    num_aux_queries = 10
    router_threshold = 0.5
    target_budget = 0.85
    linear_scale = 64 ** -0.5


def record(case, name, ok, detail=""):
    print(f"  {name:28s} {detail}  {'PASS' if ok else 'FAIL'}")
    if not ok:
        FAILURES.append(f"{case}/{name}: {detail}")


def build_scenario(name, seed, cfg):
    g = torch.Generator(device="cpu").manual_seed(seed)
    B, T, HQ, HKV, DLIN = cfg.B, cfg.T, cfg.HQ, cfg.HKV, cfg.DLIN
    td = {
        "q": torch.randn(B, T, HQ, cfg.D, generator=g),
        "k": torch.randn(B, T, HKV, cfg.D, generator=g),
        "q_lin": F.elu(torch.randn(B, T, HQ, DLIN, generator=g)) + 1.0,
        "k_lin": F.elu(torch.randn(B, T, HKV, DLIN, generator=g)) + 1.0,
    }
    steps = -0.05 - 0.10 * torch.rand(B, T, HQ, generator=g)
    td["logf_cumsum"] = steps.cumsum(dim=1).float()
    td["router_logits"] = 0.75 * torch.randn(B, T, HKV, generator=g)
    td["router_scores"] = torch.sigmoid(td["router_logits"])
    lo = 200 if name == "neg1e4" else 0
    idx = torch.stack(
        [lo + torch.randperm(T - lo, generator=g)[: cfg.num_aux_queries] for _ in range(B)]
    ).long()
    bind = {}

    if name == "saturation":
        m = torch.zeros(B, T, HKV, dtype=torch.bool)
        m[0, 64:128, :] = True
        m[1, 32:96, 1] = True
        td["router_logits"] = td["router_logits"].clone()
        td["router_logits"][m] = 40.0  # sigmoid(40) == 1.0 exactly in fp32
        td["router_scores"] = torch.sigmoid(td["router_logits"])
        assert bool((td["router_scores"][m] == 1.0).all())
        bind["rs_mask"] = m
    elif name == "zeromass":
        td["q_lin"] = F.relu(torch.randn(B, T, HQ, DLIN, generator=g)) + 0.05
        td["k_lin"] = F.relu(torch.randn(B, T, HKV, DLIN, generator=g)) + 0.05
        km = torch.zeros(B, T, dtype=torch.bool)
        km[0, 100:140] = True
        km[1, 10:50] = True
        td["k_lin"][km] = 0.0
        qm = torch.zeros(B, T, dtype=torch.bool)
        for b in range(B):
            qm[b, idx[b, 0]] = True
            qm[b, idx[b, 1]] = True
        td["q_lin"][qm] = 0.0
        bind["klin_rows"] = km
        bind["qlin_rows"] = qm
    elif name == "neg1e4":
        G = HQ // HKV
        steps = -0.05 - 0.10 * torch.rand(B, T, HQ, generator=g)
        steep = -(70.0 + 20.0 * torch.rand(B, T, G, generator=g)) - torch.linspace(
            0.0, 5.0, G
        ).view(1, 1, G)
        steps[:, :, :G] = steep
        td["logf_cumsum"] = steps.cumsum(dim=1).float()
    elif name != "control":
        raise ValueError(name)
    return td, idx, bind


def run_path(fused, td_dev, idx_dev, cfg, device):
    from fla.models.ark.ark_aux_loss import AuxLoss

    aux = AuxLoss(
        detach_inputs_for_aux_loss=False,
        num_aux_queries=cfg.num_aux_queries,
        router_threshold=cfg.router_threshold,
    ).to(device)
    leaves = {n: td_dev[n].detach().clone().requires_grad_(True) for n in INPUT_NAMES}
    with auxiliary_dispatch_spy() as dispatch:
        if fused:
            out = aux(
                q=leaves["q"], k=leaves["k"],
                q_feature=leaves["q_lin"], k_feature=leaves["k_lin"],
                logf_cumsum=leaves["logf_cumsum"],
                router_logits=leaves["router_logits"],
                linear_scale=cfg.linear_scale, idx_override=idx_dev,
            )
        else:
            alignment = compute_alignment_eager(aux,
                q=leaves["q"], k=leaves["k"],
                q_feature=leaves["q_lin"], k_feature=leaves["k_lin"],
                logf_cumsum=leaves["logf_cumsum"],
                router_logits=leaves["router_logits"],
                linear_scale=cfg.linear_scale, idx=idx_dev,
            )
            from fla.ops.ark.routing import logit_threshold
            z = leaves["router_logits"]
            hard = (z <= logit_threshold(cfg.router_threshold)).to(z.dtype)
            soft = (-z).sigmoid()
            linear = soft + (hard - soft).detach()
            out = {
                "alignment": alignment,
                "linear_sum": linear.reshape(cfg.B, -1).sum(
                    dim=1, dtype=torch.float32
                ),
            }
        delta = auxiliary_dispatch_count(dispatch)
    if delta != int(fused):
        raise RuntimeError(f"unexpected fused call count: {delta}")
    ts = [leaves[n] for n in INPUT_NAMES]
    g_align = torch.autograd.grad(out["alignment"], ts, retain_graph=True, allow_unused=True)
    # linear_sum is per-sample [B]; sum over the batch for a scalar to
    # differentiate (d(sum)/d rs == -1 per element).
    g_budget = torch.autograd.grad(out["linear_sum"].sum(), ts, allow_unused=True)

    def fill(gs):
        return {
            n: (g.detach() if g is not None else torch.zeros_like(leaves[n]))
            for n, g in zip(INPUT_NAMES, gs)
        }

    return {
        "alignment": out["alignment"].detach().double(),
        "linear_sum": out["linear_sum"].sum().detach().double(),
        "g_align": fill(g_align),
        "g_budget": fill(g_budget),
    }


def run_old_eager(td_dev, idx_dev, cfg, device):
    """Frozen OLD clamped-semantics eager alignment (report-only)."""

    def safe_log(value):
        return torch.log(value.clamp_min(torch.finfo(value.dtype).tiny))

    def kl(input_log, target_log):
        return target_log.exp() * (target_log - input_log)

    leaves = {n: td_dev[n].detach().clone().requires_grad_(True) for n in INPUT_NAMES}
    q, k = leaves["q"], leaves["k"]
    B, T, HQ, D = q.shape
    HKV = k.shape[2]
    G = HQ // HKV
    Qn = idx_dev.shape[1]
    DL = leaves["q_lin"].shape[-1]
    bidx = torch.arange(B, device=device)[:, None]
    causal = (
        torch.arange(T, device=device)[None, None, :, None, None]
        <= idx_dev[:, :, None, None, None]
    )
    neg_inf = torch.finfo(q.dtype).min
    fc = leaves["logf_cumsum"]
    decay = (
        fc[bidx, idx_dev].reshape(B, Qn, HKV, G).unsqueeze(2)
        - fc.reshape(B, T, HKV, G).unsqueeze(1)
    ).float()
    q_sel = q[bidx, idx_dev].reshape(B, Qn, HKV, G, D)
    logits_att = torch.einsum("bqhgd,bthd->bqthg", q_sel, k) / math.sqrt(D)
    logits_att = torch.where(causal, logits_att + decay, neg_inf)
    k_lin_g = leaves["k_lin"].unsqueeze(3).expand(B, T, HKV, G, DL)
    ql_sel = leaves["q_lin"][bidx, idx_dev].reshape(B, Qn, HKV, G, DL)
    logits_lin = safe_log(
        torch.einsum("bqhgd,bthgd->bqthg", ql_sel, k_lin_g) * float(cfg.linear_scale)
    )
    logits_lin = torch.where(causal, logits_lin + decay, neg_inf)
    ps = leaves["router_logits"].sigmoid().unsqueeze(1).unsqueeze(-1)
    pl = (-leaves["router_logits"]).sigmoid().unsqueeze(1).unsqueeze(-1)
    mix_neg_inf = -1e4
    lq = F.log_softmax(logits_att.detach(), dim=2).clamp(min=mix_neg_inf)
    la = F.log_softmax(logits_att, dim=2).clamp(min=mix_neg_inf)
    ll = (logits_lin - torch.logsumexp(logits_lin, dim=2, keepdim=True)).clamp(min=mix_neg_inf)
    mix = torch.logaddexp(safe_log(ps) + la, safe_log(pl) + ll)
    mix = mix - torch.logsumexp(mix, dim=2, keepdim=True)
    loss = kl(mix, lq).sum(dim=2).mean()
    loss.backward()
    return loss.detach().double(), {
        n: (leaves[n].grad.detach() if leaves[n].grad is not None else torch.zeros_like(leaves[n]))
        for n in INPUT_NAMES
    }


def run_scenario(name, seed=20260710):
    cfg = Cfg()
    device = torch.device("cuda")
    print(f"scenario={name} [B={cfg.B} T={cfg.T} Hq={cfg.HQ} Hkv={cfg.HKV} "
          f"Qn={cfg.num_aux_queries} fp32 seed={seed}]")
    td, idx, bind = build_scenario(name, seed, cfg)
    td_dev = {n: td[n].to(device) for n in INPUT_NAMES}
    idx_dev = idx.to(device)

    res_e = run_path(False, td_dev, idx_dev, cfg, device)
    res_f = run_path(True, td_dev, idx_dev, cfg, device)
    res_f2 = run_path(True, td_dev, idx_dev, cfg, device)

    # determinism (idx drawn without replacement -> both paths deterministic)
    det = max(
        float((res_f[t][n] - res_f2[t][n]).abs().max())
        for t in ("g_align", "g_budget") for n in INPUT_NAMES
    )
    det = max(det, abs(float(res_f["alignment"] - res_f2["alignment"])))
    det = max(
        det,
        float((res_f["linear_sum"] - res_f2["linear_sum"]).abs().max()),
    )
    record(name, "fused determinism", det == 0.0, f"max delta={det:.3e}")

    ae, af = float(res_e["alignment"]), float(res_f["alignment"])
    rel = abs(af - ae) / max(abs(ae), 1e-300)
    record(name, "alignment value", rel <= RTOL, f"eager={ae:.9e} fused={af:.9e} rel={rel:.3e}")
    ls_diff = abs(float(res_f["linear_sum"]) - float(res_e["linear_sum"]))
    record(name, "linear_sum", ls_diff < 0.5, f"diff={ls_diff:.3e}")

    for term in ("g_align", "g_budget"):
        for n in INPUT_NAMES:
            e, f = res_e[term][n].double(), res_f[term][n].double()
            diff = (f - e).abs()
            finite = bool(torch.isfinite(e).all() and torch.isfinite(f).all())
            viol = int((diff > (ATOL + RTOL * e.abs())).sum())
            record(
                name,
                f"{term}/{n}",
                finite and viol == 0,
                f"finite={finite} max|diff|={float(diff.max()):.3e} "
                f"viol={viol}",
            )

    # new-semantics bind assertions (both paths)
    if name == "saturation":
        m = bind["rs_mask"].to(device)
        ge = res_e["g_align"]["router_logits"][m].abs().max().item()
        gf = res_f["g_align"]["router_logits"][m].abs().max().item()
        record(name, "router logit gradient at saturation is nonzero (both)", ge > 0.0 and gf > 0.0,
               f"eager={ge:.3e} fused={gf:.3e}")
    if name == "zeromass":
        km = bind["klin_rows"].to(device)
        qm = bind["qlin_rows"].to(device)
        ze = ((res_e["g_align"]["k_lin"][km] == 0).all().item()
              and (res_e["g_align"]["q_lin"][qm] == 0).all().item())
        zf = ((res_f["g_align"]["k_lin"][km] == 0).all().item()
              and (res_f["g_align"]["q_lin"][qm] == 0).all().item())
        record(name, "absent grads exactly 0 (both)", ze and zf, f"eager={ze} fused={zf}")

    # Compare the old clamped eager calculation for reporting only.
    old_loss, old_g = run_old_eager(td_dev, idx_dev, cfg, device)
    print(f"  [old-vs-new eager, report only] alignment old={float(old_loss):.9e} "
          f"new={ae:.9e} diff={float(old_loss) - ae:+.3e}")
    for n in INPUT_NAMES:
        d = (old_g[n].double() - res_e["g_align"][n].double()).abs().max().item()
        print(f"  [old-vs-new eager, report only] d_{n}: max|old-new|={d:.3e}")
    if name == "saturation":
        m = bind["rs_mask"].to(device)
        d_old = old_g["router_logits"][m].abs().max().item()
        d_new = res_e["g_align"]["router_logits"][m].abs().max().item()
        print(f"  [old-vs-new @bind] |drs| old={d_old:.3e} new={d_new:.3e} "
              "(old used rounded router probabilities; new computes the logit VJP)")
    print()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the fused auxiliary kernel requires CUDA')
@pytest.mark.usefixtures('_isolate_eager_path_and_assert_records')
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_bind_scenario(scenario):
    run_scenario(scenario)


@pytest.mark.parametrize("budget_only", [False, True])
@pytest.mark.parametrize("log_input", [False, True])
@pytest.mark.parametrize("groups", [1, 4, 5])
@pytest.mark.parametrize("length", [31, 32, 33, 65, 257, 1025, 4097])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_router_only_matches_full_vjp(log_input, groups, budget_only, length, monkeypatch, dtype, precision_policy):
    custom = alignment_budget._fused_aux_log_v2_fwd_op if log_input else alignment_budget._fused_aux_v2_fwd_op
    backward = custom._backward_fn
    def checked(ctx, grad_kl, *rest):
        assert all(g is None for g in rest[:4])
        assert (grad_kl is None) == budget_only
        return backward(ctx, grad_kl, *rest)
    monkeypatch.setattr(custom, "_backward_fn", checked)
    torch.manual_seed(480)
    b, t, h, d = 2, length, 2, 16
    q = torch.randn(b, t, h * groups, d, device=device, dtype=dtype)
    k = torch.randn(b, t, h, d, device=device, dtype=dtype)
    ql = torch.rand_like(q) + 0.1
    kl = torch.rand(b, t, h, groups, d, device=device, dtype=dtype) + 0.1
    log = -torch.rand(b, t, h, device=device).cumsum(1)
    scores = torch.rand(b, t, h, device=device, dtype=dtype) * 0.8 + 0.1
    logits = torch.logit(scores)
    idx = torch.tensor([[0, 7, 7, t - 1], [3, 3, 15, t - 2]], device=device)
    lin = torch.randn(b, 4, t, h, groups, device=device)

    def run(full):
        args = [q, k, lin, log] if log_input else [q, k, ql, kl, log]
        args = [x.detach().requires_grad_(full) for x in args]
        z = logits.detach().requires_grad_()
        op = (
            torch.ops.ark.fused_aux_log_v2_fwd
            if log_input
            else torch.ops.ark.fused_aux_v2_fwd
        )
        out = op(*args, z, idx, 0.25, 0.7)
        loss = 0.03 * out[-1].sum()
        if not budget_only:
            loss = loss + out[0].sum()
        (gradient,) = torch.autograd.grad(loss, (z,))
        return loss.detach(), gradient

    full = run(True)
    router = run(False)
    for a, b in zip(full, router):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    if budget_only:
        source = logits.double().requires_grad_()
        budget = -0.03 * source.sigmoid().sum()
        expected = torch.autograd.grad(budget, source)[0]
        eager = logits.detach().requires_grad_()
        baseline, = torch.autograd.grad(-0.03 * eager.float().sigmoid().sum(), eager)
        precision_policy.assert_close(router[1].double(), expected, baseline=baseline.double(), kind="backward")
        torch.testing.assert_close(router[1], expected.to(router[1].dtype))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("feature", ["relu", "1+elu", "exp"])
@pytest.mark.parametrize("groups", [1, 4, 5])
@pytest.mark.parametrize("length", [17, 65])
def test_aux_shared_decay(feature, groups, length, ark_execution):
    torch.manual_seed(973)
    b, hk, d = 2, 2, 32
    hq = hk * groups
    q = torch.randn(b, length, hq, d, device="cuda", requires_grad=True)
    k = torch.randn(b, length, hk, d, device="cuda", requires_grad=True)
    ql = torch.rand_like(q, requires_grad=True)
    kl = torch.rand_like(k, requires_grad=True)
    decay = (-torch.rand(b, length, hk, device="cuda") * 0.1).cumsum(1).requires_grad_()
    router = torch.randn(b, length, hk, device="cuda", requires_grad=True)
    idx = torch.tensor([[0, 0, length - 1], [length - 1, 1, 1]], device="cuda")
    aux = AuxLoss(
        num_aux_queries=3, feature_map=feature, detach_inputs_for_aux_loss=False
    )
    common = dict(
        q=q,
        k=k,
        q_feature=ql if feature == "relu" else None,
        k_feature=kl if feature == "relu" else None,
        router_logits=router,
        linear_scale=d**-0.5,
        idx_override=idx,
    )
    if feature != "relu":
        common.update(q_feature_preactivation=ql, k_feature_preactivation=kl)
    eager_args = {k: v for k, v in common.items() if k != "idx_override"}
    eager_ref = compute_alignment_eager(aux,
        logf_cumsum=decay.repeat_interleave(groups, -1), idx=idx, **eager_args
    )
    eager_got = compute_alignment_eager(aux,logf_cumsum=decay, idx=idx, **eager_args)
    torch.testing.assert_close(eager_ref, eager_got, rtol=0, atol=0)
    def operation(q, k, ql, kl, decay, router):
        arguments = dict(q=q, k=k, router_logits=router, linear_scale=d**-0.5, idx_override=idx)
        if feature == "relu":
            arguments.update(q_feature=ql, k_feature=kl)
        else:
            arguments.update(q_feature=None, k_feature=None,
                             q_feature_preactivation=ql, k_feature_preactivation=kl)
        return aux.compute_alignment_fused(logf_cumsum=decay, **arguments)
    # This exact invariant compares shared versus expanded decay. Run both
    # layouts in the selected mode so compiler reduction scheduling is shared.
    expanded = decay.repeat_interleave(groups, -1)
    reference_run = ark_execution.operator(operation, (q, k, ql, kl, expanded, router))
    ref = reference_run(q, k, ql, kl, expanded, router)
    run = ark_execution.operator(operation, (q, k, ql, kl, decay, router))
    got = run(q, k, ql, kl, decay, router)
    if ark_execution.compiled:
        ark_execution.assert_operator(
            "ark.fused_aux_v2_fwd" if feature == "relu" else "ark.fused_aux_log_v2_fwd"
        )
    for x, y in zip(ref, got):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    leaves = (q, k, ql, kl, decay, router)
    weights = tuple(torch.randn_like(x) for x in ref)
    rg = torch.autograd.grad(ref, leaves, weights)
    gg = torch.autograd.grad(got, leaves, weights)
    for x, y in zip(rg, gg):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


if __name__ == "__main__":
    assert torch.cuda.is_available(), "GPU required"
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    for scen in SCENARIOS:
        run_scenario(scen)

    print()
    if FAILURES:
        print(f"AUX BIND PARITY: {len(FAILURES)} FAILURES")
        for f in FAILURES[:40]:
            print("  -", f)
        sys.exit(1)
    print("AUX BIND PARITY: ALL OK")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["eager", "compile", "cudagraph", "compile_cudagraph",
                                  "fullgraph_compile", "fullgraph_compile_cudagraph"])
def test_aux_logit_replay(mode, precision_policy):
    """The shared paired primitive preserves loss/VJPs as captured logits change."""
    from tests.ark_execution_modes import TrainingExecution
    from tests.models.test_ark_aux_strict_feature_maps import _reference_loss

    torch.manual_seed(9127)
    b, t, h, g, d, queries = 1, 65, 2, 3, 16, 4
    q = (torch.randn(b, t, h * g, d, device="cuda", dtype=torch.bfloat16) * .5).requires_grad_()
    k = (torch.randn(b, t, h, d, device="cuda", dtype=torch.bfloat16) * .5).requires_grad_()
    linear = torch.randn(b, queries, t, h, g, device="cuda", requires_grad=True)
    decay = (-torch.rand(b, t, h, device="cuda") * .01).cumsum(1).requires_grad_()
    logits = torch.randn(b, t, h, device="cuda", dtype=torch.bfloat16).requires_grad_()
    idx = torch.tensor([[0, 31, 64, 64]], device="cuda")
    inputs = (q, k, linear, decay, logits)

    def operation(q, k, linear, decay, logits):
        values = torch.ops.ark.fused_aux_log_v2_fwd(
            q, k, linear, decay, logits, idx, d**-.5, .5,
        )
        return (values[0].mean(),)

    def reference(low):
        operands = tuple(x.detach().to(x.dtype if low else torch.float64).requires_grad_() for x in inputs)
        rq, rk, rl, rf, rz = operands
        work = torch.float32 if low else torch.float64
        selected = rq[:, idx[0]].reshape(b, queries, h, g, d)
        attention = torch.einsum("bqhgd,bthd->bqthg", selected, rk).to(work) / math.sqrt(d)
        if low:
            attention = attention.to(torch.bfloat16).float()
        rf = rf.to(work)
        shift = rf[:, idx[0], None, :, None] - rf[:, None, :, :, None]
        causal = torch.arange(t, device="cuda")[None, None, :, None, None] <= idx[:, :, None, None, None]
        attention = torch.where(causal, attention + shift, -float("inf"))
        linear_logits = torch.where(causal, rl.to(work) + shift, -float("inf"))
        rz = rz.to(work)
        loss = _reference_loss("mix_vs_quadratic_KL", rz.sigmoid()[:, None, :, :, None],
                               (-rz).sigmoid()[:, None, :, :, None], attention, linear_logits)
        return ((loss,), torch.autograd.grad(loss, operands))

    run = TrainingExecution(operation, inputs, (), mode)
    for change in (.125, -.25):
        with torch.no_grad():
            logits.add_(change)
            linear.mul_(1.01)
        actual, expected, baseline = run.run(), reference(False), reference(True)
        for kind, values, targets, lows in zip(("forward", "backward"), actual, expected, baseline):
            for value, target, low in zip(values, targets, lows):
                precision_policy.assert_close(value.double(), target, baseline=low.double(), kind=kind)
