# -*- coding: utf-8 -*-
"""Per-sample router budget.

The router KV-budget floor is enforced PER SEQUENCE: the linear fraction is
computed per sample (pooled over layers, KV heads/groups, and token positions
of that sample, but NOT across the batch), and the penalty is averaged over the
batch:

    c_lin[b] = mean over (ell, g, t) of 1[s <= tau]
    L_budget = (1/B) sum_b max(c*_lin - c_lin[b], 0)^2

so no sequence can borrow budget from another. These tests pin the shapes, the
STE gradient, and the exact per-sample loss algebra on CPU (pure aten — no
Triton / CUDA needed).
"""
from tests.ops.auxiliary_reference import compute_alignment_eager

from tests.ops.auxiliary_test_utils import auxiliary_dispatch_spy, auxiliary_dispatch_count
import pytest
import torch

from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkBlockOutput, ArkModel
from fla.models.ark.ark_aux_loss import AuxLoss, aggregate_aux_losses

B, T, HKV = 3, 5, 1
TAU = 0.5
TARGET = 0.85


def _router_scores(seed=123):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, T, HKV, generator=g)


def _budget_output(router_scores):
    hard = (router_scores <= TAU).to(router_scores.dtype)
    soft = 1.0 - router_scores
    linear = soft + (hard - soft).detach()
    batch_size = router_scores.shape[0]
    return {
        "linear_sum": linear.reshape(batch_size, -1).sum(
            dim=1, dtype=torch.float32
        ),
        "token_count": torch.full(
            (batch_size,),
            router_scores.numel() // batch_size,
            device=router_scores.device,
            dtype=torch.float32,
        ),
    }


def _run_aux(seed=123):
    router_scores = _router_scores(seed).requires_grad_(True)
    return _budget_output(router_scores), router_scores


def test_budget_outputs_are_per_sample():
    out, _ = _run_aux()
    assert out["linear_sum"].shape == (B,)
    assert out["token_count"].shape == (B,)
    assert out["linear_sum"].dtype == torch.float32
    assert out["token_count"].dtype == torch.float32
    # each sample pools T * HKV routing units
    assert torch.equal(out["token_count"], torch.full((B,), float(T * HKV)))


def test_bf16_router_preserves_close_per_sample_fractions():
    """Samples separated by less than one bf16 fraction ULP remain distinct."""
    batch, tokens, heads = 2, 8192, 1
    router_scores = torch.full(
        (batch, tokens, heads), 0.75, dtype=torch.bfloat16
    )
    router_scores[0, : tokens // 2] = 0.25
    router_scores[1, : tokens // 2 + 1] = 0.25
    router_scores.requires_grad_(True)

    out = _budget_output(router_scores)
    linear_frac = out["linear_sum"] / out["token_count"]

    assert out["linear_sum"].dtype == torch.float32
    assert out["token_count"].dtype == torch.float32
    assert linear_frac[0] != linear_frac[1]
    torch.testing.assert_close(
        linear_frac,
        torch.tensor([0.5, 0.5 + 1.0 / tokens]), rtol=0, atol=0,
    )


def test_per_sample_linear_sum_is_hard_count():
    rs0 = _router_scores()
    hard = (rs0 <= TAU).float().reshape(B, -1).sum(dim=1)
    out, _ = _run_aux()
    assert torch.equal(out["linear_sum"].detach(), hard)


def test_per_sample_sums_to_global_count():
    rs0 = _router_scores()
    global_hard = (rs0 <= TAU).float().sum()
    out, _ = _run_aux()
    assert float(out["linear_sum"].sum()) == float(global_hard)


def test_budget_ste_gradient_is_minus_one():
    out, rs = _run_aux()
    grad = torch.autograd.grad(out["linear_sum"].sum(), rs)[0]
    assert torch.equal(grad, -torch.ones_like(grad))


# --------------------------------------------------------------------------
# Model-level aggregation: the exact per-sample loss algebra.
# --------------------------------------------------------------------------

def _build_model():
    cfg = ArkConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=2,
        num_heads=2, num_kv_heads=1, num_state_heads=1,
        alignment_weight=0.1, target_budget=TARGET, budget_lambda_init=0.1,
        budget_lambda_lr=0.01, budget_lambda_max=1000.0,
        budget_deficit_ema_momentum=0.9,
    )
    return ArkModel(cfg).train()


# per-layer linear counts (2 layers, [B]); token count per sample = T*HKV
_LAYER_COUNTS = [torch.tensor([1.0, 3.0, 5.0]), torch.tensor([0.0, 2.0, 4.0])]


def _layer_outputs():
    return [
        ArkBlockOutput(torch.empty(0), None, None, torch.tensor(0.5), c, torch.full((B,), float(T * HKV)))
        for c in _LAYER_COUNTS
    ]


def _per_sample_frac():
    return sum(_LAYER_COUNTS) / (2 * T * HKV)  # [B]


def _check_budget(model, frac, precision_policy):
    oracle = (TARGET - frac.double()).clamp_min(0).square().mean()
    baseline = (TARGET - frac).clamp_min(0).square().mean()
    precision_policy.assert_close(model._last_budget_term.double(), oracle, baseline=baseline, kind="forward")


def test_budget_term_matches_mean_of_squared_deficits(precision_policy):
    model = _build_model()
    aux = aggregate_aux_losses(model, _layer_outputs())
    frac = _per_sample_frac()
    _check_budget(model, frac, precision_policy)
    expected = (TARGET - frac).clamp_min(0.0).pow(2).mean()
    assert float(model._last_budget_term) == pytest.approx(float(expected), abs=1e-6)
    assert aux.dim() == 0 and torch.isfinite(aux)


def test_per_sample_penalizes_worst_sequence_more_than_global_pooling(precision_policy):
    """The old batch-global pooling would let an over-compressed sequence hide
    an under-compressed one; per-sample must penalize strictly more here."""
    model = _build_model()
    aggregate_aux_losses(model, _layer_outputs())
    frac = _per_sample_frac()
    _check_budget(model, frac, precision_policy)
    per_sample = float((TARGET - frac).clamp_min(0.0).pow(2).mean())
    global_frac = float(frac.mean())  # what batch-global pooling would see
    global_pooled = max(TARGET - global_frac, 0.0) ** 2
    assert float(model._last_budget_term) == pytest.approx(per_sample, abs=1e-6)
    assert per_sample > global_pooled


def test_logged_linear_frac_is_scalar(precision_policy):
    model = _build_model()
    aggregate_aux_losses(model, _layer_outputs())
    frac = _per_sample_frac()
    precision_policy.assert_close(model._last_global_linear_frac.double(), frac.double().mean(),
                                  baseline=frac.mean(), kind="forward")
    assert model._last_global_linear_frac.dim() == 0
    assert float(model._last_global_linear_frac) == pytest.approx(float(_per_sample_frac().mean()), abs=1e-6)


def test_lambda_dual_ascent_runs_with_per_sample_deficit():
    model = _build_model()
    before = float(model.budget_lambda)
    aggregate_aux_losses(model, _layer_outputs())
    after = float(model.budget_lambda)
    # mean per-sample deficit is positive (under target) -> lambda rises
    assert after > before
    assert model.budget_deficit_ema.dim() == 0  # stays a scalar buffer


def test_lambda_updates_once_from_all_accumulation_microbatches(precision_policy):
    model = _build_model()
    initial_lambda = float(model.budget_lambda)
    microbatch_fracs = [
        torch.tensor([0.1, 0.2, 0.3]),
        torch.tensor([0.4, 0.5, 0.6]),
        torch.tensor([0.7, 0.8, 0.9]),
        torch.tensor([0.2, 0.4, 0.6]),
    ]

    def layer_outputs_for_frac(frac):
        per_layer_count = frac * (T * HKV)
        return [
            ArkBlockOutput(
                torch.empty(0), None, None, torch.tensor(0.5),
                per_layer_count, torch.full((B,), float(T * HKV)),
            )
            for _ in range(2)
        ]

    # Non-final microbatches contribute statistics without changing lambda/EMA.
    for frac in microbatch_fracs[:-1]:
        aux = aggregate_aux_losses(
            model, layer_outputs_for_frac(frac),
            flush_and_update_lambda=False,
        )
        _check_budget(model, frac, precision_policy)
        expected_budget = (TARGET - frac).clamp_min(0.0).pow(2).mean()
        expected_aux = 0.1 * 0.5 + initial_lambda * float(expected_budget)
        assert float(aux) == pytest.approx(expected_aux, abs=1e-6)
        assert float(model.budget_lambda) == pytest.approx(initial_lambda)
        assert not model.budget_deficit_ema_initialized.item()

    # The final microbatch flushes one update over the effective batch.
    final_frac = microbatch_fracs[-1]
    final_aux = aggregate_aux_losses(
        model, layer_outputs_for_frac(final_frac),
        flush_and_update_lambda=True,
    )
    _check_budget(model, final_frac, precision_policy)
    expected_budget = (TARGET - final_frac).clamp_min(0.0).pow(2).mean()
    expected_aux = 0.1 * 0.5 + initial_lambda * float(expected_budget)
    expected_deficit = TARGET - float(torch.cat(microbatch_fracs).mean())
    expected_lambda = initial_lambda + model.config.budget_lambda_lr * expected_deficit

    assert float(final_aux) == pytest.approx(expected_aux, abs=1e-6)
    assert float(model.budget_deficit_ema) == pytest.approx(expected_deficit, abs=1e-6)
    assert float(model.budget_lambda) == pytest.approx(expected_lambda, abs=1e-6)
    assert model._budget_deficit_accum_sum is None
    assert model._budget_deficit_accum_count == 0


def test_final_microbatch_lambda_update_preserves_aux_backward():
    model = _build_model()
    frac = torch.tensor([0.2, 0.4, 0.6], requires_grad=True)
    per_layer_count = frac * (T * HKV)
    layer_outputs = [
        ArkBlockOutput(
            torch.empty(0), None, None, torch.tensor(0.5),
            per_layer_count, torch.full((B,), float(T * HKV)),
        )
        for _ in range(2)
    ]

    aux = aggregate_aux_losses(
        model, layer_outputs,
        flush_and_update_lambda=True,
    )
    aux.backward()

    assert frac.grad is not None
    assert torch.isfinite(frac.grad).all()


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_gpu_budget_matches_eager_per_sample(precision_policy):
    old_precision = torch.get_float32_matmul_precision()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False

        from fla.models.ark.ark_aux_loss import AuxLoss, aggregate_aux_losses

        B, T, HQ, HKV, D, DL = 4, 6, 2, 1, 8, 8
        TAU = 0.5
        DEV = "cuda"
        FAILS = []


        def record(name, ok, detail=""):
            print(f"  [{'ok ' if ok else 'FAIL'}] {name}  {detail}")
            if not ok:
                FAILS.append(name)


        def inputs(seed=7):
            g = torch.Generator(device=DEV).manual_seed(seed)
            q = torch.randn(B, T, HQ, D, generator=g, device=DEV, dtype=torch.float32)
            k = torch.randn(B, T, HKV, D, generator=g, device=DEV, dtype=torch.float32)
            q_lin = torch.rand(B, T, HQ, DL, generator=g, device=DEV, dtype=torch.float32)
            k_lin = torch.rand(B, T, HKV, DL, generator=g, device=DEV, dtype=torch.float32)
            logf = torch.zeros(B, T, HQ, device=DEV, dtype=torch.float32)
            rs = torch.rand(B, T, HKV, generator=g, device=DEV, dtype=torch.float32)
            # pin a few scores exactly at threshold to catch < vs <= and per-b scatter
            rs[0, :3, 0] = TAU
            rs[2, :2, 0] = TAU
            rl = torch.logit(rs.clamp(1e-4, 1 - 1e-4))
            idx = torch.randint(0, T, (B, 8), generator=g, device=DEV, dtype=torch.int64)
            return q, k, q_lin, k_lin, logf, rs, rl, idx


        def run(fused):
            q, k, q_lin, k_lin, logf, rs, rl, idx = inputs()
            rl = rl.clone().requires_grad_(True)
            aux = AuxLoss(
                num_aux_queries=8, router_threshold=TAU, detach_inputs_for_aux_loss=False
            ).to(DEV)
            with auxiliary_dispatch_spy() as dispatch:
                if fused:
                    out = aux(q=q, k=k, q_feature=q_lin, k_feature=k_lin, logf_cumsum=logf,
                              router_logits=rl,
                              linear_scale=DL ** -0.5, idx_override=idx)
                else:
                    alignment = compute_alignment_eager(aux,
                        q=q, k=k, q_feature=q_lin, k_feature=k_lin, logf_cumsum=logf,
                        router_logits=rl, linear_scale=DL ** -0.5, idx=idx,
                    )
                    hard = (rl <= 0.0).to(rl.dtype)
                    soft = (-rl).sigmoid()
                    linear = soft + (hard - soft).detach()
                    out = {
                        "alignment": alignment,
                        "linear_sum": linear.reshape(B, -1).sum(dim=1, dtype=torch.float32),
                        "token_count": torch.full(
                            (B,), rs.numel() // B, device=DEV, dtype=torch.float32
                        ),
                    }
                engaged = auxiliary_dispatch_count(dispatch)
            gb = torch.autograd.grad(out["linear_sum"].sum(), rl, retain_graph=True)[0]
            return out, gb, engaged, rl


        print("=== per-sample budget: fused kernel vs eager recompute ===")
        out_e, gb_e, eng0, logits = run(fused=False)
        out_f, gb_f, eng1, _ = run(fused=True)

        record("eager linear_sum shape [B]", tuple(out_e["linear_sum"].shape) == (B,))
        record("fused linear_sum shape [B]", tuple(out_f["linear_sum"].shape) == (B,))
        record("fused alignment engaged", eng1 == 1, f"engaged={eng1}")
        record("eager did NOT engage fused", eng0 == 0, f"engaged={eng0}")

        # The fused kernel's per-sample atomic must match the eager per-sample count
        # element-wise (integer counts -> exact).
        record("fused linear_sum == eager per-sample (max|per-b err| < 0.5)",
               float((out_f["linear_sum"].double() - out_e["linear_sum"].double()).abs().max()) < 0.5,
               f"eager={[round(float(x),1) for x in out_e['linear_sum']]} "
               f"fused={[round(float(x),1) for x in out_f['linear_sum']]}")
        record("token_count fused==eager [B]",
               torch.equal(out_f["token_count"], out_e["token_count"]))
        expected = -logits.sigmoid() * (-logits).sigmoid()
        oracle = -logits.double().sigmoid() * (-logits.double()).sigmoid()
        precision_policy.assert_close(gb_f.double(), oracle, baseline=gb_e, kind="backward")
        record("per-sample logit STE grad (eager align)",
               torch.allclose(gb_e, expected, atol=1e-5))
        record("per-sample logit STE grad (fused align)",
               torch.allclose(gb_f, expected, atol=1e-5))

        # sanity: sum over batch equals the global hard count
        _, _, _, _, _, rs0, _, _ = inputs()
        global_hard = float((rs0 <= TAU).float().sum())
        record("sum_b(fused linear_sum) == global hard count",
               abs(float(out_f["linear_sum"].sum()) - global_hard) < 1e-3,
               f"fused_sum={float(out_f['linear_sum'].sum()):.1f} global={global_hard:.1f}")

        print()
        if FAILS:
            print(f"GPU BUDGET PER-SAMPLE: {len(FAILS)} FAILURES: {FAILS}")
            assert not FAILS, FAILS
        print("GPU BUDGET PER-SAMPLE: ALL OK")

    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
