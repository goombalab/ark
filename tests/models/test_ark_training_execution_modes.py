"""Representative whole-model AMP mode parity, including auxiliary gradients."""
import copy
import pytest
import torch
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkForCausalLM
from fla.models.ark import ark_aux_loss
from fla.models.ark.ark_aux_loss import AuxLoss, _snapshot_budget_coefficient
from tests.ark_execution_modes import MODES, TrainingExecution
from tests.models.ark_backward_reference import install_attention_vjps

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def reference_snapshot(model, ids, labels, delta, monkeypatch, *, budget_coefficient=.1):
    """FP64 attention VJPs and scalar loss references at supplied activations.

    Keep the production BF16 forward and projection/loss VJPs. This is the same
    attention-oracle boundary as test_ark_backward_precision, with independent
    scalar aggregation so eager is a baseline, not a zero-error oracle.
    """
    reference = copy.deepcopy(model)
    reference.gradient_checkpointing_disable()
    reference.model.budget_lambda.copy_(torch.as_tensor(
        budget_coefficient, device=reference.model.budget_lambda.device))
    x = delta.detach().clone().requires_grad_()

    def aggregate(self, layers, **kwargs):
        alignment = torch.stack([v.alignment.double() for v in layers]).sum() / len(self.layers)
        count = torch.stack([v.token_count.double() for v in layers]).sum(0)
        linear = torch.stack([v.linear_sum.double() for v in layers]).sum(0)
        target = 1. if self.config.target_budget is None else self.config.target_budget
        budget = (target - linear / count.clamp_min(1)).clamp_min(0).square().mean()
        return self.config.alignment_weight * alignment + self.budget_lambda.double() * budget

    with monkeypatch.context() as patch:
        patch.setattr(ark_aux_loss, "aggregate_aux_losses", aggregate)
        install_attention_vjps(patch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = reference(
                inputs_embeds=reference.model.embeddings(ids) + x,
                labels=labels, use_cache=False, output_hidden_states=True,
            )
        grads = torch.autograd.grad((out.loss, out.aux_loss),
                                    (x, *reference.parameters()),
                                    (torch.ones_like(out.loss), torch.ones_like(out.aux_loss)))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = torch.nn.functional.linear(
            out.hidden_states[-1], reference.lm_head.weight, reference.lm_head.bias)
    shifted = torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], -100)), 1)
    loss = torch.nn.functional.cross_entropy(
        logits.double().flatten(0, 1), shifted.flatten(), ignore_index=-100)
    return (loss.detach(), out.aux_loss.detach()), tuple(g.detach() for g in grads)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("batch,tokens,checkpoint", [(1, 17, False), (2, 65, False), (1, 17, True)])
def test_model_training_losses_and_gradients_match_oracle_across_execution_modes(mode, batch, tokens, checkpoint, monkeypatch, precision_policy):
    # Sampling indices are supplied equally to both executions. Change them between
    # replays, rather than comparing different auxiliary Monte Carlo objectives.
    torch.manual_seed(324)
    indices = torch.zeros(batch, 2, device="cuda", dtype=torch.long)
    original = AuxLoss.compute_alignment_fused
    def alignment(self, **kwargs):
        kwargs["idx_override"] = indices
        return original(self, **kwargs)
    monkeypatch.setattr(AuxLoss, "compute_alignment_fused", alignment)
    model = ArkForCausalLM(ArkConfig(
        hidden_size=128, num_hidden_layers=2, num_heads=2, num_kv_heads=1,
        num_state_heads=1, intermediate_size=256, vocab_size=128,
        feature_map="1+elu", qk_norm=True,
        lora_rank_q=4, lora_rank_k=4, num_aux_queries=2, router_threshold=.5,
        use_nope=True, use_cache=False,
    )).cuda().float().train()
    for block in model.model.layers:
        assert type(block.attn.aux_loss) is AuxLoss
        block.attn.set_metrics_enabled(router_stats=False)
    if checkpoint:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    ids = torch.zeros(batch, tokens, device="cuda", dtype=torch.long)
    labels = ids.clone()
    delta = torch.zeros(batch, tokens, 128, device="cuda", requires_grad=True)

    def forward(ids, labels, delta):
        embeddings = model.model.embeddings(ids) + delta
        out = model(inputs_embeds=embeddings, labels=labels, use_cache=False)
        return out.loss, out.aux_loss

    # Create the lazily initialized loss outside compilation/capture.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        forward(ids, labels, delta)
    run = TrainingExecution(forward, (ids, labels, delta), tuple(model.parameters()), mode)
    eager = TrainingExecution(forward, (ids, labels, delta), tuple(model.parameters()), "eager")
    for iteration in range(2):
        with torch.no_grad():
            ids.random_(0, 128)
            labels.copy_(ids)
            labels[:, iteration::3] = -100
            delta.normal_(0, .01)
            indices.random_(0, tokens)
            for block in model.model.layers:
                # Force routing changes without replacing the actual router.
                block.attn.input_proj.router_proj.weight.mul_(-1)
        # Each forward updates the budget multiplier. Compare the same
        # starting coefficient, rather than two successive training states.
        with torch.no_grad():
            model.model.budget_lambda.fill_(.1)
        actual = run.run()
        with torch.no_grad():
            model.model.budget_lambda.fill_(.1)
        expected = eager.run()
        for gradient in actual[1]:
            assert gradient is not None
            assert gradient.dtype == torch.float32
            assert torch.isfinite(gradient).all()
        oracle = reference_snapshot(model, ids, labels, delta, monkeypatch)
        for kind, values, refs, bases in zip(
                ("forward", "backward"), actual, oracle, expected):
            # Match the existing whole-model test's aggregate tensor contract.
            # Individual kernels retain their own independently tested budgets.
            value = torch.cat([v.double().flatten() for v in values])
            ref = torch.cat([v.double().flatten() for v in refs])
            base = torch.cat([v.double().flatten() for v in bases])
            precision_policy.assert_close(
                value, ref, baseline=base, kind=kind,
                msg=lambda detail: f"{mode} {kind}: {detail}")
        # Preserve the independently specified whole-model gradient budget.
        all_actual = torch.cat([g.double().flatten() for g in actual[1]])
        all_reference = torch.cat([g.double().flatten() for g in oracle[1]])
        nrms = (all_actual - all_reference).norm() / all_reference.norm()
        assert nrms <= .005, f"whole-model gradient NRMS {float(nrms):.6%}"


@pytest.mark.parametrize("mode", MODES)
def test_budget_snapshot_precedes_mutation(mode, precision_policy):
    coefficient = torch.tensor(.1, device="cuda")
    x = torch.tensor(.3, device="cuda", requires_grad=True)
    def forward(x):
        saved = (_snapshot_budget_coefficient(coefficient)
                 if torch.compiler.is_compiling() else coefficient.clone())
        loss = saved * x.square()
        coefficient.add_(.125)
        return (loss,)
    run = TrainingExecution(forward, (x,), (), mode)
    eager = TrainingExecution(forward, (x,), (), "eager")
    for value in (.1, .2):
        coefficient.fill_(value)
        before = coefficient.double().clone()
        actual = run.run()
        torch.testing.assert_close(coefficient, before.float() + .125, atol=0, rtol=0)
        coefficient.fill_(value)
        baseline = eager.run()
        reference = ((before * x.double().square(),), (2 * before * x.double(),))
        for kind, aa, rr, bb in zip(("forward", "backward"), actual, reference, baseline):
            precision_policy.assert_close(aa[0].double(), rr[0],
                                          baseline=bb[0].double(), kind=kind)
