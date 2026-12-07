"""Multi-step training integration; exhaustive operator numerics remain separate."""
import copy
import types
import pytest
import torch
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkForCausalLM
from fla.models.ark.ark_aux_loss import AuxLoss
from tests.ark_execution_modes import MODES, TrainingExecution
from tests.models.test_ark_training_execution_modes import reference_snapshot

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.usefixtures("deterministic_comparison"),
]


CONFIGURATIONS = [
    pytest.param("1+elu", "default", id="elu-log-default"),
    pytest.param("exp", "Mamba2", id="exp-log-mamba"),
    pytest.param("relu", "default", id="relu-log-default"),
]


def run_updates(config, batch, tokens, mode, monkeypatch, policy):
    torch.manual_seed(4401)
    samples = torch.zeros(batch, config.num_aux_queries, device="cuda", dtype=torch.long)
    original = AuxLoss.compute_alignment_fused

    def alignment(self, **kwargs):
        kwargs["idx_override"] = samples
        return original(self, **kwargs)

    monkeypatch.setattr(AuxLoss, "compute_alignment_fused", alignment)
    model = ArkForCausalLM(config).cuda().float().train()
    reference = copy.deepcopy(model)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert all(layer.attn.router_stats.enabled for layer in model.model.layers)
    ids = torch.zeros(batch, tokens, device="cuda", dtype=torch.long)
    labels = ids.clone()
    delta = torch.zeros(batch, tokens, config.hidden_size, device="cuda", requires_grad=True)
    reference_delta = delta.detach().clone().requires_grad_()

    def forward(ids, labels, delta):
        out = model(inputs_embeds=model.model.embeddings(ids) + delta,
                    labels=labels, use_cache=False)
        return out.loss, out.aux_loss

    def reference_forward(ids, labels, delta):
        out = reference(inputs_embeds=reference.model.embeddings(ids) + delta,
                        labels=labels, use_cache=False)
        return out.loss, out.aux_loss

    # Initialize lazy loss modules and compilation/capture before optimizer steps.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        forward(ids, labels, delta)
        reference_forward(ids, labels, reference_delta)
    saved_buffers = {name: value.clone() for name, value in reference.named_buffers()}
    actual = TrainingExecution(forward, (ids, labels, delta), tuple(model.parameters()), mode)
    eager = TrainingExecution(reference_forward, (ids, labels, reference_delta),
                              tuple(reference.parameters()), "eager")
    with torch.no_grad():
        for target in (model, reference):
            for name, value in target.named_buffers():
                value.copy_(saved_buffers[name])
    optimizers = [
        torch.optim.AdamW(target.parameters(), lr=1e-4, weight_decay=.01,
                          foreach=False, fused=False)
        for target in (model, reference)
    ]

    def compare(actuals, references, baselines, kind, description):
        # The whole-model contract is aggregate, as in the attention-VJP tests.
        flatten = lambda values: torch.cat([v.detach().double().flatten() for v in values])
        policy.assert_close(flatten(actuals), flatten(references), baseline=flatten(baselines),
                            kind=kind, msg=lambda detail: f'{description}: {detail}')

    # Optimizers intentionally run outside the compiled/captured fwd+bwd. This
    # verifies replay reads updated parameter storage on every subsequent step.
    for step in range(3):
        # Compare derivatives at the SAME weights and optimizer state. Independent
        # trajectories differ after rounding; their next derivatives are then
        # derivatives of different functions. Keep the candidate's three updates
        # intact, and establish each step's eager/FP64 reference at that point.
        # Copy in place so compiled/replayed parameter addresses stay unchanged.
        with torch.no_grad():
            for source, target in zip(model.parameters(), reference.parameters()):
                target.copy_(source)
            for source, target in zip(model.buffers(), reference.buffers()):
                target.copy_(source)
        optimizers[1].load_state_dict(copy.deepcopy(optimizers[0].state_dict()))
        oracle_parameters = [p.detach().double().clone() for p in model.parameters()]
        oracle_moments = []
        for parameter, value in zip(model.parameters(), oracle_parameters):
            state = optimizers[0].state[parameter]
            oracle_moments.append(
                (state["exp_avg"].double().clone(), state["exp_avg_sq"].double().clone())
                if state else (torch.zeros_like(value), torch.zeros_like(value)))
        with torch.no_grad():
            ids.random_(0, config.vocab_size)
            labels.copy_(ids)
            labels[:, step::3] = -100
            delta.normal_(0, .01)
            reference_delta.copy_(delta)
            samples.random_(0, tokens)
        oracle = reference_snapshot(
            reference, ids, labels, reference_delta, monkeypatch,
            budget_coefficient=reference.model.budget_lambda.detach().clone())
        # Loss trajectories include BF16 activation rounding, not only the
        # final scalar reduction. Use a no-autocast FP32 model as their
        # higher-precision forward reference at the eager weights.
        fp32_reference = copy.deepcopy(reference)

        def eager_auxiliary(self, **kwargs):
            kwargs.pop("idx_override", None)
            kwargs.pop("return_token_count", None)
            from tests.ops.auxiliary_reference import compute_alignment_eager
            alignment = compute_alignment_eager(self, idx=samples, **kwargs)
            from fla.ops.ark.routing import logit_threshold
            logits = kwargs["router_logits"]
            counts = (logits <= logit_threshold(self.router_threshold)).float().sum((1, 2))
            tokens_per_sample = torch.full_like(counts, logits.shape[1] * logits.shape[2])
            return alignment, counts, tokens_per_sample

        for layer in fp32_reference.model.layers:
            layer.attn.aux_loss.compute_alignment_fused = types.MethodType(
                eager_auxiliary, layer.attn.aux_loss)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            fp32_out = fp32_reference(
                inputs_embeds=fp32_reference.model.embeddings(ids) + reference_delta,
                labels=labels, use_cache=False)
        oracle = ((fp32_out.loss, fp32_out.aux_loss), oracle[1])
        del fp32_reference, fp32_out
        got, expected = actual.run(), eager.run()
        compare(got[0], oracle[0], expected[0], "forward", f"step {step}: losses")
        try:
            compare(got[1], oracle[1], expected[1], "backward", f"step {step}: gradients")
        except AssertionError as error:
            names = ("input delta", *(name for name, _ in model.named_parameters()))
            differences = [(float((a - b).abs().max()), name)
                           for name, a, b in zip(names, got[1], expected[1])]
            raise AssertionError(
                f"{error}; largest eager differences: {sorted(differences, reverse=True)[:5]}"
            ) from error
        # Validate AdamW at its actual input boundary. Gradient accuracy was
        # checked above against the independent attention oracle. Feeding that
        # oracle's different gradients into AdamW is not an arithmetic reference
        # for this update: its near-zero normalization can amplify sign changes.
        optimizer_references = []
        with torch.no_grad():
            for result in (got, expected):
                parameters = [p.clone() for p in oracle_parameters]
                moments = [(m.clone(), v.clone()) for m, v in oracle_moments]
                for p, (m, v), g in zip(parameters, moments, result[1][1:]):
                    g = g.double()
                    m.mul_(.9).add_(g, alpha=.1)
                    v.mul_(.999).addcmul_(g, g, value=.001)
                    denominator = (v / (1 - .999 ** (step + 1))).sqrt() + 1e-8
                    p.mul_(1 - 1e-4 * .01)
                    p.addcdiv_(m / (1 - .9 ** (step + 1)), denominator, value=-1e-4)
                optimizer_references.append((parameters, moments))
        for target, optimizer, result in zip((model, reference), optimizers, (got, expected)):
            optimizer.zero_grad(set_to_none=True)
            for parameter, gradient in zip(target.parameters(), result[1][1:]):
                parameter.grad = gradient
            optimizer.step()

        def compare_update(values, bases, refs, base_refs, description):
            # Compare rounding errors of the same AdamW arithmetic at each
            # execution's supplied gradients, retaining the selected policy.
            matched_baseline = [r + (b.detach().double() - br)
                                for r, b, br in zip(refs, bases, base_refs)]
            compare(values, refs, matched_baseline, "backward", description)

        compare_update(tuple(model.parameters()), tuple(reference.parameters()),
                       optimizer_references[0][0], optimizer_references[1][0],
                       f"step {step}: updated parameters")
        for index, key in enumerate(("exp_avg", "exp_avg_sq")):
            compare_update(
                [optimizers[0].state[p][key] for p in model.parameters()],
                [optimizers[1].state[p][key] for p in reference.parameters()],
                [state[index] for state in optimizer_references[0][1]],
                [state[index] for state in optimizer_references[1][1]],
                f"step {step}: AdamW {key}")
        assert all(int(optimizers[0].state[p]["step"]) == step + 1 for p in model.parameters())
        for (name, value), (_, base) in zip(model.named_buffers(), reference.named_buffers()):
            if value.is_floating_point():
                policy.assert_close(value, base, baseline=base, kind="state",
                                    msg=f"step {step}: buffer {name}")
            else:
                assert torch.equal(value, base), (step, name)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("feature_map,decay", CONFIGURATIONS)
def test_model_optimizer_updates_match_oracle_across_configurations_and_execution_modes(mode, feature_map, decay, monkeypatch, precision_policy):
    config = ArkConfig(
        hidden_size=128, num_hidden_layers=2, num_heads=2, num_kv_heads=1,
        num_state_heads=1, intermediate_size=256, vocab_size=128,
        feature_map=feature_map, decay_type=decay,
        qk_norm=True, lora_rank_q=4, lora_rank_k=4, num_aux_queries=2,
        use_cache=False,
    )
    run_updates(config, 2, 65, mode, monkeypatch, precision_policy)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("scale,batch,tokens", [
    ("400M", 8, 64), ("400M", 1, 4097), ("400M", 2, 513),
    ("2B", 8, 64), ("2B", 1, 4097),
])
def test_model_optimizer_updates_match_oracle_at_production_widths_across_execution_modes(mode, scale, batch, tokens, monkeypatch, precision_policy):
    # Production width, heads, MLP ratio and LoRA ranks with two layers and a
    # small vocabulary. Full-depth model performance is measured separately.
    width, heads, dim, rank = (1024, 16, 64, 0) if scale == "400M" else (2560, 20, 128, 64)
    config = ArkConfig(
        hidden_size=width, num_hidden_layers=2, num_heads=heads,
        num_kv_heads=4, num_state_heads=4, head_qk_dim=dim, head_v_dim=dim,
        hidden_ratio=4, vocab_size=128, feature_map="1+elu",
        qk_norm=True,
        lora_rank_q=rank, lora_rank_k=rank, num_aux_queries=10,
        router_threshold=.9, use_cache=False,
    )
    run_updates(config, batch, tokens, mode, monkeypatch, precision_policy)
