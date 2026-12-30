"""One decoder output contract and mode-independent loss-module ownership."""
import copy
import pytest
import torch
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkForCausalLM, ArkModelOutput, ArkCausalLMOutput
from fla.models.ark.ark_aux_loss import AuxLoss
from tests.ark_execution_modes import MODES, TrainingExecution, check_result

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.usefixtures("deterministic_comparison"),
]


def make_model(fused=True):
    return ArkForCausalLM(ArkConfig(
        hidden_size=128, num_hidden_layers=1, num_heads=2, num_kv_heads=1,
        num_state_heads=1, intermediate_size=256, vocab_size=128,
        feature_map="1+elu", qk_norm=True,
        lora_rank_q=4, lora_rank_k=4, num_aux_queries=2, router_threshold=.5,
        use_nope=True, use_cache=False, fuse_cross_entropy=fused,
    )).cuda().float()


@pytest.fixture
def fixed_samples(monkeypatch):
    original = AuxLoss.compute_alignment_fused
    indices = torch.zeros(1, 2, device="cuda", dtype=torch.long)
    def alignment(self, **kwargs):
        kwargs["idx_override"] = indices
        return original(self, **kwargs)
    monkeypatch.setattr(AuxLoss, "compute_alignment_fused", alignment)
    return indices


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fused", [False, True])
def test_tuple_preserves_losses_and_gradients(mode, fused, fixed_samples, precision_policy):
    torch.manual_seed(324)
    model = make_model(fused).train()
    ids = torch.randint(0, 128, (1, 17), device="cuda")
    labels = ids.clone()
    delta = torch.zeros(1, 17, 128, device="cuda", requires_grad=True)
    def forward(ids, labels, delta, return_dict):
        output = model(inputs_embeds=model.model.embeddings(ids) + delta,
                       labels=labels, use_cache=False, return_dict=return_dict)
        if return_dict:
            return output.loss, output.aux_loss
        assert output[1] is not None
        return output[:2]
    run = TrainingExecution(lambda i, l, d: forward(i, l, d, False),
                            (ids, labels, delta), tuple(model.parameters()), mode)
    structured = TrainingExecution(lambda i, l, d: forward(i, l, d, True),
                                   (ids, labels, delta), tuple(model.parameters()), mode)
    for iteration in range(2):
        ids.random_(0, 128)
        labels.copy_(ids)
        labels[:, iteration::4] = -100
        fixed_samples.fill_(iteration * 8)
        model.model.budget_lambda.fill_(.1)
        expected = structured.run()
        model.model.budget_lambda.fill_(.1)
        actual = run.run()
        # Format parity must compare the same execution mode. Independent
        # numerical budgets remain in the whole-model and operation suites.
        check_result(actual, expected, precision_policy)
        router_index = next(i for i, (name, _) in enumerate(model.named_parameters())
                            if "router_proj.weight" in name)
        assert actual[1][router_index + 1].abs().sum() > 0


@pytest.mark.parametrize("first_training", [False, True])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_criterion_survives_mode_switches(first_training, fused, compiled, fixed_samples, precision_policy):
    torch.manual_seed(325)
    base = make_model(fused)
    model = copy.deepcopy(base)
    criteria = (model.cross_entropy, model.linear_cross_entropy)
    ids = torch.randint(0, 128, (1, 17), device="cuda")
    def run(m):
        def forward(ids):
            return m(input_ids=ids, labels=ids, use_cache=False).loss
        if compiled:
            forward = torch.compile(forward, fullgraph=True, dynamic=False,
                                    options={"triton.cudagraphs": False})
        return forward
    torch.compiler.reset()
    actual_forward = run(model)
    for training in (first_training, not first_training, first_training):
        model.train(training)
        fresh = copy.deepcopy(base).train(training)
        expected_forward = run(fresh)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actual = actual_forward(ids)
            expected = expected_forward(ids)
        torch.testing.assert_close(actual.double(), expected.double(), rtol=0, atol=0)
        assert model.cross_entropy is criteria[0]
        assert model.linear_cross_entropy is criteria[1]


def test_declared_output_fields_and_outer_tuple_layout(fixed_samples):
    model = make_model(False).train()
    model.config.return_dict = False
    ids = torch.zeros(1, 17, device="cuda", dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        inner = model.model(input_ids=ids, use_cache=False)
        outer = model(input_ids=ids, labels=ids, use_cache=False, return_dict=True)
        packed = model(input_ids=ids, labels=ids, use_cache=False,
                       output_hidden_states=True, return_dict=False)
        unlabeled = model(input_ids=ids, use_cache=False, return_dict=False)
    assert isinstance(inner, ArkModelOutput)
    assert inner["accumulated_aux_loss"] is inner.accumulated_aux_loss
    assert isinstance(outer, ArkCausalLMOutput)
    assert outer["aux_loss"] is outer.aux_loss
    assert len(packed) == 4  # loss, aux_loss, logits, hidden_states; no duplicate aux.
    assert packed[0].ndim == packed[1].ndim == 0
    assert packed[2].shape == (1, 17, 128)
    assert isinstance(packed[3], tuple)
    assert len(unlabeled) == 1 and unlabeled[0].shape == (1, 17, 128)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("smoothing,scale,z_scale", [(0., 1., 0.), (.1, .7, .02)])
def test_compiled_logits_loss_scalar_precision(compiled, dtype, smoothing, scale, z_scale, precision_policy):
    from fla.modules import FusedCrossEntropyLoss
    torch.manual_seed(326)
    x = torch.randn(3, 129, device="cuda", dtype=dtype, requires_grad=True)
    target = torch.tensor([0, -100, 128], device="cuda")
    criterion = FusedCrossEntropyLoss(label_smoothing=smoothing, logit_scale=scale,
                                     lse_square_scale=z_scale)
    def eager_loss(logits):
        scaled_logits = logits * scale
        loss = torch.nn.functional.cross_entropy(scaled_logits, target, label_smoothing=smoothing)
        return loss + z_scale * scaled_logits.logsumexp(-1)[target != -100].square().mean()

    baseline_x = x.detach().requires_grad_()
    baseline = eager_loss(baseline_x.float())
    upstream = torch.ones_like(baseline)
    baseline_grad, = torch.autograd.grad(baseline, baseline_x, upstream)
    reference_x = x.detach().double().requires_grad_()
    reference = eager_loss(reference_x)
    reference_grad, = torch.autograd.grad(reference, reference_x, upstream.double())
    torch.compiler.reset()
    run = torch.compile(criterion, fullgraph=True, dynamic=False) if compiled else criterion
    actual = run(x, target)
    assert actual.dtype == baseline.dtype == upstream.dtype == torch.float32
    actual_grad, = torch.autograd.grad(actual, x, upstream)
    assert actual_grad.dtype == baseline_grad.dtype == x.dtype
    precision_policy.assert_close(actual, reference, baseline=baseline, kind="forward")
    precision_policy.assert_close(actual_grad, reference_grad, baseline=baseline_grad, kind="backward")


def test_logits_to_keep_preserves_full_training_loss_and_gradients(fixed_samples, precision_policy):
    torch.manual_seed(325)
    model = make_model(fused=False).train()
    ids = torch.randint(0, 128, (1, 17), device="cuda")

    def run(keep):
        model.zero_grad(set_to_none=True)
        model.model.budget_lambda.fill_(.1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(input_ids=ids, labels=ids, logits_to_keep=keep, return_dict=True)
        output.loss.backward()
        grads = {name: p.grad for name, p in model.named_parameters()}
        return output.logits.detach(), output.loss.detach(), grads

    logits, loss, grads = run(0)
    last, limited_loss, limited_grads = run(1)
    assert logits.shape == (1, 17, 128)
    torch.testing.assert_close(last, logits[:, -1:], rtol=0, atol=0)
    torch.testing.assert_close(limited_loss, loss, rtol=0, atol=0)
    torch.testing.assert_close(limited_grads, grads, rtol=0, atol=0)
