"""FP32 parameters with BF16 autocast: selected-policy comparisons plus the explicit whole-model 0.5% gradient gate.

The FP64 oracle replaces attention VJPs only; forward activations/routes and
all other model derivatives use the same implementation on both sides.
"""
import pytest
import torch
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkForCausalLM
from tests.models.ark_backward_reference import install_attention_vjps


@pytest.fixture(autouse=True)
def fixed_reference_routes(monkeypatch):
    from fla.ops.ark import attention
    original = attention.routing_masks_from_logits

    def prepare(logits, threshold, heads, **kwargs):
        scores, soft, linear = original(logits, threshold, heads, **kwargs)
        mask = getattr(logits, "_test_route_mask", None)
        if mask is not None:
            soft, linear = mask, (~mask).unsqueeze(-1)
        return scores, soft, linear

    monkeypatch.setattr(attention, "routing_masks_from_logits", prepare)


def make_model(batch,tokens, *, saturated=False):
    torch.manual_seed(1234)
    model=ArkForCausalLM(ArkConfig(hidden_size=512,num_hidden_layers=8,num_heads=4,num_kv_heads=1,num_state_heads=1,intermediate_size=1024,vocab_size=512,feature_map="1+elu",qk_norm=True,lora_rank_q=8,lora_rank_k=8,num_aux_queries=2,router_threshold=.9,use_nope=True,use_cache=False)).cuda().float().train()
    for i,block in enumerate(model.model.layers):
        attn=block.attn;attn.set_metrics_enabled(router_stats=False)
        generator=torch.Generator(device="cuda").manual_seed(4321+1009*i)
        mask=torch.rand(batch,tokens,1,device="cuda",generator=generator)>.9
        def fixed_logits(module, args, outputs, selected=mask):
            logits = outputs["router_proj"]
            if saturated:
                fixed = torch.where(selected, 16., -16.).to(logits.dtype)
                logits = logits + (fixed - logits).detach()
            # Control hard selection without changing the learned logit values
            # or their auxiliary-loss VJP. Saturation is a separate workload.
            logits._test_route_mask = selected
            return {**outputs, "router_proj": logits}
        attn.input_proj.register_forward_hook(fixed_logits)
    return model


def snapshot(model,ids):
    hidden={}
    handle=model.model.register_forward_hook(lambda m,a,o:hidden.update(value=o.last_hidden_state.detach()))
    torch.manual_seed(9876);torch.cuda.manual_seed_all(9876)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out=model(input_ids=ids,labels=ids,use_cache=False,return_dict=True)
    (out.loss+out.aux_loss).backward()
    handle.remove()
    grads=[]
    for name,p in model.named_parameters():
        assert p.dtype == torch.float32, name
        assert p.grad is not None,name
        assert p.grad.dtype == torch.float32, name
        assert torch.isfinite(p.grad).all(),name
        grads.append(p.grad.detach().flatten().float())
    return hidden['value'],torch.cat(grads)


@pytest.mark.parametrize("batch,tokens", [(1,17),(2,65)])
@pytest.mark.parametrize("saturated", [False, True], ids=["learned_logits", "saturated_logits"])
def test_whole_model_attention_backward_budget(batch,tokens,precision_policy,monkeypatch,record_property,saturated):
    ids=torch.randint(0,512,(batch,tokens),device="cuda",generator=torch.Generator(device="cuda").manual_seed(7654))
    candidate=make_model(batch,tokens,saturated=saturated)
    actual_hidden,actual=snapshot(candidate,ids)
    del candidate
    baseline_model=make_model(batch,tokens,saturated=saturated)
    with monkeypatch.context() as patch:
        install_attention_vjps(patch, eager=True)
        baseline_hidden,baseline=snapshot(baseline_model,ids)
    del baseline_model
    reference_model=make_model(batch,tokens,saturated=saturated)
    with monkeypatch.context() as patch:
        install_attention_vjps(patch)
        reference_hidden,reference=snapshot(reference_model,ids)
    assert torch.equal(actual_hidden,baseline_hidden)
    assert torch.equal(actual_hidden,reference_hidden)
    precision_policy.assert_close(actual.double(),reference.double(),baseline=baseline.double(),kind="backward")
    # Additional acceptance requirement requested for whole-model gradients. It
    # supplements rather than replaces the selected baseline-budget/fixed-budget policy.
    error=(actual.double()-reference.double()).norm()/reference.double().norm()
    record_property("gradient_nrms", float(error))
    assert error <= .005, f"whole-model gradient NRMS {float(error):.6%} exceeds 0.5%"


@pytest.mark.parametrize("reentrant", [True, False])
def test_checkpoint_preserves_forward_and_gradients(reentrant, precision_policy):
    ids = torch.randint(0, 512, (1, 17), device="cuda")
    plain = make_model(1, 17)
    expected_hidden, expected_gradients = snapshot(plain, ids)
    del plain
    checkpointed = make_model(1, 17)
    checkpointed.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": reentrant}
    )
    hidden, gradients = snapshot(checkpointed, ids)
    assert torch.equal(hidden, expected_hidden)
    torch.testing.assert_close(gradients.double(), expected_gradients.double(), rtol=0, atol=0)
    assert torch.equal(gradients, expected_gradients)
