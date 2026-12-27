"""Model prefill metadata, route masks, and causal-count integration."""

import inspect

import pytest
import torch

import fla.ops.ark.attention as attention_module
from fla.models.ark.ark_cache import StaticArkCache
from fla.models.ark.modeling_ark import ArkBlock
from tests.models.ark_test_helpers import _small_config, _small_inference_model


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("length", [1, 65])
@pytest.mark.parametrize("checkpoint", [None, False, True])
def test_shared_offsets_match_local_offsets_and_survive_other_forwards(
    monkeypatch, length, checkpoint, precision_policy
):
    torch.manual_seed(17)
    config = _small_config("1+elu", num_hidden_layers=2)
    model = _small_inference_model(config)
    # Avoid unrelated auxiliary training objectives, while exercising gradients.
    if checkpoint is not None:
        model.train()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": checkpoint}
        )
    ids = torch.randint(0, config.vocab_size, (1, length), device="cuda")
    original = ArkBlock.forward
    seen = []
    from fla.ops.ark.packed_forgetting_attention import packed_causal as pc
    attention = pc._launch_packed_attention_forward

    def observed(*args, **kwargs):
        seen.append(args[4] if len(args) > 4 else kwargs["q_pos_start"])
        return attention(*args, **kwargs)

    monkeypatch.setattr(pc, "_launch_packed_attention_forward", observed)

    def local(self, *args, **kwargs):
        bound = inspect.signature(original).bind(self, *args, **kwargs)
        bound.arguments["prefill_q_pos_start"] = None
        return original(*bound.args, **bound.kwargs)

    reference = None
    for shared in [False, True]:
        monkeypatch.setattr(ArkBlock, "forward", original if shared else local)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(41)
        seen.clear()
        out = model(input_ids=ids, use_cache=False, return_dict=True).logits
        offsets = seen[:2]
        assert len(offsets) == 2
        assert (offsets[0].data_ptr() == offsets[1].data_ptr()) == shared
        assert all(torch.count_nonzero(x).item() == 0 for x in offsets)
        # A later invocation may not mutate/reuse the offsets saved by this one.
        with torch.no_grad():
            model(input_ids=ids, use_cache=False, return_dict=True)
        assert seen[2].data_ptr() != offsets[0].data_ptr()
        out.float().square().mean().backward()
        grads = {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }
        if reference is None:
            reference = out.detach().clone(), grads
        else:
            torch.testing.assert_close(out, reference[0], rtol=0, atol=0)
            assert grads.keys() == reference[1].keys()
            for name, grad in grads.items():
                # Tight FP32 backward comparison; independent launches contain atomics.
                precision_policy.assert_close(grad, reference[1][name], kind="state")
                torch.testing.assert_close(
                    grad, reference[1][name], rtol=1e-4, atol=1e-5, msg=name
                )


@pytest.mark.parametrize("nope", [False, True])
@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("inference", [False, True])
def test_prefill_cache_uses_actual_per_head_route_mask(monkeypatch, threshold, inference, nope):
    config = _small_config("1+elu", num_hidden_layers=2)
    config.use_nope = nope
    config.num_heads = 6
    config.num_kv_heads = config.num_state_heads = 3
    config.router_threshold = threshold
    model = _small_inference_model(config)
    batch, length = 2, 65
    token = torch.arange(length, device="cuda")
    mask = torch.stack((token < 0, token >= 0, token % 2 == 0), -1)
    masks = [torch.stack((mask, mask.roll(1, -1))),
             torch.stack((mask.roll(2, -1), mask.flip(0)))]
    # Supply the authoritative producer output directly. This tests the cache
    # consumer independently of how a learned router constructs its mask.
    selected_by_logits = {}
    for layer, selected in zip(model.model.layers, masks):
        def record_logits(module, args, outputs, selected=selected):
            selected_by_logits[outputs["router_proj"].data_ptr()] = selected
        layer.attn.input_proj.register_forward_hook(record_logits)
    def prepared_masks(logits, threshold, heads, *, return_scores):
        selected = selected_by_logits[logits.data_ptr()]
        return None, selected, (~selected).unsqueeze(-1)
    monkeypatch.setattr(attention_module, "routing_masks_from_logits", prepared_masks)
    cache = StaticArkCache(config=config, batch_size=batch, max_cache_len=length+9,
                           device=torch.device("cuda"), dtype=torch.float32)
    ids = torch.randint(0, config.vocab_size, (batch, length), device="cuda")
    with torch.inference_mode() if inference else torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True,
                    return_dict=True, logits_to_keep=1)
    assert torch.isfinite(out.logits).all()
    for state, selected in zip(cache.states, masks):
        if nope:
            assert torch.count_nonzero(state._log_cum) == 0
        torch.testing.assert_close(state._n_valid, selected.sum(1).to(torch.int32), rtol=0, atol=0)
        for b in range(batch):
            for h in range(3):
                expected = token[selected[b, :, h]]
                n = expected.numel()
                torch.testing.assert_close(state._key_idx[b, :n, h], expected, check_dtype=False, rtol=0, atol=0)
                assert (state._key_idx[b, n:length, h] == -1).all()
                if nope:
                    assert torch.count_nonzero(state._logk[b, :n, h]) == 0


@torch.inference_mode()
def test_static_prefill_routing_fixture_allows_natural_decode(state_dtype):
    from benchmarks.prefill_routing import StaticPrefillRouting

    config = _small_config("1+elu", num_hidden_layers=1, state_dtype=state_dtype)
    model = _small_inference_model(config)
    fixture = StaticPrefillRouting(model, batch=1, prompt_length=64, seed=123)
    cache = StaticArkCache(config=config, batch_size=1, max_cache_len=66,
                           device=torch.device("cuda"), dtype=torch.float32)
    ids = torch.randint(0, config.vocab_size, (1, 64), device="cuda")
    try:
        model(input_ids=ids, past_key_values=cache, use_cache=True,
              return_dict=True, logits_to_keep=1)
        output = model(input_ids=ids[:, :1], past_key_values=cache, use_cache=True,
                       return_dict=True, logits_to_keep=1)
        assert torch.isfinite(output.logits).all()
        assert cache.get_seq_length() == 65
    finally:
        fixture.close()


@pytest.mark.parametrize('nope',[False,True])
def test_model_prefill_causal_counts_preserve_outputs_and_gradients(monkeypatch,nope):
    torch.manual_seed(73)
    config=_small_config('1+elu',num_hidden_layers=2)
    config.use_nope=nope
    model=_small_inference_model(config)
    model.train()
    ids=torch.randint(0,config.vocab_size,(2,65),device='cuda')
    original=attention_module.compress_kv
    seen=[]
    def run(search):
        def pack(*args,**kwargs):
            assert kwargs['return_causal_counts']
            result=original(*args,**kwargs)
            seen.append(result[4])
            return (*result[:4],None) if search else result
        monkeypatch.setattr(attention_module,'compress_kv',pack)
        model.zero_grad(set_to_none=True)
        logits=model(input_ids=ids,use_cache=False,return_dict=True).logits
        logits.float().square().mean().backward()
        return logits.detach().clone(),{n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
    a,ga=run(True);b,gb=run(False)
    assert len(seen)==4
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert ga.keys()==gb.keys()
    for name in ga:torch.testing.assert_close(ga[name],gb[name],rtol=0,atol=0)

