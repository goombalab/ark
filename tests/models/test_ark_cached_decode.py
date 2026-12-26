"""Ark cached generation, log-state recurrence, replay, and failure recovery."""

from __future__ import annotations

import pytest
import torch

import fla.ops.ark.attention as attention_module
from fla.models.ark.ark_cache import StaticArkCache, StaticArkLayerState
from fla.models.ark.modeling_ark import ArkForCausalLM
from fla.ops.ark.log_state_recurrence import fused_decode_step_logstate
from fla.ops.ark.state import LogArkState
from tests.models.ark_test_helpers import _small_config, _small_inference_model


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark cached decode is CUDA-only')
def test_ark_generation_disables_default_dynamic_cache():
    assert ArkForCausalLM._is_stateful is True
    assert ArkForCausalLM._supports_default_dynamic_cache() is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark cached decode is CUDA-only')
def test_default_greedy_generation_allocates_static_ark_cache(
    monkeypatch: pytest.MonkeyPatch,
    state_dtype,
):
    config = _small_config("relu", state_dtype=state_dtype)
    config.eos_token_id = None
    config.pad_token_id = 0
    model = _small_inference_model(config)
    input_ids = torch.randint(1, config.vocab_size, (1, 8), device="cuda")
    allocations = []
    original_init = StaticArkCache.__init__

    def observed_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        allocations.append(self)

    monkeypatch.setattr(StaticArkCache, "__init__", observed_init)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
        )

    assert generated.shape == (1, input_ids.shape[1] + 2)
    assert len(allocations) == 1
    # GenerationMixin reserves max_length - 1: the final generated token is
    # returned without another model invocation, so it never enters the cache.
    assert allocations[0].get_max_cache_shape() == input_ids.shape[1] + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark cached decode is CUDA-only')
@pytest.mark.parametrize("feature_map", ["exp", "1+elu", "relu"])
@pytest.mark.parametrize("prefill_length", [64, 231])
def test_model_cached_decode_uses_log_state(
    feature_map: str,
    prefill_length: int,
    monkeypatch: pytest.MonkeyPatch,
    state_dtype,
):
    config = _small_config(feature_map, state_dtype=state_dtype)
    model = _small_inference_model(config)
    cache = StaticArkCache(
        config,
        batch_size=1,
        max_cache_len=prefill_length + 4,
        device=torch.device("cuda"),
        dtype=torch.float32,
    )
    ids = torch.randint(
        0,
        config.vocab_size,
        (1, prefill_length),
        generator=torch.Generator(device="cuda").manual_seed(9301),
        device="cuda",
    )
    calls = 0
    decoder_name = "fused_decode_step_logstate"
    original = getattr(attention_module, decoder_name)

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(attention_module, decoder_name, counted)
    with torch.inference_mode():
        result = model(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        state = result.past_key_values[0].recurrent_state
        assert isinstance(state, LogArkState)
        assert state[0].dtype == state_dtype
        assert state[1].dtype == state_dtype
        first_ptr = state[0].data_ptr()
        second_ptr = state[1].data_ptr()

        next_id = result.logits[:, -1].argmax(dim=-1, keepdim=True)
        for _ in range(2):
            result = model(
                input_ids=next_id,
                past_key_values=result.past_key_values,
                use_cache=True,
                return_dict=True,
            )
            assert torch.isfinite(result.logits).all()
            next_id = result.logits[:, -1].argmax(dim=-1, keepdim=True)

    assert calls == 2
    final_state = result.past_key_values[0].recurrent_state
    assert isinstance(final_state, LogArkState)
    # Model decode updates the cache-owned recurrent state in place.
    assert final_state[0].data_ptr() == first_ptr
    assert final_state[1].data_ptr() == second_ptr
    assert torch.isfinite(final_state[0]).all()
    assert (
        torch.isfinite(final_state.log_mass)
        | torch.isneginf(final_state.log_mass)
    ).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark cached decode is CUDA-only')
def test_later_layer_prefill_failure_propagates(
    monkeypatch: pytest.MonkeyPatch,
    state_dtype,
):
    config = _small_config("exp", num_hidden_layers=2, state_dtype=state_dtype)
    model = _small_inference_model(config)
    cache = StaticArkCache(
        config,
        batch_size=1,
        max_cache_len=12,
        device=torch.device("cuda"),
        dtype=torch.float32,
    )
    ids = torch.randint(0, config.vocab_size, (1, 8), device="cuda")
    prefill_name = "normalized_ark_log_feature_prefill"
    original_prefill = getattr(attention_module, prefill_name)
    calls = 0

    def fail_in_second_layer(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic later-layer prefill failure")
        return original_prefill(*args, **kwargs)

    with torch.inference_mode():
        with monkeypatch.context() as patch:
            patch.setattr(attention_module, prefill_name, fail_in_second_layer)
            with pytest.raises(
                RuntimeError, match="synthetic later-layer prefill failure"
            ):
                model(
                    input_ids=ids,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )

        assert calls == 2
        assert cache.get_seq_length() == 0
        completed = cache[0].export_attention_state()
        assert completed.initialized is True
        assert torch.all(completed.pos == ids.shape[1])
        assert cache[0].recurrent_state is not None

        cache = StaticArkCache(config, 1, 12, torch.device("cuda"), torch.float32)
        retried = model(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        assert torch.isfinite(retried.logits).all()
        assert cache.get_seq_length() == ids.shape[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark cached decode is CUDA-only')
@pytest.mark.parametrize("failed_layer", [1, 2])
def test_inplace_decode_failure_propagates(failed_layer, monkeypatch, state_dtype):
    config = _small_config("exp", num_hidden_layers=2, state_dtype=state_dtype)
    model = _small_inference_model(config)
    cache = StaticArkCache(config, 1, 16, torch.device("cuda"), torch.float32)
    ids = torch.randint(0, config.vocab_size, (1, 8), device="cuda")
    with torch.inference_mode():
        model(ids, past_key_values=cache, use_cache=True)
        for state in cache.states:
            assert not hasattr(state, "_h_mean_next")
        original = attention_module.fused_decode_step_logstate
        calls = 0
        def fail(*args, **kwargs):
            nonlocal calls
            calls += 1
            result = original(*args, **kwargs)
            if calls == failed_layer:
                raise RuntimeError("synthetic after-update failure")
            return result
        with monkeypatch.context() as patch:
            patch.setattr(attention_module, "fused_decode_step_logstate", fail)
            with pytest.raises(RuntimeError, match="after-update"):
                model(ids[:, :1], past_key_values=cache, use_cache=True)
        assert calls == failed_layer
        assert cache.get_seq_length() == ids.shape[1]
        for layer, state in enumerate(cache.states, start=1):
            expected_pos = ids.shape[1] + int(layer <= failed_layer)
            assert torch.all(state.export_attention_state().pos == expected_pos)

        cache = StaticArkCache(config, 1, 16, torch.device("cuda"), torch.float32)
        model(ids, past_key_values=cache, use_cache=True)
        result = model(ids[:, :1], past_key_values=cache, use_cache=True)
        assert torch.isfinite(result.logits).all()


T_PREFILL = 257


DTYPE = torch.bfloat16


def test_prefill_initializer_sets_pre_update_snapshot(monkeypatch):
    """Pin the initializer on CPU so non-GPU CI also catches the rewind."""
    def fake_compress_kv_into(*, K, V, Kc, Vc, key_idx, n_valid, **_):
        Kc.copy_(K)
        Vc.copy_(V)
        indices = torch.arange(K.shape[1], dtype=key_idx.dtype).view(1, -1, 1)
        key_idx.copy_(indices.expand_as(key_idx))
        n_valid.fill_(K.shape[1])

    monkeypatch.setattr("fla.models.ark.ark_cache.compress_kv_into", fake_compress_kv_into)
    state = StaticArkLayerState(1, T_PREFILL + 1, 1, 4, 2, 2, torch.device("cpu"), DTYPE)
    k = torch.zeros(1, T_PREFILL, 1, 2, dtype=DTYPE)
    v = torch.zeros_like(k)
    log_cum = torch.zeros(1, T_PREFILL, 4, dtype=torch.float32)
    is_softmax = torch.ones(1, T_PREFILL, 1, dtype=torch.bool)

    state.init_from_prefill(k, v, log_cum, is_softmax)

    assert state._pos.tolist() == [T_PREFILL]
    assert state._q_pos_start.tolist() == [T_PREFILL - 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_prefill_and_decode_commit_positions_and_outputs(state_dtype, precision_policy):
    """Second-token output catches a cache position rewind after the first step."""
    torch.manual_seed(0)
    hq, hk, d = 16, 4, 64
    state = StaticArkLayerState(1, T_PREFILL + 4, hk, hq, d, d, torch.device('cuda'), DTYPE,
                                recurrent_state_dtype=state_dtype)
    recurrent = LogArkState(
        torch.zeros(1, hk, d, d, device='cuda', dtype=state_dtype),
        torch.full((1, hk, d), -torch.inf, device='cuda', dtype=state_dtype),
    )
    keys = torch.randn(1, T_PREFILL, hk, d, device='cuda', dtype=DTYPE) * .1
    values = torch.randn_like(keys) * .1
    decay = -torch.rand(1, T_PREFILL, hk, device='cuda') * .05
    timeline = decay.cumsum(1)
    state.init_from_prefill(keys, values, timeline, torch.ones(1, T_PREFILL, hk, device='cuda', dtype=torch.bool))
    for step in range(2):
        query = torch.randn(1, 1, hq, d, device='cuda', dtype=DTYPE) * .1
        new_key = torch.randn(1, 1, hk, d, device='cuda', dtype=DTYPE) * .1
        new_value = torch.randn_like(new_key) * .1
        new_decay = -torch.rand(1, 1, hk, device='cuda') * .05
        state.step(new_key, new_value, torch.ones(1, hk, device='cuda', dtype=torch.bool), new_decay)
        keys = torch.cat((keys, new_key), 1)
        values = torch.cat((values, new_value), 1)
        timeline = torch.cat((timeline, timeline[:, -1:] + new_decay), 1)
        attention = state.get_attn_inputs()
        output, recurrent = fused_decode_step_logstate(
            initial_state=recurrent,
            final_state_buffers=LogArkState(*(torch.empty_like(x) for x in recurrent)),
            q_feature_log=torch.full_like(query, -torch.inf, dtype=torch.float32),
            k_feature_log=torch.full_like(new_key, -torch.inf, dtype=torch.float32),
            v_linear=torch.zeros_like(new_value), logf_linear=new_decay, q_attn=query,
            k_buf=attention.k, v_buf=attention.v,
            key_idx=attention.key_idx, q_pos_start=attention.q_pos_start,
            logf_cumsum=attention.log_cum, logk_buf=attention.logk, n_valid=attention.n_valid,
            attention_scale=d**-.5, linear_scale=d**-.5,
            linear_route=torch.zeros_like(new_decay, dtype=torch.bool).unsqueeze(-1),
        )
        repeated_keys = keys.double().repeat_interleave(hq // hk, 2)
        repeated_values = values.double().repeat_interleave(hq // hk, 2)
        logits = (query.double() * repeated_keys).sum(-1) * d**-.5
        logits += (timeline[:, -1:].double() - timeline.double()).repeat_interleave(hq // hk, 2)
        reference = (logits.softmax(1)[..., None] * repeated_values).sum(1, keepdim=True)
        scores = (query.float() * repeated_keys.float()).sum(-1).to(query.dtype).float() * d**-.5
        scores += (timeline[:, -1:].float() - timeline.float()).repeat_interleave(hq // hk, 2)
        probs = scores.softmax(1).to(values.dtype).float()
        low = (probs[..., None] * repeated_values.float()).sum(1, keepdim=True).to(output.dtype)
        precision_policy.assert_close(output.double(), reference, baseline=low, kind="forward")
        torch.testing.assert_close(output, reference.to(output.dtype), atol=1e-4, rtol=0)
        assert state._pos.tolist() == [T_PREFILL + step + 1]
        assert state._q_pos_start.tolist() == [T_PREFILL + step]
        assert attention.n_valid.tolist() == [[T_PREFILL + step + 1] * hk]
        assert attention.key_idx[:, T_PREFILL:T_PREFILL + step + 1].tolist() == [[[T_PREFILL + i] * hk for i in range(step + 1)]]
        torch.testing.assert_close(attention.logk[:, :timeline.shape[1]], timeline, rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('graph', [False, True])
@torch.inference_mode()
def test_inplace_replay_export_reset(dtype, graph, state_dtype):
    torch.manual_seed(123)
    config = _small_config('relu', num_hidden_layers=2, state_dtype=state_dtype)
    model = ArkForCausalLM(config).cuda().to(dtype).eval()
    caches = [StaticArkCache(config, 2, 64, torch.device('cuda'), dtype) for _ in range(2)]
    prompt = torch.randint(0, config.vocab_size, (2, 8), device='cuda')
    token = torch.randint(0, config.vocab_size, (2, 1), device='cuda')
    def step(cache):
        return model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
    def check():
        for a,b in zip(*[c.states for c in caches]):
            for x,y in zip(a.recurrent_state,b.recurrent_state):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
            for name in ('_pos','_n_valid','_last_log_cum'):
                torch.testing.assert_close(getattr(a,name),getattr(b,name),rtol=0,atol=0)
    for cycle in range(2):
        for cache in caches:
            if cycle: cache.reset()
            model(input_ids=prompt,past_key_values=cache,use_cache=True,logits_to_keep=1)
        check()
        if graph:
            graphs=[];outs=[]
            # Warm both equally; capture both equally advances one logical step.
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for cache in caches: step(cache)
            stream.synchronize();torch.cuda.current_stream().wait_stream(stream)
            for cache in caches:
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream): out=step(cache)
                graphs.append(g);outs.append(out)
            check()
        for i in range(7):
            if graph:
                for g in graphs:g.replay()
                values=outs
            else: values=[step(c) for c in caches]
            torch.testing.assert_close(*values,rtol=0,atol=0);check()
        for cache in caches:
            for state in cache.states:
                assert not hasattr(state, "_h_mean_next")


@torch.inference_mode()
def test_inplace_state_export_is_live_storage(state_dtype):
    from fla.ops.ark.state import LogArkState
    config = _small_config('relu', state_dtype=state_dtype)
    cache = StaticArkCache(config, 1, 16, torch.device('cuda'), torch.bfloat16)
    st = cache.states[0]
    state = LogArkState(torch.ones(1, 1, 16, 16, device='cuda'), torch.zeros(1, 1, 16, device='cuda'))
    st.initialize_recurrent_state(state)
    exported = st.recurrent_state
    current, scratch = st.get_log_decode_state_buffers()
    for actual, expected in zip(exported, current):
        assert actual.data_ptr() == expected.data_ptr()
    assert scratch.data_ptr() != current.log_mass.data_ptr()
    assert scratch.numel() == current.log_mass.numel()
    assert not hasattr(st, "_h_mean_next")



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_nope", [False, True])
@pytest.mark.parametrize("strided_logits", [False, True])
@pytest.mark.parametrize("route_shift", [0., .5])
@torch.inference_mode()
def test_decode_fuses_postprocessing_when_eligible(monkeypatch, state_dtype, use_nope, strided_logits, precision_policy, route_shift):
    from fla.ops.ark import cache_update
    config = _small_config("1+elu", state_dtype=state_dtype)
    config.use_nope = use_nope
    batch = 2 if strided_logits else 1
    if strided_logits:
        config.num_kv_heads = config.num_state_heads = 2
    model = _small_inference_model(config).bfloat16()
    for block in model.model.layers:
        block.attn.input_proj.register_forward_hook(
            lambda module, args, values: {**values, "router_proj": values["router_proj"] + route_shift})
    cache = StaticArkCache(config, batch, 16, torch.device("cuda"), torch.bfloat16)
    ids = torch.randint(0, config.vocab_size, (batch, 4), device="cuda")
    model(input_ids=ids, past_key_values=cache, use_cache=True)
    before = tuple(tuple(x.data_ptr() for x in st.recurrent_state) for st in cache.states)
    if strided_logits:
        import fla.layers.ark as ark_layer
        original_project = ark_layer.project_ark
        def project(*args, **kwargs):
            result = original_project(*args, **kwargs)
            decay = result.decay_logits.transpose(0, 2).contiguous().transpose(0, 2)
            router = result.router_logits.transpose(0, 2).contiguous().transpose(0, 2)
            assert not decay.is_contiguous() and not router.is_contiguous()
            return result._replace(decay_logits=decay, router_logits=router)
        monkeypatch.setattr(ark_layer, "project_ark", project)
    # Inspect the public feature contract at its consumer, after cache update.
    from fla.ops.ark import attention
    from fla.ops.ark.routing import logit_threshold
    original_prepare = attention._prepare_features
    ready = []
    def inspect(projected, normalized, *completed):
        result = original_prepare(projected, normalized, *completed)
        expected = result.router_logits.float() > logit_threshold(config.router_threshold)
        assert torch.equal(result.is_softmax, expected)
        assert torch.equal(result.is_linear, (~expected).unsqueeze(-1))
        expected_decay = torch.nn.functional.logsigmoid(projected.decay_logits.double()) / config.gate_logit_normalizer
        baseline = torch.nn.functional.logsigmoid(projected.decay_logits.float()) / config.gate_logit_normalizer
        precision_policy.assert_close(result.logf.double(), expected_decay, baseline=baseline.double(), kind="forward")
        assert not hasattr(result, "cache_postprocess")
        ready.append(True)
        return result
    monkeypatch.setattr(attention, "_prepare_features", inspect)
    calls = []
    original = cache_update.cache_decode_step
    def observe(*args, **kwargs):
        calls.append(kwargs.get("raw_decay") is not None)
        return original(*args, **kwargs)
    monkeypatch.setattr(cache_update, "cache_decode_step", observe)
    output = model(input_ids=ids[:, :1], past_key_values=cache, use_cache=True)
    assert torch.isfinite(output.logits).all()
    eligible = torch.cuda.get_device_capability() == (9, 0) and not use_nope
    assert calls == [eligible] * config.num_hidden_layers
    assert ready == [True] * config.num_hidden_layers
    for st, pointers in zip(cache.states, before):
        assert tuple(x.data_ptr() for x in st.recurrent_state) == pointers
