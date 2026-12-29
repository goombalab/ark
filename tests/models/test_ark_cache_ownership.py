"""CPU tests for Ark cache ownership and state-transition APIs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import fla.layers.ark as ark_module
import fla.ops.ark.attention as attention_module
import fla.models.ark.ark_cache as cache_module
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.ark_cache import StaticArkCache, StaticArkLayerState
from fla.models.ark.modeling_ark import ArkForCausalLM
from fla.ops.ark.state import LogArkState
from transformers import GenerationConfig


def _layer_state(recurrent_state_dtype=torch.float32) -> StaticArkLayerState:
    return StaticArkLayerState(
        B=2,
        max_cache_len=8,
        H_kv=1,
        H_q=2,
        D=3,
        Dv=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
        recurrent_state_dtype=recurrent_state_dtype,
    )


@pytest.mark.parametrize("with_existing_cache", [False, True])
def test_generation_rejects_beam_search_before_allocating_cache(
    with_existing_cache: bool,
):
    config = ArkConfig(
        hidden_size=16,
        hidden_ratio=2,
        num_hidden_layers=1,
        num_heads=2,
        num_kv_heads=1,
        num_state_heads=1,
        head_qk_dim=8,
        head_v_dim=8,
        feature_map="relu",
        vocab_size=32,
        use_output_gate=False,
        fuse_norm=False,
        fuse_swiglu=False,
        fuse_cross_entropy=False,
    )
    model = ArkForCausalLM(config)
    generation_config = GenerationConfig(use_cache=True, num_beams=2)
    model_kwargs = {}
    if with_existing_cache:
        model_kwargs["past_key_values"] = StaticArkCache(
            config=config,
            batch_size=2,
            max_cache_len=8,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    with pytest.raises(ValueError, match="does not support beam search"):
        model._prepare_cache_for_generation(
            generation_config,
            model_kwargs,
            assistant_model=None,
            batch_size=1,
            max_cache_length=8,
            device=torch.device("cpu"),
        )


def test_decode_exposes_live_state_without_revalidation(
    monkeypatch: pytest.MonkeyPatch,
    state_dtype,
):
    state = _layer_state(state_dtype)
    with pytest.raises(RuntimeError, match="initialized recurrent state"):
        state.get_log_decode_state_buffers()
    initial = LogArkState(
        torch.zeros(2, 1, 3, 4),
        torch.full((2, 1, 3), -torch.inf),
    )
    state.initialize_recurrent_state(initial)
    def unexpected_validation(*args, **kwargs):
        raise AssertionError("accessing decode state performed numerical validation")

    monkeypatch.setattr(torch, "isfinite", unexpected_validation)
    buffers = state.get_log_decode_state_buffers()
    assert isinstance(buffers, cache_module.LogDecodeBuffers)
    current, scratch = buffers
    assert buffers.state is current
    assert buffers.log_mass_scratch is scratch
    assert current.mean is state._h_mean
    assert current.log_mass is state._h_log_mass
    assert scratch is state._h_log_mass_next
    assert scratch.shape == current.log_mass.shape
    assert scratch.dtype == current.log_mass.dtype
    assert scratch.device == current.log_mass.device
    assert not torch._C._is_alias_of(scratch, current.log_mass)


def test_cold_recurrent_initialization_rejects_unknown_state_head_layout():
    state = _layer_state()
    with pytest.raises(ValueError, match="H in"):
        state.initialize_recurrent_state(
            LogArkState(
                torch.zeros(2, 3, 3, 4),
                torch.zeros(2, 3, 3),
            )
        )


def test_attention_state_export_preserves_arena_references(monkeypatch):
    from tests.ops.ark_packing_reference import pack_prefill_reference

    monkeypatch.setattr(cache_module, "pack_prefill_cache", pack_prefill_reference)
    state = _layer_state()
    state.init_from_prefill(
        torch.zeros(2, 3, 1, 3),
        torch.zeros(2, 3, 1, 4),
        torch.zeros(2, 3, 1),
        torch.ones(2, 3, 1, dtype=torch.bool),
    )
    exported = state.export_attention_state()
    assert exported.initialized is True
    for name in exported._fields[:-1]:
        assert getattr(exported, name) is getattr(state, f"_{name}")
    prefill = state.get_prefill_attn_inputs()
    for name in prefill._fields:
        assert getattr(prefill, name) is getattr(exported, name)


def test_one_token_prompt_with_fresh_cache_is_prefill():
    state = _layer_state()

    is_decode = ark_module._validate_forward_contract(
        hidden_states=torch.zeros(2, 1, 6),
        attention_mask=None,
        layer_state=state,
        cu_seqlens=None,
        use_cache=True,
        output_attentions=False,
        kwargs={},
    )

    assert is_decode is False


def test_unpadded_prefill_attention_mask_is_accepted():
    state = _layer_state()

    is_decode = ark_module._validate_forward_contract(
        hidden_states=torch.zeros(2, 3, 6),
        attention_mask=torch.ones(2, 3, dtype=torch.bool),
        layer_state=state,
        cu_seqlens=None,
        use_cache=True,
        output_attentions=False,
        kwargs={},
    )

    assert is_decode is False


def test_grouped_decay_debug_check_uses_device_assertion(
    monkeypatch: pytest.MonkeyPatch,
):
    captured = {}

    def capture_assert(condition, message):
        captured["condition"] = condition
        captured["message"] = message

    monkeypatch.setenv("DEBUG_MODE", "1")
    monkeypatch.setattr(torch, "_assert_async", capture_assert)
    cache_module.cache_update.assert_grouped_last_dim(
        torch.tensor([[1.0, 2.0]]),
        1,
        name="test decay",
    )

    assert captured["condition"].shape == ()
    assert not captured["condition"].item()
    assert "values must match within each KV group" in captured["message"]


def _seed_decode_state(state: StaticArkLayerState) -> None:
    """Give every persistent attention buffer observable pre-step contents."""

    for tensor in (
        state._k,
        state._v,
        state._log_cum,
        state._logk,
        state._last_log_cum,
    ):
        values = torch.arange(tensor.numel(), dtype=tensor.dtype).reshape_as(tensor)
        tensor.copy_(values / max(tensor.numel(), 1))
    state._key_idx.copy_(
        torch.arange(state._key_idx.numel(), dtype=torch.long).reshape_as(
            state._key_idx
        )
    )
    state._n_valid.copy_(torch.tensor([[1], [3]], dtype=torch.int32))
    state._pos.copy_(torch.tensor([4, 5], dtype=torch.int64))
    state._q_pos_start.copy_(
        torch.tensor([3, 4], dtype=torch.int32)
    )
    state._initialized = True


def _clone_attention_state(state: StaticArkLayerState):
    exported = state.export_attention_state()
    return {
        name: getattr(exported, name).clone()
        for name in exported._fields[:-1]
    }, exported.initialized


def _assert_attention_state_equal(state: StaticArkLayerState, expected) -> None:
    tensors, initialized = expected
    exported = state.export_attention_state()
    for name, tensor in tensors.items():
        torch.testing.assert_close(getattr(exported, name), tensor, rtol=0, atol=0)
    assert exported.initialized is initialized


def _decode_features() -> attention_module.ArkFeatures:
    return attention_module.ArkFeatures(
        q=torch.zeros(2, 1, 2, 3),
        k=torch.full((2, 1, 1, 3), 11.0),
        v=torch.full((2, 1, 1, 4), 13.0),
        q_feature_preactivation=torch.ones(2, 1, 2, 3),
        k_feature_preactivation=torch.ones(2, 1, 1, 3),
        recurrent_features=(torch.ones(2, 1, 2, 3), torch.ones(2, 1, 1, 3)),
        logf=-torch.ones(2, 1, 1),
        router_logits=torch.zeros(2, 1, 1),
        is_softmax=torch.tensor([[[True]], [[False]]]),
        is_linear=torch.tensor([[[False]], [[True]]]),
    )


def test_synchronous_decode_failure_propagates_after_inplace_write(
    monkeypatch: pytest.MonkeyPatch,
    state_dtype,
):
    state = _layer_state(state_dtype)
    _seed_decode_state(state)
    state.initialize_recurrent_state(
        LogArkState(torch.full((2, 1, 3, 4), 2.0), torch.ones(2, 1, 3))
    )

    current_ptrs = tuple(tensor.data_ptr() for tensor in state.recurrent_state)

    def fail_after_touching_live_state(*args, **kwargs):
        staged = kwargs["initial_state"]
        staged[0].fill_(97.0)
        staged[1].fill_(89.0)
        raise RuntimeError("synthetic synchronous decoder failure")

    monkeypatch.setattr(cache_module.cache_update, "cache_decode_step", lambda *args, **kwargs: None)
    monkeypatch.setattr(attention_module, "fused_decode_step_logstate", fail_after_touching_live_state)
    mixer = SimpleNamespace(
        layer_idx=0,
        feature_map_fn=lambda tensor: tensor,
        log_feature_fn=lambda tensor: tensor,
        use_nope=False,
        head_qk_dim=3,
        linear_scale=3**-0.5,
    )

    features = _decode_features()
    mixer.training = False
    projected = SimpleNamespace(v=features.v, output_gate=None, decay_logits=features.logf,
                                router_logits=features.router_logits)
    monkeypatch.setattr(attention_module, "normalize_ark", lambda *args, **kwargs: features)
    mixer.decay_type, mixer.gate_logit_normalizer = "default", 16.
    mixer.A_log = mixer.dt_bias = None
    mixer.router_threshold, mixer.num_state_heads = .5, features.is_linear.shape[2]
    monkeypatch.setattr(attention_module, "log_decay", lambda *args, **kwargs: features.logf)
    monkeypatch.setattr(attention_module, "routing_masks_from_logits", lambda *args, **kwargs: (
        None, features.is_softmax, features.is_linear))
    with pytest.raises(RuntimeError, match="synthetic synchronous decoder failure"):
        attention_module._decode(
            mixer, torch.zeros(2, 1, 6), projected, state, retain_preactivations=False,
        )

    current = state.recurrent_state
    assert tuple(tensor.data_ptr() for tensor in current) == current_ptrs
    torch.testing.assert_close(current.mean, torch.full_like(current.mean, 97.0), rtol=0, atol=0)
    torch.testing.assert_close(current.log_mass, torch.full_like(current.log_mass, 89.0), rtol=0, atol=0)


@pytest.mark.parametrize("overflow_kind", ["position", "selected_kv_slot"])
def test_cpu_decode_rejection_precedes_mutation(
    overflow_kind: str,
    monkeypatch: pytest.MonkeyPatch,
):
    state = _layer_state()
    _seed_decode_state(state)
    route = torch.zeros(2, 1, dtype=torch.bool)
    if overflow_kind == "position":
        state._pos[0] = state._k.shape[1]
    else:
        state._n_valid[0, 0] = state._k.shape[1]
        route[0, 0] = True
    before = _clone_attention_state(state)

    monkeypatch.setenv("DEBUG_MODE", "0")
    with pytest.raises(RuntimeError):
        state.step(
            torch.zeros(2, 1, 1, 3),
            torch.zeros(2, 1, 1, 4),
            route,
            torch.zeros(2, 1, 2),
        )

    _assert_attention_state_equal(state, before)


def test_recurrent_initialization_validates_both_tensors_before_copy(state_dtype):
    state = _layer_state(state_dtype)
    initial = LogArkState(
        torch.full((2, 1, 3, 4), 2.0),
        torch.full((2, 1, 3), 3.0),
    )
    malformed = LogArkState(
        torch.full((2, 1, 3, 4), 17.0),
        torch.full((2, 1, 2), 19.0),
    )
    state.initialize_recurrent_state(initial)
    before = tuple(tensor.clone() for tensor in state.recurrent_state)

    with pytest.raises(ValueError, match="log recurrent log_mass must have shape"):
        state.initialize_recurrent_state(malformed)

    current = state.recurrent_state
    torch.testing.assert_close(current[0], before[0], rtol=0, atol=0)
    torch.testing.assert_close(current[1], before[1], rtol=0, atol=0)


def test_prefill_shape_and_capacity_contracts_are_explicit_exceptions(
    monkeypatch: pytest.MonkeyPatch,
):
    state = _layer_state()
    k = torch.zeros(2, 9, 1, 3)
    v = torch.zeros(2, 9, 1, 4)
    log_cum = torch.zeros(2, 9, 2)

    def unexpected_compression(*args, **kwargs):
        raise AssertionError("invalid prefill reached cache mutation")

    monkeypatch.setattr(cache_module, "pack_prefill_cache", unexpected_compression)
    with pytest.raises(ValueError, match="is_softmax shape"):
        state.init_from_prefill(k, v, log_cum, None)
    with pytest.raises(ValueError, match="Overflow in dense prefill"):
        state.init_from_prefill(
            k,
            v,
            log_cum,
            torch.zeros(2, 9, 1, dtype=torch.bool),
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@torch.inference_mode()
def test_model_cache_arenas_preserve_initialization_and_layer_isolation(dtype):
    config = ArkConfig(num_heads=4, num_kv_heads=2, hidden_size=12,
                             head_qk_dim=3, head_v_dim=5, num_hidden_layers=3)
    cache = StaticArkCache(config, 2, 7, torch.device("cpu"), dtype)
    reference = StaticArkLayerState(2, 7, 2, 4, 3, 5, torch.device("cpu"), dtype)
    names = cache_module.ArkAttentionState._fields[:-1]
    for layer in cache.states:
        for name in names:
            actual = getattr(layer, f"_{name}")
            expected = getattr(reference, f"_{name}")
            assert actual.stride() == expected.stride()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for name in names:
        getattr(cache.states[1], f"_{name}").fill_(13)
    for layer in (cache.states[0], cache.states[2]):
        for name in names:
            torch.testing.assert_close(getattr(layer, f"_{name}"),
                                       getattr(reference, f"_{name}"), atol=0, rtol=0)
    # Different fields must not share storage: the packer's alias guards rely on this.
    buffers = cache.states[0].export_attention_state()[:-1]
    assert not any(torch._C._is_alias_of(a, b) for i, a in enumerate(buffers) for b in buffers[i+1:])
    exported = cache.states[2].export_attention_state()
    del cache
    torch.testing.assert_close(exported.k, reference._k, atol=0, rtol=0)


@torch.inference_mode()
def test_cache_stores_distinct_decay_heads_and_int32_slots(monkeypatch):
    from tests.ops.ark_packing_reference import pack_prefill_reference

    monkeypatch.setattr(cache_module, "pack_prefill_cache", pack_prefill_reference)
    config = ArkConfig(
        num_heads=4, num_kv_heads=1, num_hidden_layers=2,
        hidden_size=16, head_qk_dim=4, head_v_dim=4,
    )
    cache = StaticArkCache(config, 1, 16, torch.device("cpu"), torch.float32)
    for layer in cache.states:
        assert layer._log_cum.shape == (1, 16, 1)
        assert layer._last_log_cum.shape == (1, 1)
        assert layer._q_pos_start.shape == (1,)
        assert layer._key_idx.dtype == torch.int32
        decay = torch.arange(5, dtype=torch.float32)[None, :, None].expand(1, 5, 4)
        layer.init_from_prefill(
            torch.ones(1, 5, 1, 4), torch.ones(1, 5, 1, 4),
            decay, torch.ones(1, 5, 1, dtype=torch.bool),
        )
        torch.testing.assert_close(layer._log_cum[:, :5, 0], decay[:, :, 0], rtol=0, atol=0)
        assert torch.equal(layer._key_idx[:, :5, 0], torch.arange(5, dtype=torch.int32)[None])



@pytest.mark.parametrize("construct_with_grad", [False, True])
def test_grad_enabled_cache_layers_have_independent_mutation_counters(construct_with_grad):
    config = ArkConfig(num_heads=2, num_kv_heads=1, hidden_size=6,
                             head_qk_dim=3, head_v_dim=5, num_hidden_layers=2)
    with torch.set_grad_enabled(construct_with_grad):
        cache = StaticArkCache(config, 1, 7, torch.device("cpu"), torch.float32)
    with torch.enable_grad():
        source0 = torch.randn_like(cache.states[0]._k, requires_grad=True)
        source1 = torch.randn_like(cache.states[1]._k, requires_grad=True)
        cache.states[0]._k.copy_(source0)
        loss0 = cache.states[0]._k.square().sum()
        # This write must not invalidate layer zero's tensor saved for backward.
        cache.states[1]._k.copy_(source1)
        loss = loss0 + cache.states[1]._k.square().sum()
        loss.backward()
        torch.testing.assert_close(source0.grad, 2 * source0, atol=0, rtol=0)
        torch.testing.assert_close(source1.grad, 2 * source1, atol=0, rtol=0)


@torch.inference_mode()
def test_decode_scratch_arenas_preserve_layer_and_field_isolation():
    config = ArkConfig(
        num_heads=4,
        num_kv_heads=2,
        hidden_size=12,
        head_qk_dim=3,
        head_v_dim=5,
        num_hidden_layers=3,
    )
    cache = StaticArkCache(config, 2, 7, torch.device("cpu"), torch.bfloat16)
    reference = StaticArkLayerState(
        2, 7, 2, 4, 3, 5, torch.device("cpu"), torch.bfloat16
    )
    names = ("_last_log_cum_snapshot", "_decode_pos_snapshot")
    for i, layer in enumerate(cache.states):
        for name in names:
            actual, expected = getattr(layer, name), getattr(reference, name)
            assert (
                actual.shape == expected.shape and actual.stride() == expected.stride()
            )
            assert actual.dtype == expected.dtype
            actual.fill_(i + 1)
        fields = [getattr(layer, name) for name in names]
        assert not any(
            torch._C._is_alias_of(a, b)
            for i, a in enumerate(fields)
            for b in fields[i + 1 :]
        )
    for i, layer in enumerate(cache.states):
        for name in names:
            assert bool((getattr(layer, name) == i + 1).all())
    retained = cache.states[2]
    del cache
    for name in names:
        assert bool((getattr(retained, name) == 3).all())


@pytest.mark.parametrize("transfer", [False, True])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_prefill_final_state_ownership(transfer, state_dtype):
    with torch.inference_mode():
        cache = _layer_state(state_dtype)
        mean = torch.randn(2, 1, 3, 4)
        mass = torch.randn(2, 1, 3)
        cache.initialize_recurrent_state(LogArkState(mean, mass), take_ownership=transfer)
        assert (cache._h_mean.data_ptr() == mean.data_ptr()) == (transfer and state_dtype == torch.float32)
        assert (cache._h_log_mass.data_ptr() == mass.data_ptr()) == (transfer and state_dtype == torch.float32)
        torch.testing.assert_close(cache._h_mean, mean.to(state_dtype), rtol=0, atol=0)
        torch.testing.assert_close(cache._h_log_mass, mass.to(state_dtype), rtol=0, atol=0)
        assert not hasattr(cache, "_h_mean_next")
        assert cache._h_log_mass_next.data_ptr() != cache._h_log_mass.data_ptr()
        cache.reset()
        assert cache._h_mean is None and cache._h_log_mass is None


def test_prefill_transfer_rejects_autograd_and_invalid_state(monkeypatch):
    cache = _layer_state()
    state = LogArkState(torch.zeros(2, 1, 3, 4), torch.zeros(2, 1, 3))
    with pytest.raises(RuntimeError, match="inference mode"):
        cache.initialize_recurrent_state(state, take_ownership=True)
    monkeypatch.setenv("DEBUG_MODE", "1")
    with torch.inference_mode(), pytest.raises(ValueError, match="canonical"):
        bad = LogArkState(torch.ones(2, 1, 3, 4), torch.full((2, 1, 3), -torch.inf))
        cache.initialize_recurrent_state(bad, take_ownership=True)
    assert cache._h_mean is None


def test_layer_forward_rejects_cpu_before_projection():
    with pytest.raises(ValueError, match="requires CUDA hidden_states"):
        ark_module.Ark.forward(SimpleNamespace(), torch.zeros(2, 3, 6))


def test_decode_attention_inputs_preserve_live_aliases_and_tuple_order():
    state = _layer_state()
    inputs = state.get_attn_inputs()
    assert isinstance(inputs, cache_module.ArkDecodeAttentionInputs)
    fields = ("k", "v", "key_idx", "log_cum", "q_pos_start", "n_valid", "logk")
    for field, positional in zip(fields, inputs):
        assert getattr(inputs, field) is positional
        assert positional is getattr(state, "_" + field)


@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("use_cache", [False, True])
def test_attention_preserves_state_ownership(
    inference, use_cache, monkeypatch,
):
    with torch.inference_mode() if inference else torch.no_grad():
        cache = _layer_state()
        output = torch.randn(2, 5, 1, 4)
        first = torch.randn(2, 1, 3, 4)
        second = torch.rand(2, 1, 3)
        state = LogArkState(first, second)

        def prefill_kernel(**kwargs):
            return (output, state) if kwargs["output_final_state"] else output

        monkeypatch.setattr(attention_module, "normalized_ark_log_feature_prefill", prefill_kernel)
        monkeypatch.setattr(attention_module.pc, "packed_causal_attention",
                            lambda **kwargs: (output, torch.zeros(2, 5, 1)))
        features = _decode_features()
        packed = SimpleNamespace(k=features.k, v=features.v, key_idx=None,
                                 n_valid=None, causal_counts=None, packed_log_cum=None)
        actual, attentions = attention_module._prefill_attention(
            features, packed, torch.zeros(2, dtype=torch.int32), features.logf,
            scale=0.5,
            layer_idx=0, cache_state=cache if use_cache else None,
        )
        assert attentions is None
        assert actual is output
        if not use_cache:
            assert cache.recurrent_state is None
        else:
            retained = cache.recurrent_state
            assert isinstance(retained, LogArkState)
            for stored, original in zip(retained, state):
                torch.testing.assert_close(stored, original, rtol=0, atol=0)
                assert (stored.data_ptr() == original.data_ptr()) == inference


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_prefill_cache_arena_prefixes_in_execution_modes(ark_execution):
    """Every layer's nonzero arena offset must survive compiled prefix writes."""
    torch.manual_seed(319)
    config = ArkConfig(num_heads=4, num_kv_heads=2, hidden_size=64,
                             head_qk_dim=16, head_v_dim=16, num_hidden_layers=3)
    caches = [StaticArkCache(config, 1, 64, torch.device('cuda'), torch.bfloat16) for _ in range(2)]
    counts = [torch.empty(3, 1, 17, 2, device='cuda', dtype=torch.int32) for _ in range(2)]
    k = torch.randn(3, 1, 17, 2, 16, device='cuda', dtype=torch.bfloat16)
    v = torch.randn_like(k)
    decay = -torch.rand(3, 1, 17, 2, device='cuda').cumsum(2)
    mask = torch.rand(3, 1, 17, 2, device='cuda') > .4

    def run(cache, causal_counts, k, v, decay, mask):
        result = []
        for i, state in enumerate(cache.states):
            state._init_cache_inline(k[i], v[i], decay[i], mask[i], causal_counts=causal_counts[i])
            result.extend(t.clone() for t in state.export_attention_state()[:-1])
            result.append(causal_counts[i].clone())
        return tuple(result)

    call = ark_execution.operator(lambda *xs: run(caches[1], counts[1], *xs), (k, v, decay, mask))
    for shift in (0, 1):
        inputs = (k + shift, v - shift, decay - shift, mask if shift == 0 else ~mask)
        expected = run(caches[0], counts[0], *inputs)
        actual = call(*inputs)
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e, rtol=0, atol=0)
