"""Ark cache snapshots, bounds, and model position bookkeeping."""

from unittest.mock import Mock

import pytest
import torch

from fla.models.ark.ark_cache import StaticArkCache
from fla.ops.ark.cache_update import _prepare_static_cache_step
from fla.models.ark.modeling_ark import ArkModel
from tests.models.ark_test_helpers import attention_config as _tiny_config

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('batch,heads', [
    (0, 3), (1, 1), (3, 5), (512, 20), (1024, 16), (1025, 16),
    # Exercise sizes on both sides of snapshot tile boundaries.
    (85, 4), (86, 4), (170, 4), (171, 4),
    (341, 4), (342, 4), (682, 4), (683, 4),
])
@pytest.mark.parametrize('layout', ['contiguous', 'strided', 'alias'])
def test_prepare_snapshots_in_eager_and_graph(batch, heads, layout):
    pos = torch.arange(batch * 2, device='cuda', dtype=torch.int64)[::2]
    pos_snapshot = torch.full((batch,), -1, device='cuda', dtype=pos.dtype)
    last = torch.randn(batch, heads * 2, device='cuda')[:, ::2]
    if layout == 'alias':
        snapshot = last
    elif layout == 'strided':
        snapshot = torch.full((batch, heads * 2), float('nan'), device='cuda')[:, ::2]
    else:
        snapshot = torch.full((batch, heads), float('nan'), device='cuda')
    expected = last.clone()

    def check():
        _prepare_static_cache_step(pos, last, snapshot, pos_snapshot)

    for _ in range(3):
        check()
        torch.testing.assert_close(snapshot, expected, rtol=0, atol=0)
        torch.testing.assert_close(pos_snapshot, pos, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        check()
    pos.add_(3)
    if layout != 'alias':
        snapshot.fill_(float('nan'))
    graph.replay()
    torch.testing.assert_close(snapshot, expected, rtol=0, atol=0)
    torch.testing.assert_close(pos_snapshot, pos, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_prepare_preserves_copy_autograd():
    last = torch.randn(2, 3, device='cuda', requires_grad=True)
    snapshot = torch.empty_like(last)
    pos = torch.zeros(2, device='cuda', dtype=torch.int32)
    _prepare_static_cache_step(pos, last, snapshot, torch.empty_like(pos))
    snapshot.sum().backward()
    torch.testing.assert_close(last.grad, torch.ones_like(last), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_prepare_retains_copy_overlap_error():
    storage = torch.arange(7, device='cuda', dtype=torch.float32)
    last, snapshot = storage[:6].view(2, 3), storage[1:].view(2, 3)
    pos = torch.zeros(2, device='cuda', dtype=torch.int32)
    with pytest.raises(RuntimeError, match='single memory location'):
        _prepare_static_cache_step(pos, last, snapshot, torch.empty_like(pos))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('target', ['position', 'slot'])
@pytest.mark.parametrize('graph_mode', [False, True])
@torch.inference_mode()
def test_release_invalid_later_layer_bounds_mask_writes_inplace(target, graph_mode, state_dtype):
    from fla.debug_utils import debug_enabled as validation_enabled
    if validation_enabled():
        pytest.skip('release failure behavior; debug assertions tested in subprocesses')
    from fla.models.ark.ark_cache import StaticArkCache
    from fla.models.ark.modeling_ark import ArkForCausalLM
    from tests.models.ark_test_helpers import _small_config
    config = _small_config('relu', num_hidden_layers=2, state_dtype=state_dtype)
    config.router_threshold = 0.0  # Every finite router logit selects attention.
    model = ArkForCausalLM(config).cuda().eval()
    cache = StaticArkCache(config, 2, 16, torch.device('cuda'), torch.float32)
    prompt = torch.randint(0, config.vocab_size, (2, 3), device='cuda')
    token = prompt[:, :1].contiguous()
    model(input_ids=prompt,past_key_values=cache,use_cache=True,logits_to_keep=1)
    def step():model(input_ids=token,past_key_values=cache,use_cache=True,logits_to_keep=1)
    if graph_mode:
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):step()
        stream.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):step()
    bad = cache.states[-1]
    if target == 'position':bad._pos[-1]=16
    else:bad._n_valid[-1,-1]=16
    # An invalid position or slot must leave the corresponding storage intact.
    valid_pos = bad._pos[0].clone()
    saved_k = bad._k[-1].clone()
    saved_v = bad._v[-1].clone()
    saved_idx = bad._key_idx[-1].clone()
    saved_pos = bad._pos[-1].clone()
    if graph_mode:
        graph.replay()
    else:
        step()
    torch.cuda.synchronize()
    if target == 'position':
        torch.testing.assert_close(bad._k[-1], saved_k, rtol=0, atol=0)
        torch.testing.assert_close(bad._v[-1], saved_v, rtol=0, atol=0)
        torch.testing.assert_close(bad._key_idx[-1], saved_idx, rtol=0, atol=0)
        torch.testing.assert_close(bad._pos[-1], saved_pos, rtol=0, atol=0)
    else:
        torch.testing.assert_close(bad._k[-1, :, -1], saved_k[:, -1], rtol=0, atol=0)
        torch.testing.assert_close(bad._v[-1, :, -1], saved_v[:, -1], rtol=0, atol=0)
        torch.testing.assert_close(bad._key_idx[-1, :, -1], saved_idx[:, -1], rtol=0, atol=0)
    torch.testing.assert_close(bad._pos[0], valid_pos + 1, rtol=0, atol=0)


@pytest.mark.usefixtures("ark_cuda_defaults")
def test_nonempty_static_cache_requires_cache_updates(monkeypatch):
    from tests.ops.ark_packing_reference import pack_prefill_reference

    monkeypatch.setattr("fla.models.ark.ark_cache.pack_prefill_cache", pack_prefill_reference)
    config = _tiny_config()
    layer = ArkModel(config).layers[0].attn
    cache = StaticArkCache(config, 2, 8, torch.device("cpu"), torch.float32)

    # Model a prior cached prefill with a compressed two-key prefix in a
    # four-token timeline. Reusing it with use_cache=False used to concatenate
    # new valid KV after the cache's padded slots while dropping n_valid, which
    # violates the packed-attention kernel's packed-prefix contract.
    k = torch.zeros(2, 4, 1, config.head_qk_dim, device="cpu")
    v = torch.zeros(2, 4, 1, config.head_v_dim, device="cpu")
    route = torch.tensor([True, False, True, False], device="cpu").view(1, 4, 1).expand(2, 4, 1)
    cache[0].init_from_prefill(k, v, torch.zeros(2, 4, 1, device="cpu"), route)
    assert torch.all(cache[0]._n_valid == 2)

    with pytest.raises(
        AssertionError,
        match=r"nonempty cache requires use_cache=True",
    ):
        layer(
            torch.zeros(2, 1, config.hidden_size),
            past_key_values=cache,
            use_cache=False,
        )


def test_model_advances_cache_once_after_all_layers(monkeypatch):
    config = _tiny_config()
    config.num_hidden_layers = 2
    model = ArkModel(config).eval()
    cache = StaticArkCache(config, 1, 8, torch.device("cpu"), torch.float32)

    def layer_forward(hidden_states, **kwargs):
        from fla.models.ark.modeling_ark import ArkBlockOutput
        assert cache.get_seq_length() == 0
        return ArkBlockOutput(hidden_states, None, kwargs["past_key_values"], None, None, None)

    for layer in model.layers:
        monkeypatch.setattr(layer, "forward", Mock(side_effect=layer_forward))

    result = model(
        input_ids=torch.tensor([[1, 2, 3]]),
        past_key_values=cache,
        use_cache=True,
        return_dict=True,
    )

    assert result.past_key_values is cache
    assert cache.get_seq_length() == 3
