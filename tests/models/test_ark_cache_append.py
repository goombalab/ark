"""Ark cache payload append, grouped decay, and publication ordering."""

import pytest
import torch

from fla.models.ark.ark_cache import StaticArkLayerState
from fla.ops.ark import cache_update


@pytest.mark.parametrize("groups", [1, 4, 5])
def test_step_shared_decay(groups):
    torch.manual_seed(113)
    states = [
        StaticArkLayerState(
            2, 8, 2, 2 * groups, 32, 32, torch.device("cuda"), torch.bfloat16
        )
        for _ in range(2)
    ]
    for state in states:
        assert state._q_pos_start.shape == (2,)
        assert state._q_pos_start.untyped_storage().nbytes() == 2 * 4
        assert state._decode_pos_snapshot.numel() == 2
    for step in range(4):
        k = torch.randn(2, 1, 2, 32, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        route = torch.rand(2, 2, device="cuda") > 0.5
        decay = -torch.rand(2, 1, 2, device="cuda")
        states[0].step(k, v, route, decay.repeat_interleave(groups, -1))
        states[1].step(k, v, route, decay)
        for name in (
            "_k",
            "_v",
            "_key_idx",
            "_n_valid",
            "_pos",
            "_q_pos_start",
            "_log_cum",
            "_logk",
            "_last_log_cum",
        ):
            torch.testing.assert_close(
                getattr(states[0], name), getattr(states[1], name), rtol=0, atol=0
            )


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('groups', [1, 3, 5, 17])
@torch.inference_mode()
def test_grouped_append_payload_and_snapshots(dtype, groups):
    b, hk, length, k, v = 3, 2, 11, 33, 65
    hq = hk * groups
    def rand(*shape, dtype=torch.float32):
        return torch.randn(shape, device='cuda', dtype=dtype)
    lc, last = rand(b, length, hk), rand(b, hk)
    qp = torch.zeros(b, device='cuda', dtype=torch.int32)
    kb, vb = rand(b, length, hk, k, dtype=dtype), rand(b, length, hk, v, dtype=dtype)
    idx = torch.arange(length, device='cuda', dtype=torch.int32)[None, :, None].expand(b, length, hk).contiguous()
    lk = rand(b, length, hk)
    nv = torch.tensor([[0, 1], [3, 2], [5, 6]], device='cuda', dtype=torch.int32)
    pos = torch.tensor([0, 5, 9], device='cuda', dtype=torch.int32)
    f = rand(b, hq * 2)[:, ::2]
    kn, vn = rand(b, hk, k * 2, dtype=dtype)[..., ::2], rand(b, hk, v * 2, dtype=dtype)[..., ::2]
    route = torch.tensor([[True, False], [False, True], [True, True]], device='cuda')
    ls = torch.full_like(last, float('nan'))
    ps = torch.full_like(pos, -999)
    before = [x.clone() for x in (lc, last, qp, kb, vb, idx, lk, nv, pos)]
    cache_update.cache_decode_step(
        cache_update.CacheStepBuffers(lc, last, ls, qp, kb, vb, idx, lk, nv, pos, ps),
        f, kn, vn, route, hq,
    )
    elc, elast, eqp, ek, ev, ei, elk, en, ep = before
    torch.testing.assert_close(ls, elast, rtol=0, atol=0)
    torch.testing.assert_close(ps, ep, rtol=0, atol=0)
    for batch in range(b):
        p = int(ep[batch])
        elast[batch] += f[batch, ::groups]
        elc[batch, p] = elast[batch]
        eqp[batch].fill_(p)
        for head in range(hk):
            slot = int(en[batch, head])
            if bool(route[batch, head]):
                ek[batch, slot, head] = kn[batch, head]
                ev[batch, slot, head] = vn[batch, head]
                ei[batch, slot, head] = p
                elk[batch, slot, head] = elast[batch, head]
                en[batch, head] += 1
    ep += 1
    for actual, expected in zip((lc, last, qp, kb, vb, idx, lk, nv, pos), before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_cache_append_publishes_after_all_value_lanes(dtype):
    # 128 coordinates span multiple warps. The old kernel occasionally sent
    # coordinates 96:128 to slot 1 after warp 0 had advanced the count to 1.
    batch, heads, width = 512, 4, 128
    state = StaticArkLayerState(
        batch, 2, heads, 20, width, width, torch.device("cuda"), dtype
    )
    generator = torch.Generator(device="cuda").manual_seed(123)
    key = torch.randn(batch, 1, heads, width, device="cuda", dtype=dtype, generator=generator)
    value = torch.randn(batch, 1, heads, width, device="cuda", dtype=dtype, generator=generator)
    route = torch.ones(batch, heads, device="cuda", dtype=torch.bool)
    decay = torch.full((batch, 1, 20), -0.1, device="cuda")
    failures = torch.zeros(6, device="cuda", dtype=torch.bool)

    def append():
        state._n_valid.zero_()
        state._pos.zero_()
        state._last_log_cum.zero_()
        state._k.fill_(-8192)
        state._v.fill_(8192)
        state.step(key, value, route, decay)
        failures.logical_or_(torch.stack([
            (state._k[:, 0] != key[:, 0]).any(),
            (state._v[:, 0] != value[:, 0]).any(),
            (state._k[:, 1] != -8192).any(),
            (state._v[:, 1] != 8192).any(),
            (state._n_valid != 1).any(),
            (state._decode_pos_snapshot != 0).any(),
        ]))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            append()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        append()
    failures.zero_()
    for _ in range(10000):
        graph.replay()
    assert not bool(failures.any()), f"cache append corrupted a slot or position snapshot: {failures.tolist()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("batch,key_dim,value_dim", [(1, 31, 33), (3, 64, 64), (129, 129, 65)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("strided", [False, True])
@torch.inference_mode()
def test_cache_append_matches_indexed_reference(batch, key_dim, value_dim, dtype, strided):
    heads, queries, capacity = 4, 20, 8
    state = StaticArkLayerState(
        batch, capacity, heads, queries, key_dim, value_dim, torch.device("cuda"), dtype
    )
    key = torch.randn(batch, 1, heads, key_dim * (2 if strided else 1), device="cuda", dtype=dtype)
    value = torch.randn(batch, 1, heads, value_dim * (2 if strided else 1), device="cuda", dtype=dtype)
    if strided:
        key, value = key[..., ::2], value[..., ::2]
    counts = torch.arange(batch * heads, device="cuda", dtype=torch.int32).reshape(batch, heads) % 4
    route = counts % 2 == 0
    counts[:, -1] = capacity  # A full unselected head must remain untouched.
    positions = torch.full((batch,), capacity - 1, device="cuda", dtype=torch.int64)
    decay = torch.full((batch, 1, queries), -0.125, device="cuda")
    expected_key = torch.full_like(state._k, -8192)
    expected_value = torch.full_like(state._v, 8192)
    expected_index = torch.full_like(state._key_idx, -1)
    b, h = route.nonzero(as_tuple=True)
    slots = counts[b, h].long()
    expected_key[b, slots, h] = key[b, 0, h]
    expected_value[b, slots, h] = value[b, 0, h]
    expected_index[b, slots, h] = positions[b].to(expected_index.dtype)

    def append():
        state._n_valid.copy_(counts)
        state._pos.copy_(positions)
        state._last_log_cum.zero_()
        state._k.fill_(-8192)
        state._v.fill_(8192)
        state._key_idx.fill_(-1)
        state.step(key, value, route, decay)

    append()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        append()
    for _ in range(4):
        graph.replay()
        torch.testing.assert_close(state._k, expected_key, rtol=0, atol=0)
        torch.testing.assert_close(state._v, expected_value, rtol=0, atol=0)
        torch.testing.assert_close(state._key_idx, expected_index, rtol=0, atol=0)
        torch.testing.assert_close(state._n_valid, counts + route, rtol=0, atol=0)
        torch.testing.assert_close(state._decode_pos_snapshot, positions, rtol=0, atol=0)
        torch.testing.assert_close(state._pos, positions + 1, rtol=0, atol=0)

