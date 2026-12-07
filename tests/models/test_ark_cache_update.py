"""Ordinary and fused Ark cache updates and isolated bounds checks."""

import pytest
import torch

from tests.ark_execution import MODES
from fla.debug_utils import debug_enabled
from tests.ops.ark_postprocess_reference import decode_decay_routing as postprocess
from tests.models.ark_test_helpers import make_state, state


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16,torch.float32])
@pytest.mark.parametrize('b,h,k,v',[(1,1,7,9),(3,3,33,65),(8,4,64,64),(129,4,128,128)])
@torch.inference_mode()
def test_stable_append_matches_independent_cache_reference(dtype,b,h,k,v, state_dtype):
    st=make_state(b,h,k,v,dtype, state_dtype=state_dtype)
    # Strided producer tensors, mixed routes, unequal request positions.
    key=torch.randn(b,1,h,k*2,device='cuda',dtype=dtype)[...,::2]
    value=torch.randn(b,1,h,v*2,device='cuda',dtype=dtype)[...,::2]
    decay=torch.full((b,1,h*2),-.125,device='cuda')[...,::2]
    route=(torch.arange(b*h,device='cuda').reshape(b,h)%2==0)
    initial=torch.arange(b,device='cuda')%3
    st._pos.copy_(initial)
    def step():
        st.step(key,value,route,decay)
    for _ in range(2):step()
    st._pos.copy_(initial);st._n_valid.zero_();st._last_log_cum.zero_()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):step()
    st._pos.copy_(initial);st._n_valid.zero_();st._last_log_cum.zero_()
    for t in range(4):
        graph.replay();torch.cuda.synchronize()
        old_pos = initial.to(st._pos.dtype) + t
        torch.testing.assert_close(st._decode_pos_snapshot, old_pos, atol=0, rtol=0)
        torch.testing.assert_close(st._pos, old_pos + 1, atol=0, rtol=0)
        torch.testing.assert_close(st._n_valid,route.to(torch.int32)*(t+1),atol=0,rtol=0)
        torch.testing.assert_close(st._last_log_cum,torch.full_like(st._last_log_cum,-.125*(t+1)),atol=0,rtol=0)
        for row in range(b):
            for head in range(h):
                if bool(route[row,head]):
                    torch.testing.assert_close(st._k[row,t,head],key[row,0,head],atol=0,rtol=0)
                    torch.testing.assert_close(st._v[row,t,head],value[row,0,head],atol=0,rtol=0)
                    assert int(st._key_idx[row,t,head])==int(initial[row])+t


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.skipif(debug_enabled(),reason='Debug invalid bounds raises a device assertion; exercised in an isolated process')
@pytest.mark.parametrize('target', ['position', 'slot'])
@torch.inference_mode()
def test_release_overflow_masks_access_without_blocking_valid_requests(target, state_dtype):
    st=make_state(3,1,7,9,torch.float32,cap=4, state_dtype=state_dtype)
    st._pos.copy_(torch.tensor([1,4,-1] if target=='position' else [1,1,1],device='cuda'))
    st._n_valid.copy_(torch.tensor([[0],[4],[-1]],device='cuda',dtype=torch.int32))
    before_k=st._k.clone();before_log=st._log_cum.clone()
    st.step(torch.ones(3,1,1,7,device='cuda'),torch.ones(3,1,1,9,device='cuda'),torch.ones(3,1,device='cuda',dtype=torch.bool),torch.zeros(3,1,1,device='cuda'))
    torch.cuda.synchronize()
    assert int(st._n_valid[0,0])==1
    torch.testing.assert_close(st._k[1:],before_k[1:],atol=0,rtol=0)
    if target == 'position':
        torch.testing.assert_close(st._log_cum[1:],before_log[1:],atol=0,rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('target', ['position', 'slot', 'negative-slot'])
@pytest.mark.parametrize('mode', ['eager', 'graph'])
def test_debug_invalid_stable_bounds_assert(target, mode, state_dtype):
    import os, subprocess, sys
    result = subprocess.run([sys.executable, __file__, "ordinary", target, mode, str(state_dtype).removeprefix("torch.")],
                            capture_output=True, text=True, timeout=90,
                            env={**os.environ, 'DEBUG_MODE':'1', 'TRITON_DEBUG':'0'})
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'EXPECTED_DEVICE_ASSERT' in result.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "b,h,k,v", [(1, 1, 7, 9), (3, 3, 33, 65), (8, 4, 64, 64), (129, 5, 128, 129)]
)
@torch.inference_mode()
def test_cache_update_matches_reference_across_repeated_steps(dtype, b, h, k, v, precision_policy, state_dtype):
    torch.manual_seed(61)
    s = state(b, h, k, v, dtype, state_dtype=state_dtype)
    r = state(b, h, k, v, dtype, state_dtype=state_dtype)
    raw = torch.randn(b, 1, 2 * h + 7, device="cuda", dtype=dtype)
    f = raw[..., 1 : h + 1]
    router = raw[..., h + 2 : 2 * h + 2]
    key = torch.randn(b, 1, h, k * 2, device="cuda", dtype=dtype)[..., ::2]
    value = torch.randn(b, 1, h, v * 2, device="cuda", dtype=dtype)[..., ::2]
    g = torch.empty_like(f, dtype=torch.float32)
    sm = torch.empty_like(f, dtype=torch.bool)
    lin = torch.empty((f.shape[0], 1, h, 1), device=f.device, dtype=torch.bool)
    # Exercise the cache kernel's decode arithmetic for every supported dtype.
    # Public dispatch only selects this arithmetic for Hopper BF16 inference.
    eg, em, el = postprocess(f, router, 16., .5, h)

    def candidate():
        s.step(
            key, value,
            raw_decay=f, router_logits=router,
            decay_out=g, softmax_mask_out=sm[:, 0],
            linear_mask_out=lin, normalizer=16.0,
            threshold=0.5,
        )

    def reference():
        bb = torch.arange(b, device="cuda")[:, None].expand(b, h)
        hh = torch.arange(h, device="cuda")[None, :].expand(b, h)
        pos = r._pos.clone()
        old = r._last_log_cum.clone()
        new = old + eg[:, 0]
        r._last_log_cum_snapshot.copy_(old)
        r._decode_pos_snapshot.copy_(pos)
        r._log_cum[bb, pos[:, None], hh] = new
        r._last_log_cum.copy_(new)
        r._q_pos_start.copy_(pos)
        mask = em[:, 0]
        slots = r._n_valid.long()
        rows = bb[mask]
        heads = hh[mask]
        cols = slots[mask]
        r._k[rows, cols, heads] = key[:, 0][mask]
        r._v[rows, cols, heads] = value[:, 0][mask]
        r._key_idx[rows, cols, heads] = pos[rows].to(r._key_idx.dtype)
        r._logk[rows, cols, heads] = new[mask]
        r._n_valid.add_(mask.to(r._n_valid.dtype))
        r._pos.add_(1)

    # First eager comparison, then repeated graph calls with dynamic inputs/routes.
    candidate()
    reference()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        candidate()
    graph.replay()
    reference()
    for j in range(4):
        f.fill_(-100 if j == 0 else 100 if j == 1 else -torch.inf if j == 2 else 0.0)
        router.fill_(0.0 if j % 2 else 50.0)
        eg2, em2, el2 = postprocess(f, router, 16., .5, h)
        eg.copy_(eg2)
        em.copy_(em2)
        el.copy_(el2)
        graph.replay()
        reference()
        torch.cuda.synchronize()
        for got, want in [(g, eg), (sm, em), (lin, el)]:
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        for name in [
            "_k",
            "_v",
            "_key_idx",
            "_logk",
            "_log_cum",
            "_last_log_cum",
            "_last_log_cum_snapshot",
            "_q_pos_start",
            "_decode_pos_snapshot",
            "_n_valid",
            "_pos",
        ]:
            torch.testing.assert_close(
                getattr(s, name), getattr(r, name), rtol=0, atol=0
            )
        ideal = torch.nn.functional.logsigmoid(f.double()) / 16.0
        if torch.isfinite(ideal).any():
            precision_policy.assert_close(
                g[torch.isfinite(ideal)].double(),
                ideal[torch.isfinite(ideal)],
                kind="forward",
                baseline=eg[torch.isfinite(ideal)].double(),
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_cache_update_rejects_invalid_structural_contracts(state_dtype):
    s = state(1, 1, 7, 9, torch.bfloat16, state_dtype=state_dtype)
    f = torch.zeros(1, 1, 1, device="cuda", dtype=torch.bfloat16)
    r = f.clone()
    g = torch.empty_like(f, dtype=torch.float32)
    sm = torch.empty_like(f, dtype=torch.bool)
    lin = torch.empty((f.shape[0], 1, 1, 1), device=f.device, dtype=torch.bool)
    k = torch.ones(1, 1, 1, 7, device="cuda", dtype=torch.bfloat16)
    v = torch.ones(1, 1, 1, 9, device="cuda", dtype=torch.bfloat16)
    rf = r.float()
    with pytest.raises(ValueError, match="alias"):
        s.step(
            k, v,
            raw_decay=rf, router_logits=rf,
            decay_out=rf, softmax_mask_out=sm[:, 0],
            linear_mask_out=lin, normalizer=16.0,
            threshold=0.5,
        )
    with pytest.raises(ValueError, match="dtype"):
        s.step(
            k, v,
            raw_decay=f, router_logits=r,
            decay_out=g, softmax_mask_out=sm[:, 0],
            linear_mask_out=lin.float(), normalizer=16.0,
            threshold=0.5,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("target", ["position", "slot"])
@pytest.mark.parametrize("mode", ["eager", "graph"])
def test_cache_update_debug_mode_rejects_invalid_bounds(target, mode, state_dtype):
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, __file__, "fused", target, mode, str(state_dtype).removeprefix("torch.")],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "DEBUG_MODE": "1", "TRITON_DEBUG": "0"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "EXPECTED_DEVICE_ASSERT" in result.stdout


def _check_ordinary_debug_bounds():
    import sys
    target, mode, dtype_name = sys.argv[1:]
    with torch.inference_mode():
        st=make_state(2,1,7,9,torch.float32,cap=4,state_dtype=getattr(torch,dtype_name))
        def step():
            st.step(torch.ones(2,1,1,7,device='cuda'),torch.ones(2,1,1,9,device='cuda'),
                    torch.ones(2,1,device='cuda',dtype=torch.bool),torch.zeros(2,1,1,device='cuda'))
        step();torch.cuda.synchronize()
        if mode == 'graph':
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):step()
        if target == 'position':
            st._pos[1] = 4
        else:
            st._n_valid[1] = -1 if target == 'negative-slot' else 4
        try:
            if mode == 'graph':graph.replay()
            else:step()
            torch.cuda.synchronize()
        except RuntimeError as exc:
            assert 'device-side assert' in str(exc), str(exc)
            print('EXPECTED_DEVICE_ASSERT',flush=True)
        else:raise AssertionError('Invalid bounds escaped validation')


def _check_fused_debug_bounds():
    import sys

    target, mode, dtype_name = sys.argv[1:]
    with torch.inference_mode():
        s = state(2, 3, 33, 65, torch.bfloat16, cap=4, state_dtype=getattr(torch,dtype_name))
        f = torch.zeros(2, 1, 3, device="cuda", dtype=torch.bfloat16)
        r = torch.full_like(f, 50.0)
        g = torch.empty_like(f, dtype=torch.float32)
        sm = torch.empty_like(f, dtype=torch.bool)
        lin = torch.empty((f.shape[0], 1, 3, 1), device=f.device, dtype=torch.bool)
        k = torch.ones(2, 1, 3, 33, device="cuda", dtype=torch.bfloat16)
        v = torch.ones(2, 1, 3, 65, device="cuda", dtype=torch.bfloat16)

        def step():
            s.step(
                k, v,
                raw_decay=f, router_logits=r,
                decay_out=g, softmax_mask_out=sm[:, 0],
                linear_mask_out=lin, normalizer=16.0,
                threshold=0.5,
            )

        step()
        torch.cuda.synchronize()
        if mode == "graph":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                step()
        if target == "position":
            s._pos[1] = 4
        else:
            s._n_valid[1, 1] = 4
        try:
            graph.replay() if mode == "graph" else step()
            torch.cuda.synchronize()
        except RuntimeError as exc:
            assert "device-side assert" in str(exc), str(exc)
            print("EXPECTED_DEVICE_ASSERT", flush=True)
        else:
            raise AssertionError("Invalid fused bounds escaped validation")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", MODES)
def test_model_capacity_check_preserves_replay_assertion(mode):
    """Device assertions require isolation, including when debug checks are disabled."""
    import os
    import subprocess
    import sys
    result = subprocess.run(
        [sys.executable, __file__, "capacity", mode], capture_output=True, text=True,
        timeout=240, env={**os.environ, "DEBUG_MODE": "0", "TRITON_DEBUG": "0"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "EXPECTED_DEVICE_ASSERT" in result.stdout


def _check_model_capacity():
    import sys
    from fla.ops.ark.cache_update import assert_cache_capacity
    from tests.ark_execution import ArkExecution

    execution = ArkExecution(sys.argv[1])

    def check(positions):
        assert_cache_capacity(positions, 32, 64)
        return positions + 1

    # Strided positions, partial tiles, and more than one reduction tile.
    for size in (3, 257):
        positions = torch.zeros((size, 2), dtype=torch.int64, device="cuda")[:, 0]
        call = execution.operator(check, (positions,))
        for position in (0, 31, 32):
            positions.fill_(position)
            actual = call(positions)
            torch.cuda.synchronize()
            torch.testing.assert_close(actual, positions + 1, rtol=0, atol=0)
        assert positions.stride() == (2,)
    positions[1] = 33
    try:
        call(positions)
        torch.cuda.synchronize()
    except RuntimeError as exc:
        assert "device-side assert" in str(exc), str(exc)
        print("EXPECTED_DEVICE_ASSERT", flush=True)
    else:
        raise AssertionError("Model capacity overflow escaped validation")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", MODES)
def test_model_decode_capacity_check(mode, state_dtype):
    """Model-owned decode must reject overflow even with diagnostics disabled."""
    import os
    import subprocess
    import sys
    result = subprocess.run(
        [sys.executable, __file__, "model_decode_capacity", mode,
         str(state_dtype).removeprefix("torch.")], capture_output=True, text=True,
        timeout=300, env={**os.environ, "DEBUG_MODE": "0", "TRITON_DEBUG": "0"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "EXPECTED_CAPACITY_FAILURE" in result.stdout


@torch.inference_mode()
def _check_model_decode_capacity():
    import os
    import sys
    from fla.models.ark.configuration_ark import ArkConfig
    from fla.models.ark.modeling_ark import ArkForCausalLM
    from fla.models.ark.ark_cache import StaticArkCache
    from tests.ark_execution import ArkExecution

    mode, state_dtype = sys.argv[1:]
    execution = ArkExecution(mode)
    torch.manual_seed(127)
    model = ArkForCausalLM(ArkConfig(
        hidden_size=64, hidden_ratio=2, num_hidden_layers=2, vocab_size=128,
        num_heads=4, num_kv_heads=2, num_state_heads=2,
        head_qk_dim=16, head_v_dim=16,
        feature_map="exp", qk_norm=True, use_output_gate=True,
        fuse_cross_entropy=False, use_cache=False, recurrent_state_dtype=state_dtype,
    )).cuda().bfloat16().eval()
    cache = StaticArkCache(model.config, 2, 64, torch.device("cuda"), torch.bfloat16)
    prompt = torch.zeros((2, 8), dtype=torch.long, device="cuda")
    model(input_ids=prompt, past_key_values=cache, use_cache=True)
    token = prompt[:, :1].contiguous()
    def decode():
        return model(input_ids=token, past_key_values=cache, use_cache=True).logits
    call = execution.compile(decode)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = None
    if execution.captured:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = call()
    for state in cache.states:
        state._pos.fill_(63)
    cache._seen_tokens = 63
    if graph is None:
        output = call()
    else:
        graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(output).all()
    for state in cache.states:
        torch.testing.assert_close(state._pos, torch.full_like(state._pos, 64), rtol=0, atol=0)
    assert int(cache.get_seq_length()) == 64
    if execution.compiled:
        assert execution.compilations > 0
    try:
        graph.replay() if graph is not None else call()
        torch.cuda.synchronize()
    except (RuntimeError, ValueError) as exc:
        assert "device-side assert" in str(exc) or "StaticArkCache overflow" in str(exc), str(exc)
        print("EXPECTED_CAPACITY_FAILURE", flush=True)
        os._exit(0)
    raise AssertionError("Model decode overflow escaped validation")


if __name__ == "__main__":
    import sys

    check = {"ordinary": _check_ordinary_debug_bounds, "fused": _check_fused_debug_bounds, "capacity": _check_model_capacity, "model_decode_capacity": _check_model_decode_capacity}[sys.argv.pop(1)]
    check()



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("invalid", ["mixed", "missing_raw", "missing_linear", "missing_inputs"])
@torch.inference_mode()
def test_explicit_cache_update_contract_rejects_incomplete_calls(invalid, state_dtype):
    cache = state(1, 1, 7, 9, torch.bfloat16, state_dtype=state_dtype)
    raw = torch.zeros(1, 1, 1, device="cuda", dtype=torch.bfloat16)
    decay = torch.empty_like(raw, dtype=torch.float32)
    mask = torch.empty_like(raw, dtype=torch.bool)
    linear = torch.empty((raw.shape[0], 1, 1, 1), device=raw.device, dtype=torch.bool)
    key = torch.ones(1, 1, 1, 7, device="cuda", dtype=torch.bfloat16)
    value = torch.ones(1, 1, 1, 9, device="cuda", dtype=torch.bfloat16)
    args = dict(raw_decay=raw, router_logits=raw.clone(), decay_out=decay,
                softmax_mask_out=mask[:, 0], linear_mask_out=linear,
                normalizer=16.0, threshold=0.5)
    if invalid == "mixed":
        args.update(decay=decay, route=mask[:, 0])
    elif invalid == "missing_raw":
        del args["raw_decay"]
    elif invalid == "missing_linear":
        del args["linear_mask_out"]
    else:
        args = {}
    position = cache._pos.clone()
    counts = cache._n_valid.clone()
    with pytest.raises(ValueError, match="(output destinations|require|completed decay)"):
        cache.step(key, value, **args)
    assert torch.equal(cache._pos, position)
    assert torch.equal(cache._n_valid, counts)
