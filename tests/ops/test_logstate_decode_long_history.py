"""Log-state decode long history coverage."""

import importlib

import pytest
from tests.ops.ark_decode_test_helpers import eager_decode
import torch

from fla.ops.ark.log_state_recurrence.decode import _fused_decode_step_logstate
from fla.ops.ark.state import LogArkState
from tests.ops import ark_decode_test_helpers as reference
from tests.ops import ark_decode_test_helpers as reuse
from tests.ops.ark_decode_test_helpers import _decode_oracle
from tests.ops.ark_decode_test_helpers import _update_state_oracle
from tests.ops.ark_decode_test_helpers import inplace_inputs
from tests.ops.recurrent_storage import state_comparison_value


def _compact_scan_inputs(batch, heads, key_dim, value_dim, history, state_dtype=torch.float32):
    captured = {}

    class Done(Exception):
        pass

    def capture(**kwargs):
        captured.update(kwargs)
        raise Done

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reuse, "fused_decode_step_logstate", capture)
        with pytest.raises(Done):
            reuse._check_reuse_oracle(batch, heads, key_dim, value_dim,
                                      False, "1+elu", torch.bfloat16,
                                      history, False, state_dtype=state_dtype)
    group = heads // captured["k_buf"].shape[2]
    captured["logf_cumsum"] = captured["logf_cumsum"][..., ::group].contiguous()
    captured["q_pos_start"] = captured["q_pos_start"][..., ::group].contiguous()
    captured["key_idx"] = captured["key_idx"].to(torch.int32)
    return captured


@pytest.mark.parametrize("shape", [(1, 16, 64, 64, 1268), (1, 20, 128, 128, 1268)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_long_history_sixteen_splits_against_independent_reference(shape, dtype, precision_policy, state_dtype):
    args = _compact_scan_inputs(*shape, state_dtype=state_dtype)
    for name in ("q_feature_log", "k_feature_log", "v_linear", "q_attn", "k_buf", "v_buf"):
        args[name] = args[name].to(dtype)
    state64 = reference._update_state_oracle(
        args["initial_state"], args["k_feature_log"][:, 0], args["v_linear"][:, 0],
        args["logf_linear"][:, 0], args["linear_route"][:, 0, :, 0],
    )
    state32 = reference.update32(
        args["initial_state"], args["k_feature_log"][:, 0], args["v_linear"][:, 0],
        args["logf_linear"][:, 0], args["linear_route"][:, 0, :, 0],
    )
    group = shape[1] // args["logf_cumsum"].shape[-1]
    full_log = args["logf_cumsum"].repeat_interleave(group, dim=-1)
    full_pos = args["q_pos_start"].repeat_interleave(group, dim=-1)

    def oracle(fn, state):
        return fn(args["q_feature_log"][:, 0], state, args["linear_scale"],
                  args["q_attn"][:, 0], args["k_buf"], args["v_buf"],
                  args["key_idx"], full_pos, full_log, args["logk_buf"],
                  args["n_valid"], args["attention_scale"])

    expected = oracle(reference._decode_oracle, state64)
    rounded = oracle(reference.decode32, state32).to(dtype)
    args["final_state_buffers"] = LogArkState(
        *(torch.empty_like(t) for t in args["initial_state"])
    )
    output, state = _fused_decode_step_logstate(**args)
    precision_policy.assert_close(output[:, 0].double(), expected,
                                  kind="forward", baseline=rounded.double())
    precision_policy.assert_close(state_comparison_value(state.mean, state64.mean), state64.mean, kind="state")
    precision_policy.assert_close(state_comparison_value(state.log_mass, state64.log_mass), state64.log_mass, kind="log")


@pytest.mark.parametrize("batch,capacity,expected_jobs", [
    (1, 1023, 16), (1, 1024, 64), (2, 1024, 128),
])
@torch.inference_mode()
def test_scan_split_guard_uses_one_grouped_kernel(batch, capacity, expected_jobs, monkeypatch, state_dtype):
    args = _compact_scan_inputs(batch, 16, 64, 64, capacity, state_dtype=state_dtype)
    args["final_state_buffers"] = LogArkState(
        *(torch.empty_like(t) for t in args["initial_state"])
    )
    module = importlib.import_module("fla.ops.ark.log_state_recurrence.decode")
    kernel = module._grouped_retained_scan
    grids = []

    class Spy:
        def __getitem__(self, grid):
            grids.append(grid)
            return kernel[grid]

    monkeypatch.setattr(module, "_grouped_retained_scan", Spy())
    _fused_decode_step_logstate(**args)
    assert len(grids) == 1
    assert grids[0][1] == expected_jobs, (
        batch, capacity, tuple(args["k_buf"].shape), tuple(args["q_attn"].shape),
        grids[0], module.__file__,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('batch,heads,width,capacity,dtype', [
    # Scheduling guards must preserve precision, snapshot ownership and resources.
    (7, 16, 64, 4096, torch.bfloat16),
    (8, 16, 64, 4095, torch.bfloat16),
    (8, 16, 64, 4096, torch.bfloat16),
    (16, 16, 64, 4096, torch.float16),
    (17, 16, 64, 4096, torch.bfloat16),
    (8, 16, 64, 32767, torch.bfloat16),
    (1, 20, 128, 65536, torch.bfloat16),
    (2, 20, 128, 32768, torch.bfloat16),
    (3, 20, 128, 32768, torch.bfloat16),
    (2, 16, 64, 1023, torch.bfloat16),
    (2, 16, 64, 1024, torch.bfloat16),
    (4, 16, 64, 4360, torch.float16),
    (5, 16, 64, 4360, torch.bfloat16),
    (8, 16, 64, 16383, torch.bfloat16),
    (8, 16, 64, 16384, torch.bfloat16),
    (8, 16, 64, 16385, torch.float16),
    (255, 20, 128, 520, torch.bfloat16),
    (256, 20, 128, 520, torch.bfloat16),
    (257, 20, 128, 520, torch.bfloat16),
    (8, 20, 128, 32767, torch.bfloat16),
    (8, 20, 128, 32768, torch.bfloat16),
    (8, 20, 128, 65552, torch.bfloat16),
    (8, 16, 64, 32768, torch.bfloat16),
    (1, 20, 128, 32768, torch.float16),
    (1, 20, 128, 32768, torch.float32),
])
@torch.inference_mode()
def test_compact_long_scan_precision_and_resources(monkeypatch, batch, heads, width, capacity, dtype, precision_policy, state_dtype):
    mod = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')
    original = mod._grouped_retained_scan
    kernels = []

    class Track:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                kernel = original[grid](*args, **kwargs)
                kernels.append(kernel)
                return kernel
            return launch

    monkeypatch.setattr(mod, '_grouped_retained_scan', Track())
    a = inplace_inputs(dtype, width, 257, shape=(batch, 4, heads, 4, width, capacity), state_dtype=state_dtype)
    a['n_valid'][:] = torch.tensor([0, 7, 131, 257], device='cuda', dtype=torch.int32)
    scratch = torch.full_like(a['initial_state'].log_mass, float('nan'))
    for step in range(2):
        a['linear_route'].fill_(step == 0)
        a['logf_linear'].fill_(-.03 if step == 0 else -torch.inf)
        old = LogArkState(*(x.clone() for x in a['initial_state']))
        expected_state = _update_state_oracle(old, a['k_feature_log'][:, 0], a['v_linear'][:, 0],
                                              a['logf_linear'][:, 0], a['linear_route'][:, 0, :, 0])
        expected = _decode_oracle(a['q_feature_log'][:, 0], expected_state, a['linear_scale'],
                                  a['q_attn'][:, 0], a['k_buf'], a['v_buf'], a['key_idx'],
                                  a['q_pos_start'][:, None].expand(-1, heads),
                                  a['logf_cumsum'].repeat_interleave(heads // 4, -1),
                                  a['logk_buf'], a['n_valid'], a['attention_scale'])
        eager = eager_decode(dict(a, initial_state=old))
        baseline, _ = mod.fused_decode_step_logstate(**dict(a, initial_state=old))
        output, state = mod.fused_decode_step_logstate(**a, inplace_state=True, log_mass_scratch=scratch)
        torch.testing.assert_close(scratch, old.log_mass, rtol=0, atol=0)
        policy = precision_policy
        precision_policy.assert_close(output[:, 0].double(), expected, kind="forward", baseline=eager)
        policy.assert_close(output[:, 0].double(), expected, kind='forward', baseline=baseline[:, 0].double())
        policy.assert_close(state_comparison_value(state.mean, expected_state.mean), expected_state.mean, kind='state')
        precision_policy.assert_close(state_comparison_value(state.log_mass, expected_state.log_mass), expected_state.log_mass, kind="log")
    if torch.cuda.get_device_capability() == (9, 0):
        assert all(k.n_spills == 0 for k in kernels), 'Long-history grouped scan unexpectedly spills'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('state_heads,query_heads,kv_heads,key_dim,value_dim', [
    (4,16,4,64,64), (4,20,4,128,128),
    (4,16,4,64,128), (4,20,4,128,64), (2,6,3,64,64),
])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('capacity', [12288, 16384, 32768])
@torch.inference_mode()
def test_long_scan_history_and_head_imbalance(
    state_heads, query_heads, kv_heads, key_dim, value_dim, dtype, capacity, precision_policy,
    state_dtype,
):
    mod = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')
    a = inplace_inputs(dtype, value_dim, 0,
               shape=(8,state_heads,query_heads,kv_heads,key_dim,capacity), state_dtype=state_dtype)
    # Noncontiguous query projection, independently of the contiguous KV layout.
    backing = torch.empty((*a['q_attn'].shape[:-1], key_dim * 2), device='cuda', dtype=dtype)
    backing[..., ::2].copy_(a['q_attn'])
    a['q_attn'] = backing[..., ::2]
    scratch = torch.empty_like(a['initial_state'].log_mass)
    histories = [[0] * kv_heads, [4097] * kv_heads,
                 [0,17,4097,8193][:kv_heads], [1] * kv_heads]
    for step, lengths in enumerate(histories):
        a['n_valid'][:] = torch.tensor(lengths, device='cuda', dtype=torch.int32)
        a['logf_linear'].fill_(-torch.inf if step == 3 else -.03)
        old = LogArkState(*(x.clone() for x in a['initial_state']))
        expected_state = _update_state_oracle(
            old, a['k_feature_log'][:,0], a['v_linear'][:,0],
            a['logf_linear'][:,0], a['linear_route'][:,0,:,0])
        expected = _decode_oracle(
            a['q_feature_log'][:,0], expected_state, a['linear_scale'],
            a['q_attn'][:,0], a['k_buf'], a['v_buf'], a['key_idx'],
            a['q_pos_start'][:,None].expand(-1,query_heads),
            a['logf_cumsum'].repeat_interleave(query_heads // kv_heads,-1),
            a['logk_buf'], a['n_valid'], a['attention_scale'])
        out, state = mod.fused_decode_step_logstate(
            **a, inplace_state=True, log_mass_scratch=scratch)
        # Independent FP64 oracle rounded only at the output is a stronger
        # low-precision baseline than rounding its intermediate contractions.
        eager = eager_decode(dict(a, initial_state=old))
        rounded_reference = expected.to(dtype).double()
        policy = precision_policy
        precision_policy.assert_close(out[:, 0].double(), expected, kind="forward", baseline=eager)
        policy.assert_close(out[:,0].double(), expected, kind='forward',
                            baseline=rounded_reference)
        policy.assert_close(state_comparison_value(state.mean, expected_state.mean), expected_state.mean, kind='state')
        precision_policy.assert_close(state_comparison_value(state.log_mass, expected_state.log_mass), expected_state.log_mass, kind="log")
        torch.testing.assert_close(scratch, old.log_mass, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('width,heads', [(64,16), (128,20)])
@pytest.mark.parametrize('batch', [1, 8])
@pytest.mark.parametrize('capacity', [12288, 16384, 32768])
@torch.inference_mode()
def test_long_scan_graph_racecheck(width, heads, capacity, batch, state_dtype):
    """Targeted racecheck fixture: avoid instrumenting large GPU RNG/oracles."""
    mod = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')
    a = inplace_inputs(torch.bfloat16, width, 0, shape=(batch,4,heads,4,width,1), state_dtype=state_dtype)
    a['k_buf'] = torch.randn(batch,capacity,4,width,dtype=torch.bfloat16).cuda()
    a['v_buf'] = torch.randn(batch,capacity,4,width,dtype=torch.bfloat16).cuda()
    a['key_idx'] = torch.arange(capacity,dtype=torch.int32)[None,:,None].expand(batch,capacity,4).contiguous().cuda()
    a['logf_cumsum'] = torch.zeros(batch,capacity,4).cuda()
    a['logk_buf'] = torch.zeros(batch,capacity,4).cuda()
    a['q_pos_start'].fill_(capacity - 1)
    scratch = torch.empty_like(a['initial_state'].log_mass)
    for _ in range(3):
        mod.fused_decode_step_logstate(**a, inplace_state=True, log_mass_scratch=scratch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, _ = mod.fused_decode_step_logstate(**a, inplace_state=True, log_mass_scratch=scratch)
    for step, lengths in enumerate([[0]*4, [31,32,33,4097], [127,128,129,1025], [0,8193,0,17], [4097]*4, [0]*4]):
        a['n_valid'].copy_(torch.tensor(lengths,device='cuda',dtype=torch.int32))
        a['linear_route'].fill_(step % 2 == 0)
        a['logf_linear'].fill_(-torch.inf if step == 4 else -.03)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('lengths', [(0, 7, 257), (257, 7, 0), (7, 131, 257)])
@torch.inference_mode()
def test_long_scan_non_power_of_two_kv_heads(dtype, lengths, precision_policy, state_dtype):
    # Three KV heads exercise padded allocator lanes and uneven histories
    # against the independent state/decode reference.
    mod = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')
    a = inplace_inputs(dtype, 64, 0, shape=(12, 3, 12, 3, 64, 32768), state_dtype=state_dtype)
    a['n_valid'][:] = torch.tensor(lengths, device='cuda', dtype=torch.int32)
    old = LogArkState(*(x.clone() for x in a['initial_state']))
    expected_state = _update_state_oracle(
        old, a['k_feature_log'][:, 0], a['v_linear'][:, 0],
        a['logf_linear'][:, 0], a['linear_route'][:, 0, :, 0])
    expected = _decode_oracle(
        a['q_feature_log'][:, 0], expected_state, a['linear_scale'],
        a['q_attn'][:, 0], a['k_buf'], a['v_buf'], a['key_idx'],
        a['q_pos_start'][:, None].expand(-1, 12),
        a['logf_cumsum'].repeat_interleave(4, -1), a['logk_buf'],
        a['n_valid'], a['attention_scale'])
    eager = eager_decode(dict(a, initial_state=old))
    baseline, _ = mod.fused_decode_step_logstate(**dict(a, initial_state=old))
    scratch = torch.full_like(old.log_mass, float('nan'))
    output, state = mod.fused_decode_step_logstate(
        **a, inplace_state=True, log_mass_scratch=scratch)
    torch.testing.assert_close(scratch, old.log_mass, rtol=0, atol=0)
    precision_policy.assert_close(output[:, 0].double(), expected, kind="forward", baseline=eager)
    precision_policy.assert_close(output[:, 0].double(), expected, kind='forward',
                                  baseline=baseline[:, 0].double())
    precision_policy.assert_close(state_comparison_value(state.mean, expected_state.mean), expected_state.mean, kind='state')
    precision_policy.assert_close(state_comparison_value(state.log_mass, expected_state.log_mass), expected_state.log_mass, kind='log')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('batch,heads,width,capacity', [(2,16,64,4360),(4,16,64,4096),(5,16,64,4095),(5,16,64,4096),
    (5,16,64,16383),(5,16,64,16384),(5,16,64,32767),
    (8,20,128,4360),(8,20,128,16383),(8,20,128,16648)])
@pytest.mark.parametrize('dtype', [torch.bfloat16,torch.float16])
@torch.inference_mode()
def test_retained_partition_cap_graph_boundaries(monkeypatch,batch,heads,width,capacity,dtype, precision_policy, state_dtype):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9,0):
        pytest.skip('H100 schedule')
    mod=importlib.import_module('fla.ops.ark.log_state_recurrence.decode')
    original=mod._grouped_retained_scan; captured=[]
    class Track:
        def __getitem__(self,grid):
            def launch(*args,**kw):
                captured.append(kw)
                return original[grid](*args,**kw)
            return launch
    monkeypatch.setattr(mod,'_grouped_retained_scan',Track())
    a=inplace_inputs(dtype,width,0,shape=(batch,4,heads,4,width,capacity), state_dtype=state_dtype)
    scratch=torch.empty_like(a['initial_state'].log_mass)
    for _ in range(3):mod.fused_decode_step_logstate(**a,inplace_state=True,log_mass_scratch=scratch)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):out,state=mod.fused_decode_step_logstate(**a,inplace_state=True,log_mass_scratch=scratch)
    buffers=captured[-1]
    for step,ns in enumerate([[0]*4,[15]*4,[16]*4,[17]*4,[31]*4,[32]*4,[33]*4,[255]*4,[256]*4,[257]*4,[0,0,0,4096],[0]*4]):
        ns = [min(n, capacity) for n in ns]
        a['n_valid'][:]=torch.tensor(ns,device='cuda',dtype=torch.int32)
        a['linear_route'].fill_(step%2==0)
        a['logf_linear'].fill_(-torch.inf if step==11 else -.03)
        old=LogArkState(*(x.clone() for x in a['initial_state']))
        expected_state=_update_state_oracle(old,a['k_feature_log'][:,0],a['v_linear'][:,0],a['logf_linear'][:,0],a['linear_route'][:,0,:,0])
        expected=_decode_oracle(a['q_feature_log'][:,0],expected_state,a['linear_scale'],a['q_attn'][:,0],a['k_buf'],a['v_buf'],a['key_idx'],a['q_pos_start'][:,None].expand(-1,heads),a['logf_cumsum'].repeat_interleave(heads//4,-1),a['logk_buf'],a['n_valid'],a['attention_scale'])
        eager = eager_decode(dict(a, initial_state=old))
        baseline,_=mod.fused_decode_step_logstate(**dict(a,initial_state=old))
        for key in ('m_part','l_part','acc_part'):buffers[key].fill_(float('nan'))
        buffers['split_counts'].fill_(-1);scratch.fill_(float('nan'));out.fill_(float('nan'))
        g.replay();torch.cuda.synchronize()
        budget=buffers['SPLITS'];tile=buffers['BLOCK_TK'];total=max(sum(ns),1)
        counts=[1+n*(budget-4)//total for n in ns]
        remainder=budget-sum(counts)
        counts=[c+int(i<remainder) for i,c in enumerate(counts)] if sum(ns) else [budget//4]*4
        counts=[min(c,max(1,(n+tile-1)//tile)) for c,n in zip(counts,ns)]
        expected_counts=torch.tensor(counts,device='cuda',dtype=torch.int32).expand(batch,-1)
        torch.testing.assert_close(buffers['split_counts'],expected_counts,rtol=0,atol=0)
        assert torch.all(buffers['split_counts']>=1)
        torch.testing.assert_close(scratch,old.log_mass,rtol=0,atol=0)
        policy=precision_policy
        precision_policy.assert_close(out[:, 0].double(), expected, kind="forward", baseline=eager)
        policy.assert_close(out[:,0].double(),expected,kind='forward',baseline=baseline[:,0].double())
        policy.assert_close(state_comparison_value(state.mean, expected_state.mean),expected_state.mean,kind='state')
        precision_policy.assert_close(state_comparison_value(state.log_mass, expected_state.log_mass), expected_state.log_mass, kind="log")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('dtype', [torch.bfloat16,torch.float16])
@torch.inference_mode()
def test_retained_partition_cap_unequal_groups(dtype, precision_policy, state_dtype):
    # Non-power-of-two KV groups and a state query group crossing KV groups.
    mod=importlib.import_module('fla.ops.ark.log_state_recurrence.decode')
    a=inplace_inputs(dtype,64,257,shape=(4,2,6,3,64,4360), state_dtype=state_dtype)
    scratch=torch.empty_like(a['initial_state'].log_mass)
    for ns in ([0,0,0],[1,16,33],[0,4096,0],[257,257,257]):
        a['n_valid'][:]=torch.tensor(ns,device='cuda',dtype=torch.int32)
        old=LogArkState(*(x.clone() for x in a['initial_state']))
        expected_state=_update_state_oracle(old,a['k_feature_log'][:,0],a['v_linear'][:,0],a['logf_linear'][:,0],a['linear_route'][:,0,:,0])
        expected=_decode_oracle(a['q_feature_log'][:,0],expected_state,a['linear_scale'],a['q_attn'][:,0],a['k_buf'],a['v_buf'],a['key_idx'],a['q_pos_start'][:,None].expand(-1,6),a['logf_cumsum'].repeat_interleave(2,-1),a['logk_buf'],a['n_valid'],a['attention_scale'])
        eager = eager_decode(dict(a, initial_state=old))
        baseline,_=mod.fused_decode_step_logstate(**dict(a,initial_state=old))
        out,state=mod.fused_decode_step_logstate(**a,inplace_state=True,log_mass_scratch=scratch)
        policy=precision_policy
        precision_policy.assert_close(out[:, 0].double(), expected, kind="forward", baseline=eager)
        policy.assert_close(out[:,0].double(),expected,kind='forward',baseline=baseline[:,0].double())
        policy.assert_close(state_comparison_value(state.mean, expected_state.mean),expected_state.mean,kind='state')
        precision_policy.assert_close(state_comparison_value(state.log_mass, expected_state.log_mass), expected_state.log_mass, kind="log")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('batch', [1, 2])
@pytest.mark.parametrize('capacity', [32768, 65536])
def test_small_grid_long_scan_cap_graph_boundaries(monkeypatch, batch, capacity, precision_policy, state_dtype):
    # The expanded long-history grid must merge only initialized partials even
    # for empty/skewed heads. Reuse the poisoned-scratch, reset and graph oracle.
    test_retained_partition_cap_graph_boundaries(
        monkeypatch, batch, 20, 128, capacity, torch.bfloat16, precision_policy, state_dtype=state_dtype)
