"""Log-state decode scans, numerical boundaries and launch scheduling."""

import importlib
import pytest
import torch
from fla.ops.ark.state import LogArkState
from tests.ops import ark_decode_test_helpers as reuse
from tests.ops.ark_decode_test_helpers import _decode_oracle
from tests.ops.ark_decode_test_helpers import _update_state_oracle
from tests.ops.ark_decode_test_helpers import check_scan
from tests.ops.ark_decode_test_helpers import scan_inputs
from tests.ops.recurrent_storage import state_comparison_value
from fla.ops.ark.log_state_recurrence.decode import _scan_schedule

# Logstate decode scan

@pytest.mark.parametrize('width',[31,32,33,63,64,65,95,96,97,127,128,129])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16,torch.float32])
@torch.inference_mode()
def test_alignment_guard(width,dtype,precision_policy,monkeypatch, state_dtype):
 check_scan(scan_inputs(monkeypatch,1,16,width,width,32768,257,dtype, state_dtype=state_dtype),precision_policy)


@pytest.mark.parametrize('heads',[4,8,16,20,28,32,36])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16,torch.float32])
@torch.inference_mode()
def test_query_guard_aligned(heads,dtype,precision_policy,monkeypatch, state_dtype):
 check_scan(scan_inputs(monkeypatch,1,heads,64,64,32768,257,dtype, state_dtype=state_dtype),precision_policy)


@pytest.mark.parametrize('graph',[False,True])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float32])
@torch.inference_mode()
def test_pipelined_cache_reset_and_replay(dtype,graph,state_dtype):
    from tests.models.ark_test_helpers import make_state
    from fla.ops.ark.state import LogArkState
    st = make_state(1, 4, 32, 32, dtype, cap=32768, state_dtype=state_dtype)
    key = torch.randn(1, 1, 4, 32, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    route = torch.ones(1, 4, device="cuda", dtype=torch.bool)
    decay = torch.full((1, 1, 4), -.125, device="cuda")
    def step():
        st.step(key, value, route, decay)
    step()
    if graph:
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            step()
    st.reset()
    st.initialize_recurrent_state(LogArkState(
        torch.zeros(1,4,32,32,device="cuda"), torch.zeros(1,4,32,device="cuda")))
    for t in range(3):
        if graph: capture.replay()
        else: step()
        torch.cuda.synchronize()
        torch.testing.assert_close(st._n_valid, torch.full_like(st._n_valid, t+1), rtol=0, atol=0)
        torch.testing.assert_close(st._k[:,t], key[:,0], rtol=0, atol=0)
        torch.testing.assert_close(st._v[:,t], value[:,0], rtol=0, atol=0)


@pytest.mark.parametrize('history',[127,128,129,3276])
@pytest.mark.parametrize('scan_only',[False,True])
@torch.inference_mode()
def test_fp32_qk_partial_sum_rounding(history,scan_only,precision_policy,monkeypatch, state_dtype):
    a=scan_inputs(monkeypatch,1,16,64,64,32768,history,torch.float32,seed=932, state_dtype=state_dtype)
    if scan_only:
        a['q_feature_log'].fill_(-torch.inf)
    check_scan(a,precision_policy)


GUARDS=([(1,16,64,65,c,257) for c in (32767,32768,32769)]
        +[(b,16,64,64,32768,3276) for b in (15,16,17)]
        +[(b,20,128,129,32768,3276) for b in (7,8,9)]
        +[(b,20,128,128,c,3276) for b in (7,8,9)
          for c in (32767,32768,32769)]
        +[(8,20,128,128,65536,4096)]
        +[(1,20,k,65,32768,257) for k in (127,128,129)]
        +[(1,hq,64,65,32768,257) for hq in (28,32,36)])


def test_bf16_product_schedule_boundary():
    schedule = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')._scan_schedule
    def selected(batch, capacity, dtype=True):
        return schedule(batch, 4, 20, 128, 128, capacity,
                        native_kv=True, contiguous_kv=True,
                        capability=(9, 0), bfloat16=dtype)
    assert selected(8, 32768) == (128, 2, 4, 8, False)
    assert selected(8, 65536) == (128, 2, 4, 8, False)
    assert selected(7, 32768) == selected(8, 32768)
    assert selected(9, 32768) != selected(8, 32768)
    assert selected(8, 32767) != selected(8, 32768)
    assert selected(8, 32768, False) != selected(8, 32768)


@pytest.mark.parametrize('shape',GUARDS)
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16,torch.float32])
@torch.inference_mode()
def test_schedule_guard_precision(shape,dtype,precision_policy,monkeypatch, state_dtype):
    check_scan(scan_inputs(monkeypatch,*shape,dtype, state_dtype=state_dtype),precision_policy)


@pytest.mark.parametrize('n',[0,1,31,32,33,127,128,129,3276,9870])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16,torch.float32])
@torch.inference_mode()
def test_long_capacity_partial_history(n,dtype,precision_policy,monkeypatch, state_dtype):
    a=scan_inputs(monkeypatch,1,16,65,67,32768,n,dtype, state_dtype=state_dtype)
    check_scan(a,precision_policy)


@pytest.mark.parametrize('mode',['strided','unequal_heads','reset','graph_reuse'])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16,torch.float32])
@torch.inference_mode()
def test_long_schedule_layout_and_reuse(mode,dtype,precision_policy,monkeypatch, state_dtype):
    a=scan_inputs(monkeypatch,1,16,65,67,32768,129,dtype, state_dtype=state_dtype)
    if mode=='strided':
        def strided(x):
            backing=torch.empty((*x.shape[:-1],x.shape[-1]*2),device=x.device,dtype=x.dtype)
            view=backing[...,::2];view.copy_(x);return view
        for key,value in list(a.items()):
            if isinstance(value,torch.Tensor):a[key]=strided(value)
            elif isinstance(value,LogArkState):a[key]=LogArkState(*(strided(x) for x in value))
    elif mode=='unequal_heads':
        for key in ('k_buf','v_buf'):a[key]=a[key][:,:,:2,:]
        for key in ('key_idx','logk_buf'):a[key]=a[key][:,:,:2]
        a['n_valid']=a['n_valid'][:,:2]
    elif mode=='reset':
        a['logf_linear'].fill_(-torch.inf);a['k_feature_log'].fill_(-torch.inf)
    expected,_=check_scan(a,precision_policy)
    if mode=='graph_reuse':
        fn=importlib.import_module('fla.ops.ark.log_state_recurrence.decode')._fused_decode_step_logstate
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):fn(**a)
        stream.synchronize();torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):actual,_=fn(**a)
        for _ in range(8):
            graph.replay();torch.cuda.synchronize()
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)


@pytest.mark.parametrize('value',[-80.,-90.,-100.,-104.,-106.,-110.])
@torch.inference_mode()
def test_long_schedule_underflow(value,precision_policy,monkeypatch, state_dtype):
    from tests.ops import ark_decode_test_helpers as cancellation
    original=cancellation._capture_edge_inputs
    def padded(shape,patch, *, state_dtype):
        a=original(shape,patch,state_dtype=state_dtype)
        for key in ('k_buf','v_buf','key_idx','logk_buf'):
            old=a[key];size=list(old.shape);size[1]=32768
            new=torch.full(size,-1 if key=='key_idx' else 0,device=old.device,dtype=old.dtype)
            new[:,:old.shape[1]].copy_(old);a[key]=new
        return a
    monkeypatch.setattr(cancellation,'_capture_edge_inputs',padded)
    cancellation.check_branch_mass_underflow(precision_policy,monkeypatch,value, state_dtype=state_dtype)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('batch,capacity', [(511,512), (512,512), (513,512), (512,511), (512,513)])
@torch.inference_mode()
def test_short_scan_schedule_boundaries(batch, capacity, dtype, precision_policy, monkeypatch, state_dtype):
    inputs = scan_inputs(monkeypatch, batch, 20, 33, 65, capacity, 81, dtype, state_dtype=state_dtype)
    check_scan(inputs, precision_policy, uniform_history=81)


@pytest.mark.parametrize('batch,capacity', [(63, 520), (64, 520), (65, 520),
    (511, 520), (512, 520), (513, 520), (64, 1023), (64, 1024), (64, 1025)])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('strided', [False, True])
@torch.inference_mode()
def test_padded_scan_schedule_against_fp64(batch, capacity, dtype, strided, monkeypatch, state_dtype, precision_policy):
    mod = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')
    captured = {}

    class Captured(Exception):
        pass

    def capture(**kwargs):
        captured.update(kwargs)
        raise Captured

    with monkeypatch.context() as patch:
        patch.setattr(reuse, 'fused_decode_step_logstate', capture)
        with pytest.raises(Captured):
            reuse._check_reuse_oracle(1, 16, 65, 63, False, '1+elu', dtype, capacity, state_dtype=state_dtype)
    a = captured
    # Different head histories, a partial token tile, and an empty head.
    a['n_valid'][0] = torch.tensor([0, 1, 129, capacity], device='cuda')
    expected_state = _update_state_oracle(a['initial_state'], a['k_feature_log'][:, 0],
        a['v_linear'][:, 0], a['logf_linear'][:, 0], a['linear_route'][:, 0, :, 0])
    expected = _decode_oracle(a['q_feature_log'][:, 0], expected_state, a['linear_scale'],
        a['q_attn'][:, 0], a['k_buf'], a['v_buf'], a['key_idx'], a['q_pos_start'],
        a['logf_cumsum'], a['logk_buf'], a['n_valid'], a['attention_scale'])

    eager = reuse.eager_decode(a)

    def expand(x):
        x = x.expand(batch, *x.shape[1:]).contiguous()
        if strided:
            backing = torch.empty((*x.shape[:-1], 2*x.shape[-1]), device=x.device, dtype=x.dtype)
            view = backing[..., ::2]
            view.copy_(x)
            return view
        return x

    for key, value in list(a.items()):
        if isinstance(value, torch.Tensor):
            a[key] = expand(value)
        elif isinstance(value, LogArkState):
            a[key] = LogArkState(*(expand(x) for x in value))
    # Unwritten output state must fail instead of depending on allocator contents.
    for x in a['final_state_buffers']:
        x.fill_(float('nan'))
    output, state = mod.fused_decode_step_logstate(**a)
    precision_policy.assert_close(output[:, 0].double(), expected.expand(batch, -1, -1),
                                  baseline=eager.expand(batch, -1, -1), kind="forward")
    tolerance = {torch.bfloat16: 2e-2, torch.float16: 3e-3, torch.float32: 2e-5}[dtype]
    torch.testing.assert_close(output[:, 0].double(), expected.expand(batch, -1, -1),
                               rtol=tolerance, atol=tolerance)
    for actual, reference, kind in zip(state, expected_state, ("state", "log")):
        target = reference.expand_as(actual)
        precision_policy.assert_close(state_comparison_value(actual, target), target, kind=kind)
        torch.testing.assert_close(state_comparison_value(actual, reference.expand_as(actual)), reference.expand_as(actual), rtol=2e-5, atol=2e-5)
    # Repeated calls overwrite all required outputs and do not mutate old state.
    output2, state2 = mod.fused_decode_step_logstate(**a)
    torch.testing.assert_close(output2, output, rtol=0, atol=0)
    for actual, previous in zip(state2, state):
        torch.testing.assert_close(actual, previous, rtol=0, atol=0)


# Logstate decode schedule policy

def schedule(batch, width, capacity, **kwargs):
    options = dict(native_kv=True, contiguous_kv=True, capability=(9, 0), bfloat16=True)
    options.update(kwargs)
    return _scan_schedule(batch, 4, 16 if width == 64 else 20,
                          width, width, capacity, **options)


@pytest.mark.parametrize('batch,width,capacity,expected', [
    (4, 64, 4360, (32, 3, 4, 16, True)),
    (5, 64, 4095, (32, None, 4, 8, True)),
    (5, 64, 4096, (64, 2, 2, 8, True)),
    (5, 64, 16384, (64, 2, 2, 16, True)),
    (8, 128, 1023, (32, None, 4, 4, False)),
    (4, 128, 16384, (128, 2, 4, 16, True)),
    (8, 128, 1024, (128, 2, 4, 16, True)),
    (8, 128, 16383, (128, 2, 4, 16, True)),
    (8, 128, 16384, (128, 2, 4, 16, True)),
    (9, 128, 4360, (32, None, 4, 4, False)),
    (8, 64, 4095, (32, None, 4, 8, True)),
    (8, 64, 4096, (64, 2, 2, 8, True)),
    (8, 64, 16383, (64, 2, 2, 8, True)),
    (8, 64, 16384, (64, 2, 2, 16, True)),
    (8, 64, 32767, (64, 2, 2, 16, True)),
    (8, 64, 32768, (128, 3, 4, 8, False)),
    (1, 128, 32768, (64, 2, 4, 32, True)),
    (2, 128, 32767, (128, 2, 4, 16, True)),
    (2, 128, 32768, (64, 2, 4, 16, True)),
    (3, 128, 32768, (128, 2, 4, 8, False)),
    (256, 128, 1024, (32, None, 4, 1, False)),
    (256, 128, 1025, (32, None, 4, 4, False)),
])
def test_scan_schedule_boundary_contract(batch, width, capacity, expected):
    assert schedule(batch, width, capacity) == expected


@pytest.mark.parametrize('batch', [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 32, 64, 256, 512])
@pytest.mark.parametrize('width', [64, 128])
def test_scan_tile_transitions_are_qualified_and_resources_bounded(batch, width):
    capacities = [1, 512, 513, 1023, 1024, 4095, 4096, 16383, 16384, 32767, 32768, 65536, 131072]
    schedules = [schedule(batch, width, c) for c in capacities]
    tiles = [s[0] for s in schedules]
    # The qualified BF16 B2/D128 schedule uses a 128-token medium-history
    # tile, then a 64-token tile at 32K to preserve small-grid parallelism.
    # Other tile decreases are not part of the promoted policy.
    decreases = [(capacities[i], tiles[i-1], tiles[i])
                 for i in range(1, len(tiles)) if tiles[i] < tiles[i-1]]
    assert decreases == ([(32768, 128, 64)] if (batch, width) == (2, 128) else [])
    assert all(tile in (32, 64, 128) and warps in (2, 4) and 1 <= splits <= 32
               for tile, stages, warps, splits, cap in schedules)


@pytest.mark.parametrize('options', [
    dict(native_kv=False), dict(contiguous_kv=False), dict(capability=(8, 0)),
])
def test_scan_untuned_layout_and_architecture_are_conservative(options):
    assert schedule(8, 64, 65536, **options) == (32, None, 4, 4, False)


def test_scan_fp16_avoids_spilling_wide_head_schedule():
    assert schedule(1, 128, 65536, bfloat16=False) == (128, 3, 4, 8, False)


@pytest.mark.parametrize('batch,capacity,budget', [
    (1, 1023, 4), (1, 1024, 16), (1, 1025, 16),
    (2, 1023, 4), (2, 1024, 16), (2, 1025, 16),
])
def test_hopper_scan_split_boundary(batch, capacity, budget):
    schedule = _scan_schedule(batch, 4, 16, 64, 64, capacity,
        native_kv=True, contiguous_kv=True, capability=(9, 0), bfloat16=True)
    assert schedule[3] == budget
