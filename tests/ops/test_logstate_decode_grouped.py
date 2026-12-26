"""Ark logstate decode grouped coverage."""

import pytest
import torch
from fla.ops.ark.log_state_recurrence.decode import fused_decode_step_logstate
from tests.ops import ark_decode_test_helpers as reuse
import importlib
from tests.ops.recurrent_storage import state_comparison_value
from fla.ops.ark.state import LogArkState
from tests.ops import ark_decode_test_helpers as common
from tests.ops.ark_decode_test_helpers import scan_inputs as inputs
from tests.ops.ark_decode_test_helpers import check_scan as check


@pytest.mark.parametrize('batch', [63,64,65])
@pytest.mark.parametrize('key_dim,value_dim', [(64,64),(65,65),(128,128),(129,129)])
@pytest.mark.parametrize('future_nan', [False,True])
def test_grouped_decode_causal_mixed_precision(batch,key_dim,value_dim,future_nan,monkeypatch, state_dtype):
    class Captured(Exception):
        pass
    args={}
    def capture(**values):
        args.update(values)
        raise Captured
    monkeypatch.setattr(reuse,'fused_decode_step_logstate',capture)
    with torch.inference_mode():
        with pytest.raises(Captured):
            reuse._check_reuse_oracle(batch,20,key_dim,value_dim,False,'1+elu',torch.bfloat16,33,False, state_dtype=state_dtype)
        # Production log features are FP32 although attention/KV storage is BF16.
        args['q_feature_log']=args['q_feature_log'].float()
        args['k_feature_log']=args['k_feature_log'].float()
        args['q_pos_start'].zero_()
        reference_args=dict(args)
        reference_args['n_valid']=torch.ones_like(args['n_valid'])
        expected,expected_state=fused_decode_step_logstate(**reference_args)
        expected=expected.clone()
        saved=[x.clone() for x in expected_state]
        if future_nan:
            args['k_buf'][:,1:]=float('nan')
            args['v_buf'][:,1:]=float('nan')
            args['logk_buf'][:,1:]=float('nan')
        actual,state=fused_decode_step_logstate(**args)
        torch.cuda.synchronize()
        # All valid queries see only slot zero in both formulations.
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        for a,b in zip(state,saved):
            torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('mode', ['strided', 'empty', 'implicit_count', 'unequal_groups'])
@torch.inference_mode()
def test_grouped_decode_matches_reference_at_shape_boundaries(dtype, mode, precision_policy, monkeypatch, state_dtype):
    shape = (1, 68, 17, 129)
    common.check_actual_policy('common', shape, dtype, precision_policy, monkeypatch, state_dtype=state_dtype)
    original, _, _, _ = common.CACHE[(shape, dtype, state_dtype)]
    def clone(x):
        if isinstance(x, LogArkState):return LogArkState(*(clone(v) for v in x))
        if isinstance(x, torch.Tensor):return x.clone()
        return x
    args = {k: clone(v) for k, v in original.items()}
    if mode == 'unequal_groups':
        for key in ('k_buf', 'v_buf'):args[key] = args[key][:, :, :1].contiguous()
        for key in ('key_idx', 'logk_buf'):args[key] = args[key][:, :, :1].contiguous()
        args['n_valid'] = args['n_valid'][:, :1].contiguous()
        args['q_pos_start'].copy_(torch.arange(68, device='cuda', dtype=torch.int32)[None])
    if mode == 'empty':
        for key in ('k_buf', 'v_buf', 'key_idx', 'logk_buf'):args[key] = args[key][:, :0]
        args['n_valid'].zero_()
    count = args['n_valid']
    if mode == 'implicit_count':args['n_valid'] = None
    if mode == 'strided':
        def stride(x):
            if isinstance(x, LogArkState):return LogArkState(*(stride(v) for v in x))
            if not isinstance(x, torch.Tensor):return x
            backing = torch.empty((*x.shape[:-1], 2*x.shape[-1]), dtype=x.dtype, device=x.device)
            view = backing[..., ::2];view.copy_(x);return view
        args = {k: stride(v) for k, v in args.items()}
    state64 = common._update_state_oracle(args['initial_state'], args['k_feature_log'][:,0], args['v_linear'][:,0], args['logf_linear'][:,0], args['linear_route'][:,0,:,0])
    state32 = common.update32(args['initial_state'], args['k_feature_log'][:,0], args['v_linear'][:,0], args['logf_linear'][:,0], args['linear_route'][:,0,:,0])
    def reference(fn, state):
        return fn(args['q_feature_log'][:,0], state, args['linear_scale'], args['q_attn'][:,0], args['k_buf'], args['v_buf'], args['key_idx'], args['q_pos_start'], args['logf_cumsum'], args['logk_buf'], count, args['attention_scale'])
    expected = reference(common._decode_oracle, state64)
    baseline = reference(common.decode32, state32).to(dtype)
    fn = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')._fused_decode_step_logstate
    for _ in range(2):
        for buf in args['final_state_buffers']:buf.fill_(float('nan'))
        actual, state = fn(**args)
        precision_policy.assert_close(actual[:,0].double(), expected, kind='forward', baseline=baseline.double())
        precision_policy.assert_close(state_comparison_value(state.mean, state64.mean), state64.mean, kind='state')
        precision_policy.assert_close(state_comparison_value(state.log_mass, state64.log_mass), state64.log_mass, kind='log')


@pytest.mark.parametrize('capacity',[511,512,513])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16,torch.float32])
@pytest.mark.parametrize('lengths',[[0,0,0,0],[33,33,33,33],[0,1,2,129],[0,0,128,513],[7,19,251,513]])
@pytest.mark.parametrize('shape',[(1,16,64,64),(2,20,65,67)])
@torch.inference_mode()
def test_grouped_decode_matches_balanced_reference(dtype,lengths,shape,capacity,monkeypatch,precision_policy, state_dtype):
 a=inputs(monkeypatch,*shape,capacity,capacity,dtype, state_dtype=state_dtype)
 a['n_valid'].copy_(torch.tensor([min(n,capacity) for n in lengths],device='cuda',dtype=a['n_valid'].dtype))
 mod=importlib.import_module('fla.ops.ark.log_state_recurrence.decode')

 check(a,precision_policy)


@torch.inference_mode()
def test_counts_rewritten_each_replay(monkeypatch, state_dtype):
 candidate=importlib.import_module('fla.ops.ark.log_state_recurrence.decode')
 a=inputs(monkeypatch,2,16,64,64,513,513,torch.bfloat16, state_dtype=state_dtype)
 tracker=Track(candidate._grouped_retained_scan)
 monkeypatch.setattr(candidate,'_grouped_retained_scan',tracker)
 for _ in range(3):candidate._fused_decode_step_logstate(**a)
 g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):candidate._fused_decode_step_logstate(**a)
 counts=tracker.kw['split_counts'];budget=tracker.kw['SPLITS']
 for vals in [[128]*4,[0,0,1,511],[0,0,0,0],[513,1,9,0],[128]*4]:
  a['n_valid'].copy_(torch.tensor(vals,device='cuda',dtype=a['n_valid'].dtype))
  counts.fill_(-777)
  g.replay();torch.cuda.synchronize()
  if sum(vals):
   expected=[1+n*(budget-4)//sum(vals) for n in vals]
   remainder=budget-sum(expected)
   expected=[n+(i<remainder) for i,n in enumerate(expected)]
  else:expected=[budget//4]*4
  torch.testing.assert_close(counts.cpu(),torch.tensor(expected,dtype=torch.int32).expand(2,-1),rtol=0,atol=0)


class Track:
 def __init__(self,k):self.k=k
 def __getitem__(self,grid):
  def call(*args,**kw):
   self.args=args;self.kw=kw;self.grid=grid
   self.compiled=self.k[grid](*args,**kw)
   return self.compiled
  return call


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16,torch.float32])
@pytest.mark.parametrize('mode',['three_kv_heads','two_state_heads'])
@torch.inference_mode()
def test_unequal_head_counts(dtype,mode,monkeypatch,precision_policy, state_dtype):
 hq=12 if mode=='three_kv_heads' else 16
 a=inputs(monkeypatch,2,hq,65,67,513,513,dtype, state_dtype=state_dtype)
 if mode=='three_kv_heads':
  for key in ['k_buf','v_buf','key_idx','logk_buf']:a[key]=a[key][:,:,:3]
  a['n_valid']=a['n_valid'][:,:3]
  a['n_valid'].copy_(torch.tensor([0,33,513],device='cuda',dtype=a['n_valid'].dtype))
 else:
  for key in ['k_feature_log','v_linear','linear_route','logf_linear']:a[key]=a[key][:,:,:2]
  a['initial_state']=LogArkState(*(x[:,:2] for x in a['initial_state']))
  a['final_state_buffers']=LogArkState(*(torch.empty_like(x) for x in a['initial_state']))
  a['n_valid'].copy_(torch.tensor([0,1,129,513],device='cuda',dtype=a['n_valid'].dtype))
 check(a,precision_policy)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("groups", [1, 4, 5])
@torch.inference_mode()
def test_direct_shared_position_decode(dtype, groups, state_dtype, ark_execution, precision_policy):
    torch.manual_seed(917)
    b, hk, d, t = 2, 2, 32, 65
    hq = hk * groups

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype)

    counts = torch.tensor([[0, 31], [65, 7]], device="cuda", dtype=torch.int32)
    indices = torch.arange(t, device="cuda")[None, :, None].expand(b, t, hk).clone()
    indices.masked_fill_(indices >= counts[:, None], -1)
    positions = torch.tensor([[32], [64]], device="cuda", dtype=torch.int32)
    log = -torch.rand(b, t, hk, device="cuda").cumsum(1) * 0.01
    args = dict(
        q_feature_log=rand(b, 1, hq, d),
        k_feature_log=rand(b, 1, hk, d),
        v_linear=rand(b, 1, hk, d),
        linear_route=torch.ones(b, 1, hk, 1, device="cuda", dtype=torch.bool),
        logf_linear=torch.full((b, 1, hk), -0.1, device="cuda"),
        q_attn=rand(b, 1, hq, d),
        k_buf=rand(b, t, hk, d),
        v_buf=rand(b, t, hk, d),
        key_idx=indices,
        logf_cumsum=log,
        logk_buf=log.clone(),
        attention_scale=d**-0.5,
        linear_scale=d**-0.5,
        initial_state=LogArkState(
            torch.zeros(b, hk, d, d, device="cuda", dtype=state_dtype),
            torch.zeros(b, hk, d, device="cuda", dtype=state_dtype),
        ),
        n_valid=counts,
    )
    dense, dense_state = fused_decode_step_logstate(
        q_pos_start=positions.repeat(1, hq), **args
    )
    compact, compact_state = ark_execution.inference_operator(
        fused_decode_step_logstate, dict(q_pos_start=positions, **args),
    )
    state64 = common._update_state_oracle(args["initial_state"], args["k_feature_log"][:, 0],
        args["v_linear"][:, 0], args["logf_linear"][:, 0], args["linear_route"][:, 0, :, 0])
    expected = common._decode_oracle(args["q_feature_log"][:, 0], state64, args["linear_scale"],
        args["q_attn"][:, 0], args["k_buf"], args["v_buf"], indices, positions.repeat(1, hq),
        log.repeat_interleave(hq // hk, -1), log, counts, args["attention_scale"])
    eager = common.eager_decode(dict(args, q_pos_start=positions))
    precision_policy.assert_close(compact[:, 0].double(), expected, baseline=eager, kind="forward")
    torch.testing.assert_close(compact, dense, rtol=1e-4, atol=1e-4)
    for got, expected in zip(compact_state, dense_state):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
