"""Shared inputs, independent oracles, and checks for Ark log-state decode tests."""


import importlib
from functools import partial
import math
import sys

import pytest
import torch

from fla.ops.ark.state import LogArkState
from fla.ops.ark.log_state_recurrence.decode import fused_decode_step_logstate
from tests.ops.recurrent_storage import state_comparison_value


def _feature_log(kind: str, value: torch.Tensor) -> torch.Tensor:
    value = value.float()
    if kind == "exp":
        return value
    if kind == "1+elu":
        return torch.where(value < 0, value, torch.log1p(value))
    if kind == "relu":
        feature = torch.relu(value)
        return torch.where(
            feature > 0,
            torch.log(feature),
            torch.full_like(feature, -torch.inf),
        )
    raise AssertionError(kind)


def _update_state_oracle(
    state: LogArkState,
    k_log: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    route: torch.Tensor,
    *, work_dtype=torch.float64,
) -> LogArkState:
    mean, log_mass = (tensor.to(work_dtype) for tensor in state)
    k_log = k_log.to(work_dtype)
    value = value.to(work_dtype)
    gate = gate.to(work_dtype)
    route = route.to(torch.bool)
    decayed = torch.where(
        torch.isfinite(log_mass),
        log_mass + gate[..., None],
        torch.full_like(log_mass, -torch.inf),
    )
    incoming = torch.where(
        route[..., None],
        k_log,
        torch.full_like(k_log, -torch.inf),
    )
    merged = torch.logaddexp(decayed, incoming)
    old_weight = torch.where(
        torch.isfinite(decayed),
        torch.exp(decayed - merged),
        torch.zeros_like(merged),
    )
    new_weight = torch.where(
        torch.isfinite(incoming),
        torch.exp(incoming - merged),
        torch.zeros_like(merged),
    )
    merged_mean = (
        old_weight[..., None] * mean
        + new_weight[..., None] * value[..., None, :]
    )
    present = torch.isfinite(merged)
    return LogArkState(
        torch.where(present[..., None], merged_mean, torch.zeros_like(merged_mean)),
        merged,
    )


def _decode_oracle(
    q_log: torch.Tensor,
    state: LogArkState,
    linear_scale: float,
    q_attn: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    key_idx: torch.Tensor,
    q_pos: torch.Tensor,
    log_cum: torch.Tensor,
    logk: torch.Tensor,
    n_valid: torch.Tensor,
    attention_scale: float,
    *,
    fp32_probabilities: bool = False,
    work_dtype=torch.float64,
) -> torch.Tensor:
    # Default: mathematical FP64 attention. The opt-in mode isolates the
    # contraction after rounding max-shifted, unnormalized probabilities to
    # FP32. It does NOT perform an FP32 contraction or round softmax weights.
    B, HQ, K = q_log.shape
    H = state.log_mass.shape[1]
    HK = k_cache.shape[2]
    G = HQ // H
    GKV = HQ // HK
    outputs = torch.empty(
        (B, HQ, state.mean.shape[-1]), device=q_log.device, dtype=work_dtype
    )
    for b in range(B):
        for hq in range(HQ):
            h = hq // G
            hk = hq // GKV
            leaves = (
                q_log[b, hq].to(work_dtype)
                + state.log_mass[b, h].to(work_dtype)
                + math.log(linear_scale)
            )
            linear_log = torch.logsumexp(leaves, dim=0)
            if torch.isfinite(linear_log):
                linear_weight = torch.exp(leaves - linear_log)
                linear_mean = torch.sum(
                    linear_weight[:, None] * state.mean[b, h].to(work_dtype), dim=0
                )
            else:
                linear_mean = torch.zeros_like(outputs[b, hq])

            count = int(n_valid[b, hk].item())
            valid_slots = torch.arange(count, device=q_log.device)
            valid_slots = valid_slots[
                key_idx[b, :count, hk] <= q_pos[b, hq]
            ]
            if valid_slots.numel():
                attention_logits = (
                    torch.einsum(
                        "d,td->t",
                        q_attn[b, hq].to(work_dtype),
                        k_cache[b, valid_slots, hk].to(work_dtype),
                    )
                    * attention_scale
                    + log_cum[b, q_pos[b, hq], hq].to(work_dtype)
                    - logk[b, valid_slots, hk].to(work_dtype)
                )
                attention_log = torch.logsumexp(attention_logits, dim=0)
                if fp32_probabilities:
                    maximum = attention_logits.max()
                    probability = torch.exp(attention_logits - maximum).float().to(work_dtype)
                    mass = probability.sum()
                    attention_weight = probability / mass
                    attention_log = maximum + mass.log()
                else:
                    attention_weight = torch.softmax(attention_logits, dim=0)
                attention_mean = torch.sum(
                    attention_weight[:, None]
                    * v_cache[b, valid_slots, hk].to(work_dtype),
                    dim=0,
                )
            else:
                attention_log = torch.tensor(
                    -torch.inf, device=q_log.device, dtype=work_dtype
                )
                attention_mean = torch.zeros_like(outputs[b, hq])

            if torch.isfinite(linear_log) and torch.isfinite(attention_log):
                branch_log = torch.stack((linear_log, attention_log))
                branch_weight = torch.softmax(branch_log, dim=0)
                outputs[b, hq] = (
                    branch_weight[0] * linear_mean
                    + branch_weight[1] * attention_mean
                )
            elif torch.isfinite(linear_log):
                outputs[b, hq] = linear_mean
            elif torch.isfinite(attention_log):
                outputs[b, hq] = attention_mean
            else:
                outputs[b, hq].zero_()
    return outputs


def _check_reuse_oracle(
    batch, heads, key_dim, value_dim, strided, feature_map, dtype, history=5, scan_only=False,
    state_dtype=torch.float32, *, precision_policy=None,
):
    B, HQ, H, HK, K, V, TK = batch, heads, 4, 4, key_dim, value_dim, history
    generator = torch.Generator(device="cuda").manual_seed(9201)
    coordinate = torch.linspace(-1.0, 1.0, K, device="cuda")
    q_input = torch.where(
        (torch.arange(K, device="cuda") % 2) == 0,
        torch.full((K,), 1000.0, device="cuda"),
        torch.full((K,), -1000.0, device="cuda"),
    ) + coordinate
    k_input = -q_input
    q_log = _feature_log(feature_map, q_input)[None, None, None].expand(
        B, 1, HQ, K
    ).to(dtype).contiguous()
    k_log = _feature_log(feature_map, k_input)[None, None, None].expand(
        B, 1, H, K
    ).to(dtype).contiguous()
    v_new = torch.randn(
        (B, 1, H, V), generator=generator, device="cuda", dtype=torch.float32
    ).to(dtype)
    gate = torch.full((B, 1, H), -0.125, device="cuda")
    route = torch.ones((B, 1, H, 1), device="cuda", dtype=torch.bool)

    mean0 = torch.randn(
        (B, H, K, V), generator=generator, device="cuda", dtype=torch.float32
    )
    log0 = torch.where(
        (torch.arange(K, device="cuda") % 2) == 0,
        torch.full((K,), -900.0, device="cuda", dtype=torch.float32),
        torch.full((K,), 900.0, device="cuda", dtype=torch.float32),
    )[None, None].expand(B, H, K).contiguous()
    if scan_only:
        mean0.zero_()
        log0.fill_(-float("inf"))
        k_log.fill_(-float("inf"))
    mean0, log0 = mean0.to(state_dtype), log0.to(state_dtype)
    state0 = LogArkState(mean0, log0)
    state_expected = _update_state_oracle(
        state0, k_log[:, 0], v_new[:, 0], gate[:, 0], route[:, 0, :, 0]
    )

    q_attn = torch.randn(
        (B, 1, HQ, K), generator=generator, device="cuda", dtype=torch.float32
    ).to(dtype)
    k_cache = torch.randn(
        (B, TK, HK, K), generator=generator, device="cuda", dtype=torch.float32
    ).to(dtype)
    v_cache = torch.randn(
        (B, TK, HK, V), generator=generator, device="cuda", dtype=torch.float32
    ).to(dtype)
    key_idx = torch.arange(TK, device="cuda", dtype=torch.long)[
        None, :, None
    ].expand(B, TK, HK).contiguous()
    q_pos = torch.full((B, HQ), TK - 1, device="cuda", dtype=torch.int32)
    log_cum = (
        -0.03
        * torch.arange(TK, device="cuda", dtype=torch.float32)[None, :, None]
    ).expand(B, TK, HQ).contiguous()
    logk = log_cum[:, :, :HK].contiguous()
    n_valid = torch.full((B, HK), TK, device="cuda", dtype=torch.int32)
    state_buffers = LogArkState(
        torch.empty_like(mean0), torch.empty_like(log0)
    )

    def invoke(**args):
        if strided:
            def as_strided(x):
                backing = torch.empty((*x.shape[:-1], x.shape[-1] * 2), dtype=x.dtype, device=x.device)
                view = backing[..., ::2]
                view.copy_(x)
                return view
            for name, value in list(args.items()):
                if isinstance(value, torch.Tensor):
                    args[name] = as_strided(value)
                elif isinstance(value, LogArkState):
                    args[name] = LogArkState(*(as_strided(x) for x in value))
        for x in args['final_state_buffers']:
            x.fill_(float('nan'))
        return fused_decode_step_logstate(**args)

    actual, state_actual = invoke(
        q_feature_log=q_log,
        k_feature_log=k_log,
        v_linear=v_new,
        linear_route=route,
        logf_linear=gate,
        q_attn=q_attn,
        k_buf=k_cache,
        v_buf=v_cache,
        key_idx=key_idx,
        q_pos_start=q_pos,
        logf_cumsum=log_cum,
        logk_buf=logk,
        attention_scale=K**-0.5,
        linear_scale=K**-0.5,
        initial_state=state0,
        final_state_buffers=state_buffers,
        n_valid=n_valid,
    )
    expected = _decode_oracle(
        q_log[:, 0],
        state_expected,
        K**-0.5,
        q_attn[:, 0],
        k_cache,
        v_cache,
        key_idx,
        q_pos,
        log_cum,
        logk,
        n_valid,
        K**-0.5,
    )
    torch.testing.assert_close(
        state_comparison_value(state_actual.log_mass, state_expected.log_mass),
        state_expected.log_mass,
        rtol=1e-12,
        atol=1e-10,
    )
    torch.testing.assert_close(
        state_comparison_value(state_actual.mean, state_expected.mean), state_expected.mean, rtol=1e-12, atol=1e-10
    )
    # Input-capture callers exit inside invoke(), before the accuracy checks.
    assert precision_policy is not None
    baseline = eager_decode(dict(
        initial_state=state0, q_feature_log=q_log, k_feature_log=k_log,
        v_linear=v_new, linear_route=route, logf_linear=gate, q_attn=q_attn,
        k_buf=k_cache, v_buf=v_cache, key_idx=key_idx, q_pos_start=q_pos,
        logf_cumsum=log_cum, logk_buf=logk, n_valid=n_valid,
        attention_scale=K**-0.5, linear_scale=K**-0.5,
    ))
    precision_policy.assert_close(actual[:, 0].double(), expected, kind="forward", baseline=baseline)
    for field, ref, kind in zip(state_actual, state_expected, ("state", "log")):
        precision_policy.assert_close(state_comparison_value(field, ref), ref, kind=kind)
    output_tolerance = {
        torch.float32: 2e-5,
        torch.bfloat16: 2e-2,
        torch.float16: 3e-3,
    }[dtype]
    torch.testing.assert_close(
        actual[:, 0].double(),
        expected,
        rtol=output_tolerance,
        atol=output_tolerance,
    )
    assert torch.isfinite(actual).all()


update32 = partial(_update_state_oracle, work_dtype=torch.float32)
decode32 = partial(_decode_oracle, work_dtype=torch.float32)


def eager_decode(a):
    """One-token eager baseline. Round QK, probabilities and PV at storage
    precision. Keep state update, normalization and branch mixing in FP32.
    Group heads without expanding the cache over queries.
    """
    q = a["q_attn"][:, 0]
    k, v = a["k_buf"].transpose(1, 2), a["v_buf"].transpose(1, 2)
    batch, heads, _ = q.shape
    _, kv_heads, length, _ = k.shape
    state = update32(a["initial_state"], a["k_feature_log"][:, 0], a["v_linear"][:, 0],
                     a["logf_linear"][:, 0], a["linear_route"][:, 0, :, 0])
    def normalize(scores):
        mass = scores.logsumexp(-1, keepdim=True)
        weights = torch.where(torch.isfinite(mass), (scores - mass).exp(), 0.)
        return mass.flatten(1), weights.to(q.dtype)

    feature = a["q_feature_log"][:, 0].float().unflatten(1, (state.mean.size(1), -1))
    linear_log, weights = normalize(feature + state.log_mass.unsqueeze(2) + math.log(a["linear_scale"]))
    linear = (weights @ state.mean.to(q.dtype)).flatten(1, 2).float()
    pos = a["q_pos_start"].reshape(batch, -1).long()
    pos = pos.repeat_interleave(heads // pos.size(1), 1)
    history = a["logf_cumsum"]
    history = history.repeat_interleave(heads // history.size(-1), -1)
    decay = history.gather(1, pos[:, None]).squeeze(1)
    scores = (q.unflatten(1, (kv_heads, -1)) @ k.transpose(-2, -1)).float()
    scores = scores * a["attention_scale"] + decay.reshape(batch, kv_heads, -1, 1)
    scores = scores - a["logk_buf"].transpose(1, 2).unsqueeze(2)
    valid = torch.arange(length, device=q.device) < a["n_valid"][..., None]
    visible = a["key_idx"].transpose(1, 2).unsqueeze(2) <= pos.reshape(batch, kv_heads, -1, 1)
    attn_log, probs = normalize(scores.masked_fill(~(visible & valid.unsqueeze(2)), -torch.inf))
    attention = (probs @ v).flatten(1, 2).float()
    logs = torch.stack((linear_log, attn_log), -1)
    mix = torch.where(torch.isfinite(logs).any(-1, keepdim=True), logs.softmax(-1), 0.)
    return (mix[..., :1] * linear + mix[..., 1:] * attention).to(q.dtype)


CACHE = {}


@torch.inference_mode()
def check_actual_policy(name,shape,dtype,precision_policy,monkeypatch, state_dtype):
 key=(shape,dtype,state_dtype)
 if key not in CACHE:
  args={}
  class Captured(Exception):pass
  def capture(**kw):args.update(kw);raise Captured
  with monkeypatch.context() as m:
   m.setattr(sys.modules[__name__],'fused_decode_step_logstate',capture)
   with pytest.raises(Captured):_check_reuse_oracle(*shape,False,'1+elu',dtype,129,False, state_dtype=state_dtype)
  torch.manual_seed(932)
  args['q_feature_log']=torch.randn_like(args['q_feature_log'],dtype=torch.float32)*2
  args['k_feature_log']=torch.randn_like(args['k_feature_log'],dtype=torch.float32)*2
  args['initial_state'].log_mass.normal_();args['initial_state'].mean.normal_()
  args['linear_route'].copy_(torch.rand_like(args['linear_route'],dtype=torch.float32)>.5)
  state64=_update_state_oracle(args['initial_state'],args['k_feature_log'][:,0],args['v_linear'][:,0],args['logf_linear'][:,0],args['linear_route'][:,0,:,0])
  state32=update32(args['initial_state'],args['k_feature_log'][:,0],args['v_linear'][:,0],args['logf_linear'][:,0],args['linear_route'][:,0,:,0])
  def call(fn,state):return fn(args['q_feature_log'][:,0],state,args['linear_scale'],args['q_attn'][:,0],args['k_buf'],args['v_buf'],args['key_idx'],args['q_pos_start'],args['logf_cumsum'],args['logk_buf'],args['n_valid'],args['attention_scale'])
  ref=call(_decode_oracle,state64);base=call(decode32,state32).to(dtype)
  CACHE[key]=(args,state64,ref,base)
 args,state64,ref,base=CACHE[key]
 kwargs=dict(args);kwargs['final_state_buffers']=LogArkState(*(torch.full_like(t,float('nan')) for t in args['initial_state']))
 actual,state=__import__('fla.ops.ark.log_state_recurrence.decode',fromlist=['_fused_decode_step_logstate'])._fused_decode_step_logstate(**kwargs)
 if dtype == torch.bfloat16:
  rounded = dict(kwargs, q_feature_log=kwargs["q_feature_log"].bfloat16(),
                 k_feature_log=kwargs["k_feature_log"].bfloat16(),
                 final_state_buffers=LogArkState(*(torch.empty_like(x) for x in state)))
  _check_scan(rounded, precision_policy)
 precision_policy.assert_close(actual[:,0].double(),ref,kind='forward',baseline=base.double())
 precision_policy.assert_close(state_comparison_value(state.mean, state64.mean),state64.mean,kind='state')
 precision_policy.assert_close(state_comparison_value(state.log_mass, state64.log_mass),state64.log_mass,kind='log')


def _capture_edge_inputs(shape, monkeypatch, state_dtype=torch.float32):
    # Capture valid layouts without first running an unrelated random-input
    # precision assertion; each test below supplies its own reference.
    args = {}

    class Captured(Exception):
        pass

    def capture(**kwargs):
        args.update(kwargs)
        raise Captured

    with monkeypatch.context() as patch:
        patch.setattr(sys.modules[__name__], 'fused_decode_step_logstate', capture)
        with pytest.raises(Captured):
            _check_reuse_oracle(
                *shape, False, '1+elu', torch.float32, 129, False, state_dtype=state_dtype)
    return args


def scan_inputs(monkeypatch,b,hq,k,v,capacity,n,dtype,seed=7283, state_dtype=torch.float32):
    captured={}
    class Captured(Exception):pass
    def capture(**kwargs):captured.update(kwargs);raise Captured
    with monkeypatch.context() as patch:
        patch.setattr(sys.modules[__name__],'fused_decode_step_logstate',capture)
        with pytest.raises(Captured):
            _check_reuse_oracle(b,hq,k,v,False,'1+elu',dtype,max(1,n),False, state_dtype=state_dtype)
    a=captured
    torch.manual_seed(seed)
    a['q_feature_log']=torch.randn_like(a['q_feature_log'],dtype=torch.float32)
    a['k_feature_log']=torch.randn_like(a['k_feature_log'],dtype=torch.float32)
    a['initial_state'].mean.normal_();a['initial_state'].log_mass.normal_()
    a['n_valid'].fill_(n)
    for key in ('k_buf','v_buf','key_idx','logk_buf'):
        old=a[key];shape=list(old.shape);shape[1]=capacity
        padded=torch.full(shape,-1 if key=='key_idx' else 0,device=old.device,dtype=old.dtype)
        padded[:,:old.shape[1]].copy_(old);a[key]=padded
    return a


def _uniform_history_oracle(a, state, count):
    """Batch independent query heads for the dense-prefix schedule test."""
    dtype = state.mean.dtype
    q = a["q_attn"][:, 0].to(dtype)
    batch, heads, _ = q.shape
    assert (a["n_valid"] == count).all()
    positions = a["q_pos_start"].long()
    indices = a["key_idx"][:, :count].repeat_interleave(heads // a["key_idx"].size(2), 2)
    assert (indices <= positions[:, None]).all()

    def expand(x):
        return x.repeat_interleave(heads // x.size(1), 1).to(dtype)

    leaves = a["q_feature_log"][:, 0].to(dtype) + expand(state.log_mass) + math.log(a["linear_scale"])
    def log_mass(rows):
        # FP32 reduction order changes when CUDA batches the rows. Keep the
        # same reductions as the scalar oracle before rounding its output.
        if rows.dtype == torch.float32:
            return torch.stack([r.logsumexp(0) for r in rows.flatten(0, 1)]).view(batch, heads)
        return rows.logsumexp(-1)

    linear_log = log_mass(leaves)
    weights = (leaves - linear_log[..., None]).exp()
    linear = (weights[..., None] * expand(state.mean)).sum(-2)

    def cache(name):
        return expand(a[name][:, :count].transpose(1, 2))

    decay = a["logf_cumsum"].gather(1, positions[:, None]).squeeze(1).to(dtype)
    logits = torch.einsum("bhd,bhtd->bht", q, cache("k_buf")) * a["attention_scale"]
    logits = logits + decay[..., None] - cache("logk_buf")
    soft = (logits.softmax(-1)[..., None] * cache("v_buf")).sum(-2)
    mix = torch.stack((linear_log, log_mass(logits)), -1).softmax(-1)
    return mix[..., :1] * linear + mix[..., 1:] * soft


def check_scan(a,policy, *, uniform_history=None):
    if a["q_attn"].dtype == torch.bfloat16 and a["q_feature_log"].dtype == torch.float32:
        _check_scan(dict(a, q_feature_log=a["q_feature_log"].bfloat16(),
                         k_feature_log=a["k_feature_log"].bfloat16()), policy, uniform_history)
    return _check_scan(a, policy, uniform_history)


def _check_scan(a,policy,uniform_history=None):
    state_dtype = a["initial_state"].mean.dtype
    state64=_update_state_oracle(a['initial_state'],a['k_feature_log'][:,0],a['v_linear'][:,0],a['logf_linear'][:,0],a['linear_route'][:,0,:,0])
    state32=update32(a['initial_state'],a['k_feature_log'][:,0],a['v_linear'][:,0],a['logf_linear'][:,0],a['linear_route'][:,0,:,0])
    def ref(fn,state):
        if uniform_history is not None:
            batched = _uniform_history_oracle(a, state, uniform_history)
            # Cross-check the first batch element with the scalar head loop.
            sample = fn(a['q_feature_log'][:1, 0], LogArkState(*(v[:1] for v in state)),
                        a['linear_scale'], a['q_attn'][:1, 0], a['k_buf'][:1], a['v_buf'][:1],
                        a['key_idx'][:1], a['q_pos_start'][:1], a['logf_cumsum'][:1],
                        a['logk_buf'][:1], a['n_valid'][:1], a['attention_scale'])
            torch.testing.assert_close(batched[:1], sample, rtol=2e-12, atol=2e-12)
            return batched
        return fn(a['q_feature_log'][:,0],state,a['linear_scale'],a['q_attn'][:,0],a['k_buf'],a['v_buf'],a['key_idx'],a['q_pos_start'],a['logf_cumsum'],a['logk_buf'],a['n_valid'],a['attention_scale'])
    expected=ref(_decode_oracle,state64)
    baseline=ref(decode32,state32).to(a['q_attn'].dtype)
    for x in a['final_state_buffers']:x.fill_(float('nan'))
    actual,state=importlib.import_module('fla.ops.ark.log_state_recurrence.decode')._fused_decode_step_logstate(**a)
    policy.assert_close(actual[:, 0].double(), expected, kind="forward", baseline=eager_decode(a))
    policy.assert_close(actual[:,0].double(),expected,kind='forward',baseline=baseline.double())
    policy.assert_close(state_comparison_value(state.mean, state64.mean),state64.mean,kind='state')
    policy.assert_close(state_comparison_value(state.log_mass, state64.log_mass),state64.log_mass,kind='log')
    return actual,state


def inplace_inputs(dtype=torch.bfloat16, value_dim=65, history=7, *, shape=(2,2,6,3,17,9), state_dtype=torch.float32):
    torch.manual_seed(123)
    b,h,hq,hk,k,cap=shape
    def rand(*shape):return torch.randn(*shape,device='cuda',dtype=dtype)
    # Strided projection outputs, unequal state/KV groups, partial K/V/Q tiles.
    q=rand(b,1,hq,k*2)[...,::2]
    logs=torch.randn(b,h,k,device='cuda');logs[...,0]=-torch.inf
    means=torch.randn(b,h,k,value_dim,device='cuda');means[...,0,:]=0
    return dict(q_feature_log=q,k_feature_log=rand(b,1,h,k),v_linear=rand(b,1,h,value_dim),
        linear_route=torch.rand(b,1,h,1,device='cuda')>.3,logf_linear=torch.full((b,1,h),-.03,device='cuda'),
        q_attn=rand(b,1,hq,k),k_buf=rand(b,cap,hk,k),v_buf=rand(b,cap,hk,value_dim),
        key_idx=torch.arange(cap,device='cuda',dtype=torch.int32)[None,:,None].expand(b,cap,hk).contiguous(),
        q_pos_start=torch.full((b,),cap-1,device='cuda',dtype=torch.int32),
        logf_cumsum=torch.zeros(b,cap,hk,device='cuda'),logk_buf=torch.zeros(b,cap,hk,device='cuda'),
        n_valid=torch.full((b,hk),history,device='cuda',dtype=torch.int32),attention_scale=k**-.5,linear_scale=k**-.5,
        initial_state=LogArkState(means.to(state_dtype),logs.to(state_dtype)))


def check_branch_mass_underflow(precision_policy, monkeypatch, log_mass, state_dtype):
    args = _capture_edge_inputs((1, 4, 17, 19), monkeypatch, state_dtype=state_dtype)
    args['q_attn'].zero_()
    args['k_buf'].zero_()
    args['v_buf'].zero_()
    args['n_valid'].fill_(1)
    args['logf_cumsum'].zero_()
    args['logk_buf'].zero_()
    args['q_feature_log'].zero_()
    args['k_feature_log'].fill_(-torch.inf)
    args['linear_route'].zero_()
    args['logf_linear'].zero_()
    args['linear_scale'] = 1.0
    args['initial_state'].mean.fill_(1e30)
    args['initial_state'].log_mass.fill_(log_mass)

    def reference(fn):
        return fn(
            args['q_feature_log'][:, 0], args['initial_state'],
            args['linear_scale'], args['q_attn'][:, 0], args['k_buf'],
            args['v_buf'], args['key_idx'], args['q_pos_start'],
            args['logf_cumsum'], args['logk_buf'], args['n_valid'],
            args['attention_scale'],
        )

    expected = reference(_decode_oracle)
    baseline = reference(decode32)
    out, _ = importlib.import_module(
        'fla.ops.ark.log_state_recurrence.decode'
    )._fused_decode_step_logstate(**args)
    precision_policy.assert_close(
        out[:, 0].double(), expected, kind="forward", baseline=baseline.double(),
    )
