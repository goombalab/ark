"""Log-state decode readout coverage."""

import inspect
import math

import pytest
import torch

from fla.ops.ark.log_state_recurrence.decode import fused_decode_step_logstate
from fla.ops.ark.state import LogArkState
from tests.ops import ark_decode_test_helpers as reuse
from tests.ops.ark_decode_test_helpers import _decode_oracle
from tests.ops.ark_decode_test_helpers import _update_state_oracle
from tests.ops.recurrent_storage import state_comparison_value


def _fp32_reference(function):
    # Use the independent eager algorithm at FP32 for the baseline-relative
    # policy; the accuracy target remains its original FP64 implementation.
    namespace = function.__globals__.copy()
    source = inspect.getsource(function).replace('.double()', '.float()')
    source = source.replace('torch.float64', 'torch.float32')
    exec(source, namespace)
    return namespace[function.__name__]


_update32 = _fp32_reference(_update_state_oracle)


_decode32 = _fp32_reference(_decode_oracle)


@pytest.mark.parametrize('width', [64, 128, 129, 256, 511, 1024])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('empty', [False, True])
@torch.inference_mode()
def test_query_weight_tiles_against_independent_reference(
    width, dtype, empty, precision_policy, monkeypatch,
    state_dtype):
    inputs = {}

    class Captured(Exception):
        pass

    def capture(**kwargs):
        inputs.update(kwargs)
        raise Captured

    # Reuse the supported cache/input construction, including noncontiguous
    # strides, without using the decoder to construct reference outputs.
    with monkeypatch.context() as patch:
        patch.setattr(reuse, 'fused_decode_step_logstate', capture)
        with pytest.raises(Captured):
            reuse._check_reuse_oracle(32, 20, width, 128, True,
                                     '1+elu', dtype, 5, False, state_dtype=state_dtype)

    torch.manual_seed(932)
    inputs['q_feature_log'] = torch.randn_like(inputs['q_feature_log'], dtype=torch.float32) * 2
    inputs['k_feature_log'] = torch.randn_like(inputs['k_feature_log'], dtype=torch.float32) * 2
    inputs['initial_state'].mean.normal_()
    inputs['initial_state'].log_mass.normal_()
    inputs['linear_route'].copy_(torch.rand_like(inputs['linear_route'], dtype=torch.float32) > .5)
    if empty:
        inputs['q_feature_log'].fill_(-float('inf'))
        inputs['k_feature_log'].fill_(-float('inf'))
        inputs['initial_state'].mean.zero_()
        inputs['initial_state'].log_mass.fill_(-float('inf'))

    state_args = (inputs['initial_state'], inputs['k_feature_log'][:, 0],
                  inputs['v_linear'][:, 0], inputs['logf_linear'][:, 0],
                  inputs['linear_route'][:, 0, :, 0])
    state64 = _update_state_oracle(*state_args)
    state32 = _update32(*state_args)

    def reference(function, state):
        return function(
            inputs['q_feature_log'][:, 0], state, inputs['linear_scale'],
            inputs['q_attn'][:, 0], inputs['k_buf'], inputs['v_buf'],
            inputs['key_idx'], inputs['q_pos_start'], inputs['logf_cumsum'],
            inputs['logk_buf'], inputs['n_valid'], inputs['attention_scale'],
        )

    expected = reference(_decode_oracle, state64)
    counterpart = reference(_decode32, state32).to(dtype)
    # Poison caller-owned destinations to expose missing writes, including
    # partial final tiles and structural-zero state rows.
    inputs['final_state_buffers'] = LogArkState(
        *(torch.full_like(x, float('nan')) for x in inputs['final_state_buffers'])
    )
    actual, state = fused_decode_step_logstate(**inputs)
    precision_policy.assert_close(actual[:, 0].double(), expected,
                                  kind='forward', baseline=counterpart.double())
    precision_policy.assert_close(state_comparison_value(state.mean, state64.mean), state64.mean, kind='state')
    precision_policy.assert_close(state_comparison_value(state.log_mass, state64.log_mass), state64.log_mass, kind='log')


@pytest.mark.parametrize('empty', [False, True])
@torch.inference_mode()
def test_partial_weight_tile_inplace(empty, precision_policy, monkeypatch, state_dtype):
    import sys
    from fla.ops.ark.log_state_recurrence.decode import _fused_decode_step_logstate

    def inplace_step(**inputs):
        source = inputs['initial_state']
        inputs['initial_state'] = LogArkState(*(x.contiguous() for x in source))
        inputs.pop('final_state_buffers', None)
        inputs['inplace_state'] = True
        output, _ = _fused_decode_step_logstate(**inputs)
        return output, inputs['initial_state']

    monkeypatch.setattr(sys.modules[__name__], 'fused_decode_step_logstate', inplace_step)
    test_query_weight_tiles_against_independent_reference(
        129, torch.bfloat16, empty, precision_policy, monkeypatch, state_dtype
    )


def _reference(a, dtype):
    # Run the whole eager baseline in its stated working precision. Computing
    # the state in FP64 and then casting would be a mixed-precision baseline.
    mean, log = (x.to(dtype) for x in a['initial_state'])
    gate = a['logf_linear'][:, 0].to(dtype)
    decayed = log + gate[..., None]
    incoming = torch.where(a['linear_route'][:, 0, :, 0, None],
        a['k_feature_log'][:, 0].to(dtype), -torch.inf)
    merged = torch.logaddexp(decayed, incoming)
    old_weight = torch.where(torch.isfinite(decayed), torch.exp(decayed-merged), 0.)
    new_weight = torch.where(torch.isfinite(incoming), torch.exp(incoming-merged), 0.)
    value = a['v_linear'][:, 0].to(dtype)
    state = LogArkState(old_weight[..., None]*mean + new_weight[..., None]*value[..., None, :], merged)
    hq = a['q_attn'].shape[2]
    hk = a['k_buf'].shape[2]
    outputs = []
    for q in range(hq):
        sh, kh = q // (hq // 4), q // (hq // hk)
        logits = (a['k_buf'][0, :, kh].to(dtype) @ a['q_attn'][0, 0, q].to(dtype)) * a['attention_scale']
        logits += a['logf_cumsum'][0, -1, kh].to(dtype) - a['logk_buf'][0, :, kh].to(dtype)
        logits = torch.where(torch.arange(logits.numel(), device='cuda') < a['n_valid'][0, kh], logits, -torch.inf)
        leaves = a['q_feature_log'][0, 0, q].to(dtype) + state.log_mass[0, sh].to(dtype) + math.log(a['linear_scale'])
        weights = torch.softmax(torch.cat((leaves, logits)), 0)
        k = leaves.numel()
        retained = weights[k:]
        if dtype == torch.float32:
            retained = retained.to(a['q_attn'].dtype).float()
        outputs.append(weights[:k] @ state.mean[0, sh].to(dtype) + retained @ a['v_buf'][0, :, kh].to(dtype))
    return torch.stack(outputs)[None], state


@pytest.mark.parametrize('batch,hk', [(2048, 1), (1024, 2), (511, 4), (512, 4), (256, 8)])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('strided', [False, True])
@torch.inference_mode()
def test_merge_budget_groups_and_strides(batch, hk, dtype, strided, precision_policy, state_dtype):
    torch.manual_seed(240924)
    k, v, cap, hq = 17, 33, 513, 16
    rand = lambda *s: torch.randn(s, device='cuda')
    cum = (-.003 * torch.arange(cap, device='cuda').float())[None, :, None].expand(1, cap, hk).contiguous()
    counts = torch.zeros((1, hk), device='cuda', dtype=torch.int32)
    counts[0, 0] = cap
    if hk >= 4:
        counts[0, 1:3] = torch.tensor([129, 1], device='cuda')
    a = dict(q_feature_log=rand(1, 1, hq, k).to(dtype), k_feature_log=rand(1, 1, 4, k).to(dtype),
        v_linear=rand(1, 1, 4, v).to(dtype), linear_route=torch.tensor([[[[True], [False], [True], [False]]]], device='cuda'),
        logf_linear=torch.full((1, 1, 4), -.03, device='cuda'), q_attn=rand(1, 1, hq, k).to(dtype),
        k_buf=rand(1, cap, hk, k).to(dtype), v_buf=rand(1, cap, hk, v).to(dtype),
        key_idx=torch.arange(cap, device='cuda', dtype=torch.int32)[None, :, None].expand(1, cap, hk).contiguous(),
        q_pos_start=torch.full((1, hk), cap-1, device='cuda', dtype=torch.int32), logf_cumsum=cum, logk_buf=cum.clone(),
        attention_scale=k**-.5, linear_scale=k**-.5,
        initial_state=LogArkState((rand(1, 4, k, v)*.2).to(state_dtype), (rand(1, 4, k)+3).to(state_dtype)), n_valid=counts)
    expected, state = _reference(a, torch.float64)
    low, _ = _reference(a, torch.float32)
    low = low.to(dtype).double().expand(batch, -1, -1)
    expected = expected.expand(batch, -1, -1)
    def expand(x):
        x = x.expand(batch, *x.shape[1:]).contiguous()
        if strided:
            backing = torch.empty((*x.shape[:-1], 2*x.shape[-1]), device=x.device, dtype=x.dtype)
            view = backing[..., ::2]
            view.copy_(x)
            return view
        return x
    a = {n: expand(x) if isinstance(x, torch.Tensor) else LogArkState(*(expand(t) for t in x)) if isinstance(x, LogArkState) else x for n, x in a.items()}
    a['final_state_buffers'] = LogArkState(*(torch.full_like(x, float('nan')) for x in a['initial_state']))
    old = [x.clone() for x in a['initial_state']]
    for _ in range(2):
        output, actual_state = fused_decode_step_logstate(**a)
        precision_policy.assert_close(output[:, 0].double(), expected, kind='forward', baseline=low)
        for actual, ref in zip(actual_state, state):
            torch.testing.assert_close(state_comparison_value(actual, ref.expand_as(actual)), ref.expand_as(actual), rtol=2e-5, atol=2e-5)
        for actual, ref in zip(a['initial_state'], old):
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, actual_state = fused_decode_step_logstate(**a)
    graph.replay()
    precision_policy.assert_close(output[:, 0].double(), expected, kind='forward', baseline=low)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
def test_compact_decay_with_query_head_positions(dtype, monkeypatch, precision_policy, state_dtype):
    """The upstream per-query position view also accepts compact KV decay."""
    import sys
    original = fused_decode_step_logstate
    def expanded_positions(**args):
        args['q_pos_start'] = args['q_pos_start'].repeat_interleave(
            args['q_attn'].shape[2] // args['q_pos_start'].shape[1], dim=1)
        return original(**args)
    monkeypatch.setattr(sys.modules[__name__], 'fused_decode_step_logstate', expanded_positions)
    test_merge_budget_groups_and_strides(512, 4, dtype, True, precision_policy, state_dtype=state_dtype)
