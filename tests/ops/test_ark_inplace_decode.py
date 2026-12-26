"""In-place means and log-mass snapshot must remain race-free across value tiles."""
from tests.ops.recurrent_storage import state_comparison_value
import pytest
from tests.ops.ark_decode_test_helpers import eager_decode
import torch
from fla.ops.ark.log_state_recurrence.decode import fused_decode_step_logstate
from fla.ops.ark.state import LogArkState
from tests.ops.ark_decode_test_helpers import inplace_inputs as inputs
from tests.ops.ark_decode_test_helpers import _update_state_oracle, _decode_oracle

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16,torch.float32])
@pytest.mark.parametrize('history',[0,7])
@pytest.mark.parametrize('value_dim',[1,65,129])
@torch.inference_mode()
def test_inplace_multistep_reference(dtype,history,value_dim, precision_policy, state_dtype):
    a=inputs(dtype,value_dim,history, state_dtype=state_dtype);scratch=torch.empty_like(a['initial_state'].log_mass)
    ptrs=[x.data_ptr() for x in a['initial_state']]
    for step in range(4):
        a['linear_route'].fill_(step%2==0)
        a['logf_linear'].fill_(-torch.inf if step==1 else -.03)
        old=LogArkState(*(x.clone() for x in a['initial_state']))
        expected_state=_update_state_oracle(old,a['k_feature_log'][:,0],a['v_linear'][:,0],a['logf_linear'][:,0],a['linear_route'][:,0,:,0])
        expected=_decode_oracle(a['q_feature_log'][:,0],expected_state,a['linear_scale'],a['q_attn'][:,0],a['k_buf'],a['v_buf'],a['key_idx'],a['q_pos_start'][:,None].expand(-1,6),a['logf_cumsum'].repeat_interleave(2,-1),a['logk_buf'],a['n_valid'],a['attention_scale'])
        eager = eager_decode(dict(a, initial_state=old))
        baseline,_=fused_decode_step_logstate(**dict(a,initial_state=old))
        out,state=fused_decode_step_logstate(**a,inplace_state=True,log_mass_scratch=scratch)
        assert [x.data_ptr() for x in state]==ptrs
        policy=precision_policy
        precision_policy.assert_close(out[:, 0].double(), expected, kind="forward", baseline=eager)
        policy.assert_close(out[:,0].double(),expected,kind='forward',baseline=baseline[:,0].double())
        policy.assert_close(state_comparison_value(state.mean, expected_state.mean),expected_state.mean,kind='state')
        precision_policy.assert_close(state_comparison_value(state.log_mass, expected_state.log_mass), expected_state.log_mass, kind="log")


@torch.inference_mode()
def test_inplace_graph_replay_and_retained_means(state_dtype):
    a=inputs(state_dtype=state_dtype);a['linear_route'].zero_();scratch=torch.empty_like(a['initial_state'].log_mass)
    before=LogArkState(*(x.clone() for x in a['initial_state']))
    for _ in range(3):fused_decode_step_logstate(**a,inplace_state=True,log_mass_scratch=scratch)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out,state=fused_decode_step_logstate(**a,inplace_state=True,log_mass_scratch=scratch)
    for x,y in zip(a['initial_state'],before):x.copy_(y)
    for _ in range(20):graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(state.mean,before.mean,rtol=0,atol=0)
    expected=before.log_mass.clone()
    for _ in range(20):expected.add_(-.03)
    torch.testing.assert_close(state.log_mass,expected,rtol=0,atol=0)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_inplace_graph_empty_head_transitions(dtype, precision_policy, state_dtype):
    # Unequal KV/state groups put empty and nonempty queries in one readout CTA.
    a = inputs(dtype, 65, 0, shape=(2, 2, 6, 3, 17, 520), state_dtype=state_dtype)
    scratch = torch.empty_like(a['initial_state'].log_mass)
    for _ in range(3):
        fused_decode_step_logstate(**a, inplace_state=True, log_mass_scratch=scratch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, state = fused_decode_step_logstate(
            **a, inplace_state=True, log_mass_scratch=scratch)
    histories = [
        [[0, 0, 0], [0, 0, 0]],
        [[0, 7, 0], [7, 0, 1]],
        [[7, 0, 1], [0, 7, 0]],
        [[0, 0, 0], [0, 0, 0]],
    ]
    for step, lengths in enumerate(histories):
        a['n_valid'].copy_(torch.tensor(lengths, device='cuda', dtype=torch.int32))
        a['linear_route'].fill_(step != 3)
        a['logf_linear'].fill_(-torch.inf if step == 3 else -.03)
        old = LogArkState(*(x.clone() for x in a['initial_state']))
        expected_state = _update_state_oracle(
            old, a['k_feature_log'][:, 0], a['v_linear'][:, 0],
            a['logf_linear'][:, 0], a['linear_route'][:, 0, :, 0])
        expected = _decode_oracle(
            a['q_feature_log'][:, 0], expected_state, a['linear_scale'],
            a['q_attn'][:, 0], a['k_buf'], a['v_buf'], a['key_idx'],
            a['q_pos_start'][:, None].expand(-1, 6),
            a['logf_cumsum'].repeat_interleave(2, -1), a['logk_buf'],
            a['n_valid'], a['attention_scale'])
        eager = eager_decode(dict(a, initial_state=old))
        baseline, _ = fused_decode_step_logstate(**dict(a, initial_state=old))
        output.fill_(float('nan'))
        scratch.fill_(float('nan'))
        graph.replay()
        policy = precision_policy
        precision_policy.assert_close(output[:, 0].double(), expected, kind="forward", baseline=eager)
        policy.assert_close(output[:, 0].double(), expected, kind='forward',
                            baseline=baseline[:, 0].double())
        policy.assert_close(state_comparison_value(state.mean, expected_state.mean), expected_state.mean, kind='state')
        precision_policy.assert_close(state_comparison_value(state.log_mass, expected_state.log_mass), expected_state.log_mass, kind="log")
        torch.testing.assert_close(scratch, old.log_mass, rtol=0, atol=0)


@torch.inference_mode()
def test_inplace_rejects_scratch_alias_before_mutation(state_dtype):
    a=inputs(state_dtype=state_dtype);before=a['initial_state'].mean.clone()
    with pytest.raises(ValueError,match='overlap'):
        fused_decode_step_logstate(**a,inplace_state=True,log_mass_scratch=a['initial_state'].log_mass)
    torch.testing.assert_close(a['initial_state'].mean,before,rtol=0,atol=0)


@pytest.mark.parametrize("kind", ["cancellation", "decay_overflow", "decay_threshold"])
@torch.inference_mode()
def test_inplace_extreme_state(kind, state_dtype):
    a=inputs(torch.float32,65,0, state_dtype=state_dtype)
    state=a['initial_state']
    if kind=='cancellation':
        state.mean.fill_(3e38);state.log_mass.zero_()
        a['k_feature_log'].zero_();a['v_linear'].fill_(-float(state.mean.flatten()[0]))
        a['linear_route'].fill_(True);a['logf_linear'].zero_()
    else:
        state.mean.fill_(42);state.log_mass.fill_(-torch.finfo(state_dtype).max)
        a['linear_route'].zero_()
        a['logf_linear'].fill_(-3e38 if kind=='decay_overflow' else -(2.**102))
    baseline,expected=fused_decode_step_logstate(**dict(a,initial_state=LogArkState(*(x.clone() for x in state))))
    out,actual=fused_decode_step_logstate(**a,inplace_state=True)
    for x,y in zip(actual,expected):torch.testing.assert_close(x,y,rtol=0,atol=0)
    torch.testing.assert_close(out,baseline,rtol=0,atol=0)
    assert torch.isfinite(out).all()
    if kind=='cancellation':assert torch.count_nonzero(actual.mean)==0


@torch.inference_mode()
def test_inplace_snapshot_multiple_query_tiles(state_dtype):
    a=inputs(torch.float32,129,7, state_dtype=state_dtype)
    a['q_feature_log']=torch.randn(2,1,60,17,device='cuda')
    a['q_attn']=torch.randn(2,1,60,17,device='cuda')
    baseline,expected=fused_decode_step_logstate(**dict(a,initial_state=LogArkState(*(x.clone() for x in a['initial_state']))))
    out,state=fused_decode_step_logstate(**a,inplace_state=True)
    torch.testing.assert_close(out,baseline,rtol=0,atol=0)
    for x,y in zip(state,expected):torch.testing.assert_close(x,y,rtol=0,atol=0)


@pytest.mark.parametrize("batch", [127, 128, 129])
@torch.inference_mode()
def test_inplace_wide_value_schedule_reference(batch, precision_policy, state_dtype):
    """Independent state/output oracle across the H100 wide-value boundary."""
    a = inputs(value_dim=128, shape=(batch, 4, 20, 4, 128, 9), state_dtype=state_dtype)
    for step in range(3):
        a['linear_route'].fill_(step != 2)
        a['logf_linear'].fill_(-torch.inf if step == 1 else -.03)
        expected_state = _update_state_oracle(
            a['initial_state'], a['k_feature_log'][:, 0], a['v_linear'][:, 0],
            a['logf_linear'][:, 0], a['linear_route'][:, 0, :, 0])
        expected = _decode_oracle(
            a['q_feature_log'][:, 0], expected_state, a['linear_scale'],
            a['q_attn'][:, 0], a['k_buf'], a['v_buf'], a['key_idx'],
            a['q_pos_start'][:, None].expand(-1, 20),
            a['logf_cumsum'].repeat_interleave(5, -1), a['logk_buf'],
            a['n_valid'], a['attention_scale'])
        eager = eager_decode(a)
        out, state = fused_decode_step_logstate(**a, inplace_state=True)
        policy = precision_policy
        precision_policy.assert_close(out[:, 0].double(), expected, kind="forward", baseline=eager)
        policy.assert_close(out[:, 0].double(), expected, kind='forward',
                            baseline=expected.to(out.dtype).double())
        policy.assert_close(state_comparison_value(state.mean, expected_state.mean), expected_state.mean, kind='state')
        precision_policy.assert_close(state_comparison_value(state.log_mass, expected_state.log_mass), expected_state.log_mass, kind="log")


@torch.inference_mode()
def test_inplace_mixed_presence_extreme_cancellation(state_dtype, precision_policy):
    a = inputs(torch.float32, 65, 0, state_dtype=state_dtype)
    state = a['initial_state']
    state.mean.zero_()
    state.log_mass.fill_(-torch.inf)
    state.log_mass[..., 2:4] = 0.
    state.mean[..., 2:4, :] = 3e38
    a['k_feature_log'].fill_(-torch.inf)
    a['k_feature_log'][..., 1] = 0.
    a['k_feature_log'][..., 3] = 0.
    a['v_linear'].fill_(-state.mean[0, 0, 2, 0].item())
    a['q_feature_log'].zero_()
    a['logf_linear'].zero_()
    a['linear_route'].fill_(True)
    expected = _update_state_oracle(state, a['k_feature_log'][:, 0],
        a['v_linear'][:, 0], a['logf_linear'][:, 0], a['linear_route'][:, 0, :, 0])
    out, actual = fused_decode_step_logstate(**a, inplace_state=True)
    torch.testing.assert_close(actual.mean.double(), expected.mean, rtol=0, atol=0)
    precision_policy.assert_close(state_comparison_value(actual.log_mass, expected.log_mass), expected.log_mass, kind="log")
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["cpu", "mean", "log_mass", "scratch"])
@torch.inference_mode()
def test_inplace_retained_counts_reject_device_or_alias_before_launch(monkeypatch, target, state_dtype):
    import importlib
    mod = importlib.import_module("fla.ops.ark.log_state_recurrence.decode")
    a = inputs(state_dtype=state_dtype)
    scratch = torch.empty_like(a["initial_state"].log_mass)
    if target == "cpu":
        a["n_valid"] = a["n_valid"].cpu()
    else:
        storage = scratch if target == "scratch" else getattr(a["initial_state"], target)
        a["n_valid"] = storage.view(-1).view(torch.int32)[:6].view(2, 3)
    before = tuple(x.clone() for x in a["initial_state"])

    class NoLaunch:
        def __getitem__(self, grid):
            pytest.fail("invalid retained-count device/alias reached the scan launch")

    monkeypatch.setattr(mod, "_grouped_retained_scan", NoLaunch())
    with pytest.raises((ValueError, RuntimeError), match="CUDA-only|overlap"):
        mod.fused_decode_step_logstate(**a, inplace_state=True, log_mass_scratch=scratch)
    for actual, expected in zip(a["initial_state"], before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('compiled', [False, True])
@torch.inference_mode()
def test_inplace_decode_rejects_aliased_scratch_in_execution_modes(compiled, state_dtype):
    args = inputs(torch.bfloat16, 16, 1, state_dtype=state_dtype)
    original = tuple(t.clone() for t in args['initial_state'])
    run = torch.compile(fused_decode_step_logstate, fullgraph=True) if compiled else fused_decode_step_logstate
    with pytest.raises(ValueError, match='log_mass_scratch must not overlap decode inputs'):
        run(**args, inplace_state=True, log_mass_scratch=args['initial_state'].log_mass)
    for actual, expected in zip(args['initial_state'], original):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
