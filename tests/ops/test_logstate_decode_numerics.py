"""Log-state decode numerics coverage."""

import importlib
import math

import pytest
import torch

from fla.ops.ark.log_state_recurrence.decode import fused_decode_step_logstate
from fla.ops.ark.state import LogArkState
from tests.ops import ark_decode_test_helpers as t
from tests.ops.ark_decode_test_helpers import _capture_edge_inputs
from tests.ops.ark_decode_test_helpers import inplace_inputs


@pytest.mark.parametrize('fp32_probabilities', [True, False], ids=['fp32-probabilities', 'full-fp64'])
@pytest.mark.parametrize('branch,high,low', [
    ('scan', 129, 127),
    ('scan', 247, 136),
    ('scan', 192, 29),
    ('scan', 256, 129),
    ('scan', 512, 127),
    ('scan', 1024, 129),
    ('scan', 16384, 127),
    ('linear', 129, 127),
])
@torch.inference_mode()
def test_probability_rounding_cancellation(
    precision_policy, monkeypatch, branch, high, low, fp32_probabilities, record_property,
    state_dtype,
):
    shape = (1, 4, 17, 19)
    dtype = torch.bfloat16
    t.check_actual_policy('common', shape, dtype, precision_policy, monkeypatch, state_dtype=state_dtype)
    src = t.CACHE[shape, dtype, state_dtype][0]

    def clone(x):
        if isinstance(x, LogArkState):
            return LogArkState(*(v.clone() for v in x))
        return x.clone() if isinstance(x, torch.Tensor) else x
    a = {k: clone(v) for k, v in src.items()}
    a['q_feature_log'].fill_(-torch.inf)
    a['k_feature_log'].fill_(-torch.inf)
    a['initial_state'].mean.zero_()
    a['initial_state'].log_mass.fill_(-torch.inf)
    a['linear_route'].zero_()
    a['q_attn'].zero_()
    a['k_buf'].zero_()
    a['v_buf'].zero_()
    a['logf_cumsum'].zero_()
    a['logk_buf'].fill_(80.0)
    a['logk_buf'][:, 0] = math.log(high / low)
    a['logk_buf'][:, 1] = 0.0
    a['v_buf'][:, 0] = high
    a['v_buf'][:, 1] = -low
    a['v_buf'][:, :2, :, -1] = 1.0
    if branch == 'linear':
        a['n_valid'].zero_()
        a['linear_scale'] = 1.0
        a['logf_linear'].zero_()
        a['q_feature_log'].fill_(-80.0)
        a['q_feature_log'][..., 0] = -math.log(high / low)
        a['q_feature_log'][..., 1] = 0.0
        a['initial_state'].log_mass.zero_()
        a['initial_state'].mean.zero_()
        a['initial_state'].mean[:, :, 0, :] = high
        a['initial_state'].mean[:, :, 1, :] = -low
        a['initial_state'].mean[:, :, :2, -1] = 1.0
    state64 = t._update_state_oracle(a['initial_state'], a['k_feature_log'][:, 0], a['v_linear'][:, 0], a['logf_linear'][:, 0], a['linear_route'][:, 0, :, 0])

    def ref(fn, **kwargs):
        return fn(a['q_feature_log'][:, 0], state64, a['linear_scale'], a['q_attn'][:, 0], a['k_buf'], a['v_buf'], a['key_idx'], a['q_pos_start'], a['logf_cumsum'], a['logk_buf'], a['n_valid'], a['attention_scale'], **kwargs)
    expected = ref(t._decode_oracle, fp32_probabilities=fp32_probabilities)
    baseline = ref(t.decode32).to(dtype)
    out, _ = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')._fused_decode_step_logstate(**a)
    actual = out[:, 0].double()
    assert torch.isfinite(actual).all(), 'Unexpected nonfinite cancellation output'
    record_property('reference_mode', 'fp32-probabilities' if fp32_probabilities else 'full-fp64')
    record_property('max_error', (actual - expected).abs().max().item())
    record_property('baseline_max_error', (baseline.double() - expected).abs().max().item())
    try:
        precision_policy.assert_close(actual, expected, kind='forward', baseline=baseline.double())
    except AssertionError as error:
        # Preserve the full mathematical check as an executed diagnostic. Only
        # this documented baseline-rounding coincidence is non-blocking; kernel
        # errors, nonfinite outputs and all other precision failures still fail.
        if (not fp32_probabilities and branch == 'scan' and high == 129
                and low == 127 and precision_policy.name == 'baseline-budget'):
            pytest.xfail('Known FP32 exponential residual versus lucky FP32 baseline: ' + str(error))
        raise


@pytest.mark.parametrize('value', [1e30, 3e38])
@torch.inference_mode()
def test_equal_large_branch_means_remain_finite(value, precision_policy, monkeypatch, state_dtype):
    value = float(torch.tensor(value, dtype=state_dtype))
    shape = (1, 4, 17, 19)
    source = _capture_edge_inputs(shape, monkeypatch, state_dtype=state_dtype)

    def clone(x):
        if isinstance(x, LogArkState):
            return LogArkState(*(v.clone() for v in x))
        return x.clone() if isinstance(x, torch.Tensor) else x

    args = {k: clone(v) for k, v in source.items()}
    args['q_attn'].zero_()
    args['k_buf'].zero_()
    args['v_buf'].fill_(value)
    args['n_valid'].fill_(1)
    args['logf_cumsum'].zero_()
    args['logk_buf'].zero_()
    args['q_feature_log'].fill_(-torch.inf)
    args['q_feature_log'][..., 0] = 0
    args['k_feature_log'].fill_(-torch.inf)
    args['linear_route'].zero_()
    args['logf_linear'].zero_()
    args['initial_state'].mean.zero_()
    args['initial_state'].mean[:, :, 0, :] = value
    args['initial_state'].log_mass.fill_(-torch.inf)
    args['initial_state'].log_mass[:, :, 0] = 0

    # Both nonempty branches contain the same stored constant. Their weighted
    # mean is exactly that constant, even when adding raw numerators overflows.
    expected = args['v_buf'][:, 0, :1].expand(1, 4, 19).double()
    out, _ = importlib.import_module(
        'fla.ops.ark.log_state_recurrence.decode'
    )._fused_decode_step_logstate(**args)
    precision_policy.assert_close(
        out[:, 0].double(), expected, kind='forward', baseline=expected,
    )


@pytest.mark.parametrize('log_mass', [-80.0, -90.0, -100.0, -104.0, -106.0, -110.0])
@torch.inference_mode()
def test_branch_mass_underflow(precision_policy, monkeypatch, log_mass, state_dtype):
    t.check_branch_mass_underflow(precision_policy, monkeypatch, log_mass, state_dtype)


def test_cancellation_reference_modes_preserve_rounding_distinction():
    """CPU regression: a lucky rounded product must not erase the diagnostic."""
    state = LogArkState(torch.zeros(1, 1, 1, 1), torch.full((1, 1, 1), -torch.inf))
    args = (
        torch.full((1, 1, 1), -torch.inf), state, 1.0,
        torch.zeros(1, 1, 1), torch.zeros(1, 2, 1, 1),
        torch.tensor([129., -127.]).reshape(1, 2, 1, 1),
        torch.tensor([0, 1]).reshape(1, 2, 1), torch.ones(1, 1, dtype=torch.long),
        torch.zeros(1, 2, 1),
        torch.tensor([math.log(129 / 127), 0.]).reshape(1, 2, 1),
        torch.full((1, 1), 2), 1.0,
    )
    mathematical = t._decode_oracle(*args).item()
    represented = t._decode_oracle(*args, fp32_probabilities=True).item()
    p = torch.tensor(math.exp(-args[9][0, 0, 0].item()), dtype=torch.float32)
    assert (p * 129 - 127).item() == 0.0
    assert p.double().item() * 129 - 127 == -(2. ** -20)
    assert mathematical == pytest.approx(-3.8988965e-8, abs=1e-13)
    assert represented == pytest.approx(-4.8056245e-7, abs=1e-13)


@pytest.mark.parametrize('log_probability', [-69., -70., -80., -90., -100., -103., -104.])
@torch.inference_mode()
def test_retained_probability_exponent_bands(log_probability, precision_policy, monkeypatch, state_dtype):
    """A tiny retained probability times large BF16 V must survive band scaling."""
    args = _capture_edge_inputs((1, 4, 17, 19), monkeypatch, state_dtype=state_dtype)
    for name in ('q_attn', 'k_buf', 'v_buf'):
        args[name] = args[name].to(torch.bfloat16)
    args['q_attn'].zero_()
    args['k_buf'].zero_()
    args['v_buf'].zero_()
    args['v_buf'][:, 0].fill_(1e30)
    args['n_valid'].fill_(2)
    args['logf_cumsum'].zero_()
    args['logk_buf'].zero_()
    args['logk_buf'][:, 0].fill_(-log_probability)
    args['q_feature_log'].fill_(-torch.inf)
    args['k_feature_log'].fill_(-torch.inf)
    args['linear_route'].zero_()
    args['initial_state'].mean.zero_()
    args['initial_state'].log_mass.fill_(-torch.inf)
    def reference(fn):
        return fn(args['q_feature_log'][:, 0], args['initial_state'], args['linear_scale'],
                  args['q_attn'][:, 0], args['k_buf'], args['v_buf'], args['key_idx'],
                  args['q_pos_start'], args['logf_cumsum'], args['logk_buf'],
                  args['n_valid'], args['attention_scale'])
    expected = reference(t._decode_oracle)
    baseline = reference(t.decode32).to(torch.bfloat16)
    out, _ = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')._fused_decode_step_logstate(**args)
    precision_policy.assert_close(out[:, 0].double(), expected, kind='forward', baseline=baseline.double())


@pytest.mark.parametrize('branch', ['update', 'merge'])
@pytest.mark.parametrize('value', [1e30, 3e38])
@pytest.mark.parametrize('sign', [-1., 1.])
@torch.inference_mode()
def test_opposite_extreme_means(branch, value, sign, precision_policy, monkeypatch, state_dtype):
    value = float(torch.tensor(value, dtype=state_dtype))
    a = _capture_edge_inputs((1, 4, 17, 19), monkeypatch, state_dtype=state_dtype)
    a['q_attn'].zero_(); a['k_buf'].zero_(); a['v_buf'].fill_(-sign * value)
    a['n_valid'].fill_(1); a['logf_cumsum'].zero_(); a['logk_buf'].zero_()
    a['q_feature_log'].fill_(-torch.inf); a['q_feature_log'][..., 0] = 0
    a['k_feature_log'].fill_(-torch.inf); a['linear_route'].zero_()
    a['logf_linear'].zero_(); a['linear_scale'] = 1.
    a['initial_state'].mean.zero_(); a['initial_state'].mean[:, :, 0, :] = sign * value
    a['initial_state'].log_mass.fill_(-torch.inf); a['initial_state'].log_mass[:, :, 0] = 0
    if branch == 'update':
        a['n_valid'].zero_(); a['linear_route'].fill_(1)
        a['k_feature_log'][..., 0] = 0; a['v_linear'].fill_(-sign * value)
    out, state = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')._fused_decode_step_logstate(**a)
    expected = torch.zeros_like(out, dtype=torch.float64)
    precision_policy.assert_close(out.double(), expected, kind='forward', baseline=expected)
    if branch == 'update':
        precision_policy.assert_close(state.mean.double(), torch.zeros_like(state.mean, dtype=torch.float64), kind='state')


@pytest.mark.parametrize("merge", ["recurrent_update", "branch_readout"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("key_dim", [1, 17])
@torch.inference_mode()
def test_equal_mass_opposite_extreme_means_remain_finite(merge, sign, key_dim, state_dtype):
    """Both production merge sites must cancel ±3e38 exactly, in either order.

    The old a + 0.5 * (b - a) expression overflows at b - a. An FP64
    weighted-sum oracle avoids that intermediate; no relative tolerance can
    excuse an infinity or a residual when the expected result is zero.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    def full(shape, value, dtype=torch.float32):
        return torch.full(shape, value, device="cuda", dtype=dtype)

    heads, values = 5, 19  # Partial query/value tiles in the grouped kernel.
    magnitude = float(torch.tensor(3e38, dtype=state_dtype))
    mean = full((1, 1, key_dim, values), 0., state_dtype)
    mean[:, :, 0] = sign * magnitude
    log_mass = full((1, 1, key_dim), -torch.inf, state_dtype)
    log_mass[:, :, 0] = 0.
    q_log = full((1, 1, heads, key_dim), -torch.inf)
    q_log[..., 0] = 0.
    k_log = full((1, 1, 1, key_dim), -torch.inf)
    update = merge == "recurrent_update"
    if update:
        k_log[..., 0] = 0.
    opposite = full((1, 1, 1, values), -sign * magnitude)
    expected = (mean[:, :, :1].double() * 0.5 + opposite.double() * 0.5)
    assert torch.equal(expected, torch.zeros_like(expected))

    output, state = fused_decode_step_logstate(
        q_feature_log=q_log,
        k_feature_log=k_log,
        v_linear=opposite,
        linear_route=full((1, 1, 1, 1), update, torch.bool),
        logf_linear=full((1, 1, 1), 0.),
        q_attn=full((1, 1, heads, key_dim), 0.),
        k_buf=full((1, 1, 1, key_dim), 0.),
        v_buf=opposite,
        key_idx=full((1, 1, 1), 0, torch.int64),
        q_pos_start=full((1, heads), 0, torch.int32),
        logf_cumsum=full((1, 1, heads), 0.),
        logk_buf=full((1, 1, 1), 0.),
        n_valid=full((1, 1), 0 if update else 1, torch.int32),
        attention_scale=1.,
        linear_scale=1.,
        initial_state=LogArkState(mean, log_mass),
        final_state_buffers=LogArkState(
            torch.full_like(mean, torch.nan), torch.full_like(log_mass, torch.nan)
        ),
    )
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.double(), expected.expand_as(output), rtol=0, atol=0)
    assert torch.isfinite(state.mean).all()
    torch.testing.assert_close(
        state.mean, torch.zeros_like(mean) if update else mean, rtol=0, atol=0
    )


CASES = [(ratio, exponent, -8.) for ratio in (3., 7., 11., 31., 127.)
         for exponent in (0, 40, 80)]


CASES += [(2.**exponent, 0, -100.) for exponent in (99, 100, 101, 120, 125, 126, 127)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('ratio,value_exponent,log_offset', CASES)
@torch.inference_mode()
def test_grouped_pv_cancellation_and_exponent_range(ratio, value_exponent, log_offset, precision_policy, state_dtype):
    mod = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')
    a = inplace_inputs(torch.bfloat16, 16, 257, shape=(1, 1, 1, 1, 16, 520), state_dtype=state_dtype)
    a['q_attn'].zero_()
    a['k_buf'].zero_()
    a['q_feature_log'].fill_(-torch.inf)
    a['k_feature_log'].fill_(-torch.inf)
    a['initial_state'].mean.zero_()
    a['initial_state'].log_mass.fill_(-torch.inf)
    a['linear_route'].zero_()
    a['v_buf'].zero_()
    a['logf_cumsum'].fill_(log_offset)
    a['logk_buf'].fill_(log_offset)
    a['v_buf'][:, 0].fill_(-ratio)
    a['v_buf'][:, 1].fill_(1.)
    a['v_buf'][:, 2].fill_(1.e-4 if log_offset == -8. else 1.e-3)
    stored_ratio = -float(a['v_buf'][0, 0, 0, 0])
    a['logk_buf'][:, 0].fill_(log_offset + math.log(stored_ratio))
    a['v_buf'].mul_(2.**value_exponent)

    def reference(dtype):
        # QK is zero and recurrent mass absent: independent weighted attention.
        logits = a['logf_cumsum'][0, -1, 0].to(dtype) - a['logk_buf'][0, :257, 0].to(dtype)
        weights = (logits - logits.max()).exp()
        values = a['v_buf'][0, :257, 0].to(dtype)
        return (weights[:, None] * values).sum(0) / weights.sum()

    expected = reference(torch.float64)
    baseline = reference(torch.float32).to(torch.bfloat16).double()
    for _ in range(2):
        out, _ = mod.fused_decode_step_logstate(**a)
        precision_policy.assert_close(
            out[0, 0, 0].double(), expected, kind='forward', baseline=baseline)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay_out, _ = mod.fused_decode_step_logstate(**a)
    graph.replay()
    graph.replay()
    precision_policy.assert_close(
        replay_out[0, 0, 0].double(), expected, kind='forward', baseline=baseline)
