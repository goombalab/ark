"""One DEBUG_MODE switch controls diagnostics, never numerical computation."""
import pytest
import torch

from fla.debug_utils import assert_finite, debug_enabled


def test_only_debug_mode_enables_diagnostics(monkeypatch):
    monkeypatch.delenv("DEBUG_MODE", raising=False)
    monkeypatch.setenv("ENABLE_FINITE_CHECKS", "1")
    monkeypatch.setenv("ARK_VALIDATE_BLEND", "1")
    bad = torch.tensor([float("nan")])
    assert not debug_enabled()
    assert_finite("test", "bad", bad)
    monkeypatch.setenv("DEBUG_MODE", "1")
    assert debug_enabled()
    with pytest.raises(AssertionError, match="has nan"):
        assert_finite("test", "bad", bad)
    monkeypatch.setenv("DEBUG_MODE", "0")
    assert not debug_enabled()


def test_cache_content_checks_are_debug_only(monkeypatch):
    from fla.models.ark import ark_cache
    from fla.ops.ark.state import LogArkState

    state = ark_cache.StaticArkLayerState(1, 8, 1, 1, 3, 4, "cpu", torch.float32)
    invalid = LogArkState(torch.ones(1, 1, 3, 4), torch.full((1, 1, 3), -torch.inf))
    monkeypatch.setenv("DEBUG_MODE", "1")
    with pytest.raises(ValueError, match="canonical"):
        state.initialize_recurrent_state(invalid)
    monkeypatch.setenv("DEBUG_MODE", "0")
    def forbidden(*args, **kwargs):
        raise AssertionError("content validation ran with debug off")
    monkeypatch.setattr(ark_cache.cache_update, "log_state_is_canonical", forbidden)
    state.initialize_recurrent_state(invalid)
    with pytest.raises(ValueError, match="shape"):
        state.initialize_recurrent_state(LogArkState(invalid.mean[..., 0], invalid.log_mass))


def inputs(dtype, length=65):
    torch.manual_seed(31)
    b, hs, hq, d, v = 1, 2, 4, 17, 19
    args = [torch.randn(b, length, hq, d, device="cuda"),
            torch.randn(b, length, hs, d, device="cuda"),
            torch.randn(b, length, hs, v, device="cuda", dtype=dtype),
            -torch.rand(b, length, hs, device="cuda"),
            torch.ones(b, length, hs, device="cuda", dtype=torch.bool),
            torch.randn(b, length, hq, v, device="cuda", dtype=dtype),
            torch.zeros(b, length, hq, device="cuda")]
    args[3][:, 31] = -torch.inf
    return args


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_debug_on_off_outputs_states_and_gradients(monkeypatch, dtype):
    from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill

    args = inputs(dtype)
    results = []
    for mode in ["1", "0", "1"]:
        monkeypatch.setenv("DEBUG_MODE", mode)
        tensors = [a.detach().clone().requires_grad_(i != 4) for i, a in enumerate(args)]
        out, state = normalized_ark_log_feature_prefill(
            *tensors, scale=17**-.5, output_final_state=True)
        leaves = [a for i, a in enumerate(tensors) if i != 4]
        grads = torch.autograd.grad(out.float().sum() + state.mean.sum() + state.log_mass.sum(), leaves)
        with torch.inference_mode():
            infer, infer_state = normalized_ark_log_feature_prefill(
                *args, scale=17**-.5, output_final_state=True)
        results.append((out, *state, *grads, infer, *infer_state))
    for result in results[1:]:
        for expected, actual in zip(results[0], result):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_debug_off_allocates_no_validation_flags(monkeypatch):
    from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill
    from fla.ops.ark.log_state_recurrence import validation

    args = inputs(torch.bfloat16, length=64)
    monkeypatch.setenv("DEBUG_MODE", "0")
    def forbidden(*args, **kwargs):
        raise AssertionError("validation flag allocation/assertion with debug off")
    monkeypatch.setattr(torch, "ones", forbidden)
    monkeypatch.setattr(torch, "_assert_async", forbidden)
    assert validation._validate_log_feature_inputs(*args[:5], synchronous=True) is None
    with torch.inference_mode():
        out, state = normalized_ark_log_feature_prefill(
            *args, scale=17**-.5, output_final_state=True)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all() and torch.isfinite(state.mean).all()


@pytest.mark.parametrize('feature', ['relu', 'exp'])
@pytest.mark.parametrize('debug', ['0', '1'])
def test_aux_dispatch_is_independent_of_debug(monkeypatch, feature, debug):
    from fla.ops.ark.auxiliary import alignment_budget as aux
    from fla.ops.ark.auxiliary import positive_feature_log_dot as positive

    monkeypatch.setenv('DEBUG_MODE', debug)
    # Observe dispatch without launching GPU work.
    calls = []
    def fake_kernel(*args):
        calls.append(args)
        return torch.ones(1), None, None, None, None, torch.ones(1)
    monkeypatch.setattr(torch.ops.ark, 'fused_aux_v2_fwd', fake_kernel)
    monkeypatch.setattr(torch.ops.ark, 'fused_aux_log_v2_fwd', fake_kernel)
    monkeypatch.setattr(positive, 'log_positive_feature_dot_from_preactivations',
                        lambda *args: torch.zeros(1, 1, 1, 1))
    q = torch.ones(1, 2, 1, 4)
    log = torch.zeros(1, 2, 1)
    logits = torch.zeros_like(log)
    idx = torch.zeros(1, 1, dtype=torch.long)
    args = (q, q, q, q, log, idx, 1.0, 0.5)
    if feature == 'relu':
        aux.materialized_feature_alignment_and_budget(*args, router_logits=logits)
    else:
        aux.log_feature_alignment_and_budget_from_preactivations(*args, feature, router_logits=logits)
    assert len(calls) == 1
