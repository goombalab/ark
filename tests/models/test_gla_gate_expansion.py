"""GQA gate expansion stays a view until the shared decay writes its output."""
import copy

import pytest
import torch
from einops import repeat

import fla.layers.gla as gla_module
from fla.layers.gla import GatedLinearAttention
from fla.ops.utils.decay import scaled_log_sigmoid
from tests.ark_execution_modes import MODES, TrainingExecution, check_result
from tests.models.test_shared_linear_layers import reference_forward


class _GateBoundaryObserved(Exception):
    pass


@pytest.mark.parametrize("kv_heads,tokens,training", [
    (2, 17, True), (2, 65, False), (2, 1, True), (2, 1, False), (4, 17, False),
])
def test_layer_defers_only_prefill_gqa_gate_materialization(monkeypatch, kv_heads, tokens, training):
    # Stop at the real consumer boundary so this storage regression also runs
    # without a GPU. The separate tests below execute the original decay.
    model = GatedLinearAttention(
        hidden_size=64, num_heads=4, num_kv_heads=kv_heads, layer_idx=0,
        use_short_conv=False, gate_low_rank_dim=8,
    ).bfloat16().train(training)
    compact = []
    handle = model.gk_proj.register_forward_hook(
        lambda module, args, result: compact.append(result["output"]),
    )

    def observe(value, div, **kwargs):
        assert len(compact) == 1
        original = compact[0]
        groups = 4 // kv_heads
        if groups > 1 and tokens > 1:
            assert value.shape == (2, tokens, kv_heads, groups, model.head_k_dim)
            assert value.stride(-2) == 0
            assert value.untyped_storage()._cdata == original.untyped_storage()._cdata
            assert value.storage_offset() == original.storage_offset()
        else:
            assert value.shape == (2, tokens, 4, model.head_k_dim)
            assert value.is_contiguous()
            assert (value.untyped_storage()._cdata == original.untyped_storage()._cdata) == (groups == 1)
        assert kwargs["is_decode"] == (tokens == 1 and not training)
        assert kwargs["storage_rounding"] is True
        raise _GateBoundaryObserved

    monkeypatch.setattr(gla_module, "scaled_log_sigmoid", observe)
    try:
        with pytest.raises(_GateBoundaryObserved), torch.no_grad():
            model(torch.randn(2, tokens, 64, dtype=torch.bfloat16))
    finally:
        handle.remove()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_layer_passes_dense_four_dimensional_decay_view_to_chunk(monkeypatch):
    model = GatedLinearAttention(
        hidden_size=64, num_heads=4, num_kv_heads=2, layer_idx=0,
        use_short_conv=False, gate_low_rank_dim=8, mode="chunk",
    ).cuda().bfloat16().eval()
    decay_outputs, consumed = [], []
    original_decay, original_chunk = gla_module.scaled_log_sigmoid, gla_module.chunk_gla

    def observe_decay(value, *args, **kwargs):
        result = original_decay(value, *args, **kwargs)
        assert value.ndim == result.ndim == 5
        assert result.is_contiguous()
        assert result.untyped_storage()._cdata != value.untyped_storage()._cdata
        decay_outputs.append(result)
        return result

    def observe_chunk(*args, **kwargs):
        consumed.append(kwargs["g"])
        return original_chunk(*args, **kwargs)

    monkeypatch.setattr(gla_module, "scaled_log_sigmoid", observe_decay)
    monkeypatch.setattr(gla_module, "chunk_gla", observe_chunk)
    result = model(torch.randn(2, 65, 64, device="cuda", dtype=torch.bfloat16))[0]
    assert result.shape == (2, 65, 64)
    assert torch.isfinite(result).all()
    assert len(decay_outputs) == len(consumed) == 1
    assert consumed[0].shape == (2, 65, 4, model.head_k_dim)
    assert consumed[0].is_contiguous()
    assert consumed[0].data_ptr() == decay_outputs[0].data_ptr()
    assert consumed[0].untyped_storage()._cdata == decay_outputs[0].untyped_storage()._cdata


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("clamp", [None, -0.125])
@pytest.mark.parametrize("extremes", [False, True])
def test_expanded_decay_preserves_dense_and_native_reduced_gradients(dtype, clamp, extremes):
    # Five groups exercise cancellation before the unchanged native
    # ExpandBackward sum; a partial tile exercises masked reads and writes.
    if extremes:
        limit = torch.finfo(dtype)
        values = [-limit.max, -100., -1., -0., 0., 1., 90., limit.max,
                  -torch.inf, torch.inf, torch.nan, limit.tiny, -limit.tiny]
    else:
        values = [-3., -1., -0.5, 0., 0.5, 1., 3.]
    pattern = torch.tensor(values, device="cuda", dtype=dtype)
    data = pattern[torch.arange(2 * 3 * 6, device="cuda") % pattern.numel()].reshape(2, 3, 6)
    old_source = data.clone().requires_grad_()
    new_source = data.clone().requires_grad_()
    old = repeat(old_source, "b t (h d) -> b t (h g) d", d=3, g=5)
    expanded = repeat(new_source, "b t (h d) -> b t h g d", d=3, g=5)
    before = scaled_log_sigmoid(old, 4., storage_rounding=True, clamp_min=clamp)
    after = scaled_log_sigmoid(expanded, 4., storage_rounding=True, clamp_min=clamp)
    upstream = data.new_tensor([1000., 1., -1000., 0., 0.5]).view(1, 1, 1, 5, 1)
    upstream = upstream.expand_as(expanded).contiguous()
    old_dense, old_compact = torch.autograd.grad(before, (old, old_source), upstream.reshape_as(old))
    new_dense, new_compact = torch.autograd.grad(after, (expanded, new_source), upstream)
    assert after.is_contiguous() and new_dense.is_contiguous()
    assert old_dense.dtype == new_dense.dtype == old_compact.dtype == new_compact.dtype == dtype
    integer = torch.int16 if dtype == torch.bfloat16 else torch.int32
    for actual, expected in ((after.reshape_as(before), before),
                             (new_dense.reshape_as(old_dense), old_dense),
                             (new_compact, old_compact)):
        # Compare bits, including signed zero and nonfinite representations.
        assert torch.equal(actual.view(integer), expected.view(integer))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", MODES)
def test_layer_expanded_gate_training_modes_replay(mode, monkeypatch, precision_policy):
    torch.manual_seed(1907)
    model = GatedLinearAttention(
        hidden_size=64, num_heads=4, num_kv_heads=2, layer_idx=0,
        use_short_conv=False, gate_low_rank_dim=8,
    ).cuda().train()
    baseline = copy.deepcopy(model)
    reference = copy.deepcopy(model).double()
    x = torch.randn(2, 17, 64, device="cuda", requires_grad=True)
    xb = x.detach().clone().requires_grad_()
    run = TrainingExecution(lambda value: (model(value)[0],), (x,), tuple(model.parameters()), mode)
    original_decay = gla_module.scaled_log_sigmoid

    def materialized_decay(value, *args, **kwargs):
        # Recreate only the old materialization boundary, using the same decay
        # owner and native autograd. No Layer forward or arithmetic is copied.
        if value.ndim == 5:
            kv, groups = value.shape[-3:-1]
            return original_decay(value.flatten(-3, -2), *args, **kwargs).unflatten(-2, (kv, groups))
        return original_decay(value, *args, **kwargs)

    # Preserve exact before/after layout parity within each execution mode.
    # Eager versus compiled native projections already have different rounding;
    # independent numerical acceptance below uses the existing FP64 oracle.
    with monkeypatch.context() as context:
        context.setattr(gla_module, "scaled_log_sigmoid", materialized_decay)
        ordinary = TrainingExecution(
            lambda value: (baseline(value)[0],), (xb,), tuple(baseline.parameters()), mode,
        )
    eager = TrainingExecution(lambda value: (baseline(value)[0],), (xb,), tuple(baseline.parameters()), "eager")
    for change in (0.01, -0.02):
        with torch.no_grad():
            x.add_(change)
            xb.copy_(x)
            for parameter in model.parameters():
                parameter.add_(change)
        baseline.load_state_dict(model.state_dict())
        reference.load_state_dict(model.state_dict())
        xr = x.detach().double().requires_grad_()
        target = reference_forward(reference, xr, "gla")
        target_gradients = torch.autograd.grad(
            target, (xr, *reference.parameters()), torch.ones_like(target), allow_unused=True,
        )
        with monkeypatch.context() as context:
            context.setattr(gla_module, "scaled_log_sigmoid", materialized_decay)
            expected = ordinary.run()
            low_precision = eager.run()
        actual = run.run()
        check_result(actual, expected, precision_policy)
        for category, candidates, bases, targets in zip(
            ("forward", "backward"), actual, low_precision, ((target,), target_gradients),
        ):
            for candidate, base, oracle in zip(candidates, bases, targets):
                assert (candidate is None) == (oracle is None)
                if candidate is not None:
                    precision_policy.assert_close(candidate.double(), oracle, baseline=base.double(), kind=category)
        assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
        assert all(gradient is None or gradient.dtype == torch.float32 for gradient in actual[1])
