"""GLA requests only layouts its live projection consumers require."""
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from fla.layers.gla import GatedLinearAttention


@pytest.mark.parametrize("tokens", [1, 17, 128])
@torch.inference_mode()
def test_gla_packed_rows_reach_native_gate_without_materialization(tokens):
    model = GatedLinearAttention(
        hidden_size=64, num_heads=4, num_kv_heads=2, layer_idx=0,
        use_short_conv=False, gate_low_rank_dim=8,
    ).cuda().bfloat16().eval()
    projected, operands = [], []
    handle = model.input_proj.register_forward_hook(
        lambda module, args, result: projected.append(result),
    )

    class GateOperands(TorchDispatchMode):
        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            if function is torch.ops.aten.addmm.default and args[1].shape[-1] == 8:
                operands.append(args[1])
            return function(*args, **(kwargs or {}))

    try:
        with GateOperands():
            result = model(torch.randn(2, tokens, 64, device="cuda", dtype=torch.bfloat16))[0]
    finally:
        handle.remove()
    assert torch.isfinite(result).all()
    assert len(projected) == 1
    q, down = projected[0]["q_proj"], projected[0]["gk_down"]
    assert not q.is_contiguous() and not down.is_contiguous()
    assert q.untyped_storage().data_ptr() == down.untyped_storage().data_ptr()
    assert len(operands) == 1
    assert operands[0].shape == (2 * tokens, 8)
    assert operands[0].data_ptr() == down.data_ptr()
    assert operands[0].untyped_storage().data_ptr() == down.untyped_storage().data_ptr()


@pytest.mark.parametrize("observable", ["child_hook", "owner_hook", "parametrization"])
@pytest.mark.parametrize("use_short_conv", [False, True])
@torch.inference_mode()
def test_gla_preserves_observable_native_gate_layout(observable, use_short_conv):
    model = GatedLinearAttention(
        hidden_size=64, num_heads=4, num_kv_heads=2, layer_idx=0,
        use_short_conv=use_short_conv, gate_low_rank_dim=8,
    ).cuda().bfloat16().eval()
    observed, calls = [], []
    producer = model.input_proj.register_forward_hook(
        lambda module, args, result: observed.append(result),
    )
    consumer = None
    if observable == "parametrization":
        torch.nn.utils.parametrize.register_parametrization(
            model.gk_proj.output, "weight", torch.nn.Identity(),
        )
    else:
        module = model.gk_proj.output if observable == "child_hook" else model.gk_proj
        consumer = module.register_forward_pre_hook(
            lambda module, args: calls.append(args[0]),
        )
    try:
        model(torch.randn(2, 17, 64, device="cuda", dtype=torch.bfloat16))
    finally:
        producer.remove()
        if consumer is not None:
            consumer.remove()
    assert len(observed) == 1
    assert observed[0]["gk_down"].is_contiguous()
    assert not observed[0]["q_proj"].is_contiguous()
    if observable != "parametrization":
        assert len(calls) == 1 and calls[0] is observed[0]["gk_down"]
