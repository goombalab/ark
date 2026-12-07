"""Packed GLA projections preserve native gate bias cancellation."""
import pytest
import torch

from fla.layers.gla import GatedLinearAttention


@pytest.mark.parametrize("tokens", [1, 17, 128])
@torch.inference_mode()
def test_packed_gate_adds_bias_before_bf16_rounding(tokens):
    model = GatedLinearAttention(
        hidden_size=64, num_heads=4, num_kv_heads=2, layer_idx=0,
        use_short_conv=False, gate_low_rank_dim=8,
    ).cuda().bfloat16().eval()
    down = model.input_proj.gk_down
    up = model.gk_proj.output
    down.weight.zero_()
    down.weight[:2, 0] = 1
    up.weight.zero_()
    up.weight[:, 0] = 1000
    up.weight[:, 1] = 1
    up.bias.fill_(-1000)
    x = torch.zeros(2, tokens, 64, device="cuda", dtype=torch.bfloat16)
    x[..., 0] = 1
    outputs = []
    handle = up.register_forward_hook(lambda module, args, result: outputs.append(result))
    try:
        model(x)
    finally:
        handle.remove()
    # The exact dot product is 1001. Rounding before bias addition loses the
    # unit residual; native contiguous addmm keeps it in the FP32 accumulator.
    assert len(outputs) == 1
    assert torch.equal(outputs[0], torch.ones_like(outputs[0]))
