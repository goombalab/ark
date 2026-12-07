"""Chunk-state addresses must remain valid beyond signed 32-bit element offsets."""
import pytest
import torch

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('varlen', [False, True])
@pytest.mark.parametrize('backward', [False, True])
@torch.inference_mode()
def test_chunk_state_crosses_int32_boundary(varlen, backward):
    # Four chunks per sequence keep the launch grid within CUDA limits while the chunk-state
    # allocation crosses the same element-offset boundary as 2B large prefills.
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip('Large-address regression requires 10 GiB free GPU memory')
    sequences, length, width = 2**15 + 1, 193, 128
    shape = (1, sequences * length, 1, width) if varlen else (sequences, length, 1, width)
    zero = torch.zeros(shape, device='cuda', dtype=torch.bfloat16)
    one = torch.ones_like(zero)
    cu_seqlens = torch.arange(sequences + 1, device='cuda', dtype=torch.int32) * length if varlen else None
    if backward:
        state, initial_gradient, values = chunk_gated_delta_rule_bwd_dhu(
            q=zero, k=zero, w=zero, g=None, h0=None, dht=None,
            do=one, dv=one, scale=width**-.5, cu_seqlens=cu_seqlens,
        )
        assert initial_gradient is None
    else:
        state, values, final_state = chunk_gated_delta_rule_fwd_h(
            k=zero, w=zero, u=one, output_final_state=False, cu_seqlens=cu_seqlens,
        )
        assert final_state is None
    assert state.numel() > 2**31
    # k/w/q are zero: every stored state is exactly zero, and values unchanged.
    for tile in state.reshape(-1).split(2**24):
        assert torch.count_nonzero(tile).item() == 0
    assert torch.equal(values, one)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('varlen', [False, True])
@torch.inference_mode()
def test_gdn_token_buffers_cross_int32_boundary(varlen):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 18 * 2**30:
        pytest.skip('Large token-address regression requires 18 GiB free GPU memory')
    # Small value width keeps memory practical while Q/K/W offsets cross 2**31.
    # Four heads keep both batch*heads and total varlen chunks below grid-y limits.
    sequences, length, heads, width = 8192, 257, 4, 256
    shape = (1, sequences * length, heads) if varlen else (sequences, length, heads)
    zero = torch.zeros((*shape, width), device='cuda', dtype=torch.bfloat16)
    assert zero.numel() > 2**31
    value = torch.ones((*shape, 1), device='cuda', dtype=torch.bfloat16)
    beta = torch.zeros(shape, device='cuda', dtype=torch.bfloat16)
    gate = torch.zeros(shape, device='cuda', dtype=torch.float32)
    cu_seqlens = torch.arange(sequences + 1, device='cuda', dtype=torch.int32) * length if varlen else None
    output, state = chunk_gated_delta_rule(
        q=zero, k=zero, v=value, g=gate, beta=beta,
        output_final_state=True, cu_seqlens=cu_seqlens,
    )
    assert torch.count_nonzero(output).item() == 0
    assert torch.count_nonzero(state).item() == 0
