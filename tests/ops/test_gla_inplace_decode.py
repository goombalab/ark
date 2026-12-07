"""In-place GLA decode must match the existing operation and retain graph state."""
import pytest
import torch

from fla.ops.gla import fused_recurrent_gla


@pytest.mark.parametrize('shape', [(1, 16, 64, 64), (8, 20, 128, 128), (2, 3, 17, 19)])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_inplace_state_repeated_graph(shape, dtype, precision_policy):
    b, h, k, v = shape
    torch.manual_seed(42)
    q = torch.randn(b, 1, h, k * 2, device='cuda', dtype=dtype)[..., ::2]
    key = torch.randn_like(q) * .1
    value = torch.randn(b, 1, h, v, device='cuda', dtype=dtype) * .1
    gate = torch.full_like(q, -.1)
    gate[..., 0] = -torch.inf
    original = torch.randn(b, h, k, v, device='cuda', dtype=torch.float32) * .1
    state = original.clone()
    args = dict(q=q, k=key, v=value, gk=gate, output_final_state=True)
    # First invocation includes cold autotuning: it must not consume extra steps.
    actual, same = fused_recurrent_gla(**args, initial_state=state, inplace_state=True)
    expected, updated = fused_recurrent_gla(**args, initial_state=original)
    oracle_state = (
        original.double() * gate[:, 0].double().exp()[..., None]
        + key[:, 0].double()[..., None] * value[:, 0].double()[..., None, :]
    )
    oracle = (oracle_state * (q[:, 0].double() * k ** -.5)[..., None]).sum(-2)
    precision_policy.assert_close(
        actual[:, 0].double(), oracle, kind='forward', baseline=expected[:, 0].double(),
    )
    assert same is state
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(state, updated, atol=0, rtol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused_recurrent_gla(**args, initial_state=state, inplace_state=True)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out, same = fused_recurrent_gla(**args, initial_state=state, inplace_state=True)
    state.copy_(original)
    ref = original.clone()
    for _ in range(12):
        expected, ref = fused_recurrent_gla(**args, initial_state=ref)
        graph.replay()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        torch.testing.assert_close(state, ref, atol=0, rtol=0)


def test_inplace_rejects_autograd():
    q = torch.zeros(1, 1, 1, 1)
    with pytest.raises(ValueError, match='disabled autograd'):
        fused_recurrent_gla(q, q, q, inplace_state=True)


@pytest.mark.parametrize('invalid', ['shape', 'dtype', 'layout', 'alias', 'sequence', 'final_state'])
@torch.inference_mode()
def test_inplace_structural_guards(invalid):
    q = torch.ones(1, 1, 2, 4, device='cuda')
    state = torch.zeros(1, 2, 4, 4, device='cuda')
    args = dict(q=q, k=q, v=q, initial_state=state, output_final_state=True, inplace_state=True)
    if invalid == 'shape':
        args['initial_state'] = state[:, :1]
    elif invalid == 'dtype':
        args['initial_state'] = state.bfloat16()
    elif invalid == 'layout':
        args['initial_state'] = state.transpose(-1, -2)
    elif invalid == 'alias':
        args['q'] = state[..., 0].unsqueeze(1)
    elif invalid == 'sequence':
        args.update(q=q.expand(1, 2, 2, 4), k=q.expand(1, 2, 2, 4), v=q.expand(1, 2, 2, 4))
    else:
        args['output_final_state'] = False
    with pytest.raises(ValueError):
        fused_recurrent_gla(**args)
    assert torch.count_nonzero(state) == 0
