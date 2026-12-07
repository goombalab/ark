"""In-place GDN decode retains the original arithmetic and graph-safe state."""
import pytest
import torch

from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as decode


@pytest.mark.parametrize('shape', [(1, 16, 16, 64, 64), (8, 20, 20, 128, 128), (2, 2, 4, 17, 19), (1, 1, 1, 1, 1)])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('normalize', [False, True])
@torch.inference_mode()
def test_inplace_repeated_graph(shape, dtype, normalize, precision_policy):
    b, h, hv, k, v = shape
    torch.manual_seed(42)
    q = (torch.randn(b, 1, h, k * 2, device='cuda', dtype=dtype) * .1)[..., ::2]
    key = torch.randn_like(q) * .1
    value = torch.randn(b, 1, hv, v, device='cuda', dtype=dtype) * .1
    gate = torch.full((b, 1, hv), -.1, device='cuda')
    gate[..., 0] = -torch.inf
    gk = torch.full((b, 1, hv, k), -.05, device='cuda')
    gv = torch.full((b, 1, hv, v), -.02, device='cuda')
    beta = torch.rand(b, 1, hv, v, device='cuda', dtype=dtype)
    beta[..., 0] = 0
    if v > 1:
        beta[..., 1] = 1
    original = torch.randn(b, hv, k, v, device='cuda') * .1
    state = original.clone()
    args = dict(q=q, k=key, v=value, g=gate, gk=gk, gv=gv, beta=beta,
                output_final_state=True, use_qk_l2norm_in_kernel=normalize)
    actual, same = decode(**args, initial_state=state, inplace_state=True)
    expected, updated = decode(**args, initial_state=original)
    qr, kr = q[:, 0].double(), key[:, 0].double()
    if normalize:
        qr = qr / (qr.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        kr = kr / (kr.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    qr, kr = (x.repeat_interleave(hv // h, dim=1) for x in (qr, kr))
    hr = original.double() * gate[:, 0].double().exp()[..., None, None]
    hr = hr * gk[:, 0].double().exp()[..., None] * gv[:, 0].double().exp()[..., None, :]
    residual = (value[:, 0].double() - (hr * kr[..., None]).sum(-2)) * beta[:, 0].double()
    hr = hr + kr[..., None] * residual[..., None, :]
    oracle = (hr * (qr * k**-.5)[..., None]).sum(-2)
    precision_policy.assert_close(actual[:, 0].double(), oracle, kind='forward', baseline=expected[:, 0].double())
    assert same is state
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(state, updated, atol=0, rtol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        decode(**args, initial_state=state, inplace_state=True)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out, same = decode(**args, initial_state=state, inplace_state=True)
    state.copy_(original)
    ref = original.clone()
    for _ in range(12):
        expected, ref = decode(**args, initial_state=ref)
        graph.replay()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        torch.testing.assert_close(state, ref, atol=0, rtol=0)


@pytest.mark.parametrize('beta_mode', ['default', 'headwise'])
@torch.inference_mode()
def test_headwise_beta_and_grouped_heads(beta_mode):
    q = torch.ones(2, 1, 2, 4, device='cuda') * .1
    v = torch.ones(2, 1, 4, 5, device='cuda')
    state = torch.zeros(2, 4, 4, 5, device='cuda')
    beta = torch.ones(2, 1, 4, device='cuda')
    args = dict(q=q, k=q, v=v, output_final_state=True)
    ref, ht = decode(**args, beta=beta, initial_state=state.clone())
    out, same = decode(**args, beta=beta if beta_mode == 'headwise' else None,
                       initial_state=state, inplace_state=True)
    assert same is state
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    torch.testing.assert_close(state, ht, atol=0, rtol=0)


def test_inplace_rejects_autograd():
    q = torch.zeros(1, 1, 1, 1)
    with pytest.raises(ValueError, match='disabled autograd'):
        decode(q, q, q, inplace_state=True)


@pytest.mark.parametrize('invalid', ['shape', 'dtype', 'layout', 'alias', 'sequence', 'final_state', 'beta', 'gate', 'heads', 'varlen'])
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
    elif invalid == 'final_state':
        args['output_final_state'] = False
    elif invalid == 'beta':
        args['beta'] = q[:, :, :1]
    elif invalid == 'gate':
        args['g'] = q
    elif invalid == 'heads':
        args['v'] = torch.ones(1, 1, 3, 4, device='cuda')
    else:
        args['cu_seqlens'] = torch.tensor([0, 1], device='cuda')
    with pytest.raises(ValueError):
        decode(**args)
    assert torch.count_nonzero(state) == 0


@pytest.mark.parametrize('poison', [float('nan'), float('inf')])
@pytest.mark.parametrize('inplace', [False, True])
@torch.inference_mode()
def test_partial_gate_padding_is_not_consumed(poison, inplace, precision_policy):
    # Contiguous logical views keep poisoned backing storage directly after the
    # final head. Padded gate lanes must not poison the K reduction via 0 * NaN.
    q = torch.full((1, 1, 1, 17), .1, device='cuda', dtype=torch.float16)
    value = torch.full((1, 1, 1, 19), .2, device='cuda', dtype=torch.float16)
    original = torch.full((1, 1, 17, 19), .05, device='cuda')
    beta = torch.full((1, 1, 1), .25, device='cuda', dtype=torch.float16)

    def gate(width, fill, padding):
        backing = torch.full((64,), padding, device='cuda')
        logical = backing[:width].view(1, 1, 1, width)
        logical.fill_(fill)
        return logical

    args = dict(q=q, k=q, v=value, beta=beta, output_final_state=True,
                use_qk_l2norm_in_kernel=True)
    baseline, reference_state = decode(
        **args, initial_state=original.clone(),
        gk=gate(17, -.05, 0.), gv=gate(19, -.02, 0.))
    actual, state = decode(
        **args, initial_state=original.clone(), inplace_state=inplace,
        gk=gate(17, -.05, poison), gv=gate(19, -.02, poison))
    key = q[:, 0].double()
    key = key / (key.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    expected_state = original.double() * torch.tensor(-.05, device='cuda').double().exp()
    expected_state *= torch.tensor(-.02, device='cuda').double().exp()
    residual = (value[:, 0].double() - (expected_state * key[..., None]).sum(-2)) * beta[:, 0].double()[..., None]
    expected_state += key[..., None] * residual[..., None, :]
    expected = (expected_state * (key * 17**-.5)[..., None]).sum(-2)
    precision_policy.assert_close(actual[:, 0].double(), expected, kind='forward',
                                  baseline=baseline[:, 0].double())
    precision_policy.assert_close(state.double(), expected_state, kind='state')
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    torch.testing.assert_close(state, reference_state, rtol=0, atol=0)
