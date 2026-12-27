"""Packed attention metadata."""

import pytest
import torch
from tests.ops.packed_attention_reference import bounded_attention_reference
from fla.ops.ark.packed_forgetting_attention import packed_causal_attention
from fla.utils import device


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('width', [4, 16])
@pytest.mark.parametrize('supplied_counts', [False, True])
def test_decode_keeps_packed_decay_metadata(dtype, width, supplied_counts, precision_policy):
    q=torch.zeros(1,1,2,width,device='cuda',dtype=dtype)
    k=torch.zeros(1,2,1,width,device='cuda',dtype=dtype)
    v=torch.arange(6,device='cuda',dtype=dtype).reshape(1,2,1,3)
    indices=torch.arange(2,device='cuda',dtype=torch.int32).reshape(1,2,1)
    counts=torch.full((1,1),2,device='cuda',dtype=torch.int32)
    decay=torch.zeros(1,2,1,device='cuda')
    packed=torch.full((1,2,1),1000.,device='cuda')
    with torch.inference_mode():
        output, mass=packed_causal_attention(q,k,v,key_idx=indices,
            q_pos_start=torch.ones(1,device='cuda',dtype=torch.int32),
            n_valid=counts,logf_cumsum=decay,packed_log_cum=packed,
            causal_counts=counts[:,None] if supplied_counts else None)
    expected = v.float().mean(1, keepdim=True).to(dtype).expand(1, 1, 2, 3)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    precision_policy.assert_close(mass, torch.full_like(mass, -1000. + torch.log(torch.tensor(2.)).item()), kind="log")
    torch.testing.assert_close(mass,torch.full_like(mass,-1000.+torch.log(torch.tensor(2.)).item()))


def test_small_decode_attention_backward(precision_policy):
    torch.manual_seed(39)
    q=torch.randn(1,1,2,4,device='cuda',requires_grad=True)
    k=torch.randn(1,2,1,4,device='cuda',requires_grad=True)
    v=torch.randn(1,2,1,3,device='cuda',requires_grad=True)
    indices=torch.arange(2,device='cuda',dtype=torch.int32).reshape(1,2,1)
    output, mass=packed_causal_attention(q,k,v,key_idx=indices,
        q_pos_start=torch.ones(1,device='cuda',dtype=torch.int32),scaling=.5)
    dq,dk,dv=torch.autograd.grad(output.sum()+mass.sum(),(q,k,v))
    qr,kr,vr=[x.detach().double().requires_grad_() for x in (q,k,v)]
    scores=torch.einsum('bqhd,bthd->bhqt',qr,kr.expand(-1,-1,2,-1))*.5
    reference=torch.einsum('bhqt,bthv->bqhv',scores.softmax(-1),vr.expand(-1,-1,2,-1))
    log_mass=scores.logsumexp(-1).transpose(1,2)
    grads=torch.autograd.grad(reference.sum()+log_mass.sum(),(qr,kr,vr))
    low = bounded_attention_reference(q, k, v, indices, torch.ones((1, 2), device=q.device, dtype=torch.long), None)
    low_grads = torch.autograd.grad(low[0].sum() + low[1].sum(), (q, k, v))
    for actual, expected, baseline, kind in zip(
        (output, mass, dq, dk, dv), (reference, log_mass, *grads),
        (*low, *low_grads), ("forward", "log", "backward", "backward", "backward"),
    ):
        precision_policy.assert_close(actual.double(), expected, baseline=baseline, kind=kind)
        torch.testing.assert_close(actual,expected.float())


@pytest.mark.parametrize("shared_positions", [False, True])
@pytest.mark.parametrize("t,hq,hk,packed", [(64, 4, 2, False), (65, 5, 1, True), (17, 4, 2, True)])
def test_kv_head_decay_matches_query_head_decay(t, hq, hk, packed, shared_positions, precision_policy):
    torch.manual_seed(117)
    device = "cuda"
    b, d = 1, 32
    base_q = torch.randn(b, t, hq, d, device=device, dtype=torch.bfloat16)
    base_k = torch.randn(b, t, hk, d, device=device, dtype=torch.bfloat16)
    base_v = torch.randn(b, t, hk, d, device=device, dtype=torch.bfloat16)
    decay = torch.cumsum(-torch.rand(b, t, hk, device=device) * 0.1, dim=1)
    indices = torch.full((b, t, hk), -1, device=device, dtype=torch.long)
    for head in range(hk):
        positions = torch.arange(0, t, head + 2 if packed else 1, device=device)
        indices[0, :positions.numel(), head] = positions
    starts = torch.zeros(b, 1 if shared_positions else hq, device=device, dtype=torch.int32)
    count = (indices >= 0).sum(dim=1).to(torch.int32)

    def run(grouped):
        q = base_q.detach().clone().requires_grad_()
        k = base_k.detach().clone().requires_grad_()
        v = base_v.detach().clone().requires_grad_()
        log = (decay if grouped else decay.repeat_interleave(hq // hk, dim=-1)).detach().clone().requires_grad_()
        out, norm = packed_causal_attention(
            q, k, v, key_idx=indices, q_pos_start=starts,
            logf_cumsum=log, n_valid=count, scaling=d ** -0.5,
        )
        (out.square().mean() + norm[torch.isfinite(norm)].square().mean() * 0.01).backward()
        return out.detach(), norm.detach(), q.grad, k.grad, v.grad, log.grad

    wide = run(False)
    grouped = run(True)
    # Differentiate the same stored cotangents through all three implementations.
    y, mass = (x.detach().requires_grad_() for x in grouped[:2])
    upstream = torch.autograd.grad(y.square().mean() + mass.square().mean() * 0.01, (y, mass))

    def reference(dtype):
        inputs = tuple(x.detach().to(dtype or x.dtype).requires_grad_() for x in (base_q, base_k, base_v, decay))
        log = inputs[3].repeat_interleave(hq // hk, -1)
        result = bounded_attention_reference(*inputs[:3], indices, starts.expand(-1, hq), log)
        return (*result, *torch.autograd.grad(result, inputs, upstream))

    for actual, ref, low, kind in zip(grouped, reference(torch.float64), reference(None),
                                      ("forward", "log", *("backward",) * 4)):
        precision_policy.assert_close(actual.double(), ref, baseline=low, kind=kind)
    for a, b in zip(wide[:5], grouped[:5]):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        wide[5].reshape(1, t, hk, hq // hk).sum(-1), grouped[5], rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("query_heads", [False, True])
def test_debug_rejects_inconsistent_causal_counts(monkeypatch, query_heads):
    monkeypatch.setenv("DEBUG_MODE", "1")
    q = torch.ones(1, 4, 4, 16, device=device, dtype=torch.bfloat16)
    k = torch.ones(1, 2, 2, 16, device=device, dtype=torch.bfloat16)
    idx = (
        torch.tensor([0, 3], device=device, dtype=torch.int32)[None, :, None]
        .expand(1, 2, 2)
        .contiguous()
    )
    counts = (
        torch.tensor([1, 1, 1, 2], device=device, dtype=torch.int32)[None, :, None]
        .expand(1, 4, 4 if query_heads else 2)
        .contiguous()
    )
    args = dict(
        key_idx=idx,
        q_pos_start=torch.zeros(1, device=device, dtype=torch.int32),
        n_valid=torch.full((1, 2), 2, device=device, dtype=torch.int32),
        causal_counts=counts,
    )
    out, _ = packed_causal_attention(q, k, k, **args)
    assert torch.isfinite(out).all()
    counts[:, 0] = 2
    with pytest.raises(ValueError, match="causal_counts disagree"):
        packed_causal_attention(q, k, k, **args)
