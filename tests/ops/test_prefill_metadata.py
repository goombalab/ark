"""Prefill metadata coverage."""

import pytest
import torch

from fla.ops.ark.packed_forgetting_attention.packed_causal import packed_causal_attention
from fla.ops.ark.packed_forgetting_attention.prefill_metadata import write_prefill_metadata
from fla.ops.ark.packed_forgetting_attention.cache_packing import pack_prefill_cache

# Packing-produced metadata matches attention preparation, including its VJP.

# Cache positions are per request and causal counts are per KV head.

# Metadata copy/gather agrees with an independent per-request/head oracle.

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('kv_counts', [False, True])
@pytest.mark.parametrize('length', [1, 65, 257])
@pytest.mark.parametrize('pattern', ['empty', 'uniform', 'skew'])
def test_prefill_metadata_outputs_and_gradients(length, pattern, kv_counts, precision_policy):
    torch.manual_seed(417)
    b,h,hk,d=2,4,2,32
    q=torch.randn(b,length,h,d,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    k=torch.randn(b,length,hk,d,device='cuda',dtype=q.dtype,requires_grad=True)
    v=torch.randn_like(k,requires_grad=True)
    log=(-torch.rand(b,length,hk,device='cuda')*.01).cumsum(1).requires_grad_()
    mask=torch.zeros(b,length,hk,device='cuda',dtype=torch.bool)
    if pattern=='uniform':mask[:,::3]=True
    if pattern=='skew':mask[:,:,-1]=True
    cap=length+9
    kc=torch.empty(b,cap,hk,d,device='cuda',dtype=k.dtype);vc=torch.empty_like(kc)
    index=torch.empty(b,cap,hk,device='cuda',dtype=torch.int64)
    counts=torch.empty(b,hk,device='cuda',dtype=torch.int32)
    lo=torch.empty(b,cap,hk,device='cuda');last=torch.empty(b,hk,device='cuda');lk=torch.empty_like(lo)
    qp=torch.empty(b,h,device='cuda',dtype=torch.int64);pos=torch.empty(b,device='cuda',dtype=torch.int64)
    end=torch.empty(b,length,hk if kv_counts else h,device='cuda',dtype=torch.int32)
    pack_prefill_cache(k,v,mask,log,kc[:,:length],vc[:,:length],index[:,:length],counts,lo,last,lk,qp,pos,causal_counts=end)
    torch.testing.assert_close(end,mask.int().cumsum(1).repeat_interleave(1 if kv_counts else h//hk,-1).int(),rtol=0,atol=0)
    args=dict(key_idx=index[:,:length],q_pos_start=torch.zeros_like(qp,dtype=torch.int32),logf_cumsum=log,n_valid=counts,scaling=d**-.5)
    base=packed_causal_attention(q,kc[:,:length],vc[:,:length],**args)
    got=packed_causal_attention(q,kc[:,:length],vc[:,:length],**args,causal_counts=end,packed_log_cum=lk[:,:length])
    for x,y in zip(base,got):torch.testing.assert_close(x,y,rtol=0,atol=0)
    grads=[torch.randn_like(x) for x in base]
    gb=torch.autograd.grad(base,(q,k,v,log),grads,retain_graph=True)
    gg=torch.autograd.grad(got,(q,k,v,log),grads)
    # Metadata must preserve the operation, but FP32 atomic dQ accumulation
    # does not promise bitwise repeatability. Check both paths independently
    # with the selected precision policy; other gradients remain exact.
    from tests.ops.packed_attention_reference import bounded_attention_reference as reference
    # Cache capacity beyond each retained count is not an input to attention.
    valid = torch.arange(length, device=q.device)[None, :, None] < counts[:, None, :]
    ref_idx = torch.where(valid, args['key_idx'], -1)
    ref_k = torch.where(valid[..., None], kc[:, :length].detach(), 0)
    ref_v = torch.where(valid[..., None], vc[:, :length].detach(), 0)
    def query_reference(dtype):
        query = q.detach().to(dtype).requires_grad_()
        gate = log.detach().to(torch.float64 if dtype == torch.float64 else log.dtype)
        outputs = reference(query, ref_k.to(dtype), ref_v.to(dtype), ref_idx,
                            args['q_pos_start'], gate.repeat_interleave(h // hk, -1))
        return torch.autograd.grad(outputs, query, grads)[0]
    oracle, low = query_reference(torch.float64), query_reference(q.dtype)
    for result in (gb[0], gg[0]):
        precision_policy.assert_close(result, oracle, baseline=low, kind="backward")
        if pattern == 'empty':
            assert torch.count_nonzero(result) == 0
    for x,y in zip(gb[1:],gg[1:]):torch.testing.assert_close(x,y,rtol=0,atol=0)

@pytest.mark.parametrize('grad', [False, True])
@pytest.mark.parametrize('empty', [False, True])
def test_compact_positions_preserve_counts_and_gradients(grad, empty):
    torch.manual_seed(924)
    b,t,h,hq,d=2,17,2,8,16
    k=torch.randn(b,t,h,d,device='cuda',requires_grad=grad)
    v=torch.randn_like(k,requires_grad=grad)
    log=torch.randn(b,t,h,device='cuda',requires_grad=grad)
    mask=torch.rand(b,t,h,device='cuda')>.5
    if empty: mask.zero_()
    results=[]
    for hp in (hq,1):
        outputs=[torch.empty_like(k),torch.empty_like(v),
            torch.empty(b,t,h,device='cuda',dtype=torch.int32),
            torch.empty(b,h,device='cuda',dtype=torch.int32),
            torch.empty_like(log),torch.empty(b,h,device='cuda'),
            torch.empty_like(log),torch.empty((b,) if hp == 1 else (b,hp),device='cuda',dtype=torch.int32),
            torch.empty(b,device='cuda',dtype=torch.int64)]
        counts=torch.full((b,t,h),-1,device='cuda',dtype=torch.int32)
        pack_prefill_cache(k,v,mask,log,*outputs,retained_empty=empty,causal_counts=counts)
        expected=mask.int().cumsum(1).int()
        torch.testing.assert_close(counts,expected,rtol=0,atol=0)
        gradients=torch.autograd.grad(sum(outputs[i].sum() for i in (0,1,4,5,6)),(k,v,log)) if grad else ()
        results.append((outputs,gradients))
    for i in (0,1,2,3,4,5,6,8):
        torch.testing.assert_close(results[0][0][i],results[1][0][i],rtol=0,atol=0)
    for a,b in zip(results[0][1],results[1][1]):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_scalar_strided_positions_match_head_positions(dtype):
    from fla.ops.ark.packed_forgetting_attention.packed_causal import packed_causal_attention
    torch.manual_seed(925)
    b,t,tk,hq,hk,d=2,9,13,8,2,16
    tensors=[torch.randn(b,t,hq,d,device='cuda',dtype=dtype),
             torch.randn(b,tk,hk,d,device='cuda',dtype=dtype),
             torch.randn(b,tk,hk,d,device='cuda',dtype=dtype),
             -torch.rand(b,tk,hk,device='cuda').cumsum(1)]
    positions=torch.tensor([0,99,3,99],device='cuda',dtype=torch.int32)[::2]
    index=torch.arange(tk,device='cuda')[None,:,None].expand(b,tk,hk).contiguous()
    nv=(positions[:,None]+t).expand(b,hk).contiguous()
    index.masked_fill_(index >= nv[:,None,:], -1)
    counts=(positions[:,None,None]+torch.arange(t,device='cuda')[None,:,None]+1).clamp_max(tk).expand(b,t,hk).contiguous().int()
    results=[]
    for compact in [False,True]:
        q,k,v,log=[x.detach().clone().requires_grad_() for x in tensors]
        kwargs=dict(causal_counts=counts,packed_log_cum=log) if compact else {}
        out,norm=packed_causal_attention(q,k,v,key_idx=index,
            q_pos_start=positions if compact else positions[:,None].expand(-1,hq).contiguous(),
            logf_cumsum=log,n_valid=nv,scaling=d**-.5,**kwargs)
        grads=torch.autograd.grad(out.float().square().sum()+norm.sum(),(q,k,v,log))
        results.append((out,norm,*grads))
    for a,b in zip(*results):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize(
    "shape",
    [
        (0, 17, 2, 4),
        (2, 0, 2, 4),
        (2, 1, 1, 3),
        (2, 65, 3, 9),
        (1, 257, 2, 6),
        (1, 3, 1, 513),
    ],
)
def test_metadata_oracle_strides_and_reuse(dtype, shape):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    b, t, hk, h = shape
    cap = t + 7
    log = torch.randn(b, t, h * 2, device="cuda", dtype=dtype)[..., ::2]
    idx = torch.full((b, t, hk * 2), -1, device="cuda", dtype=torch.int64)[..., ::2]
    out = torch.full((b, cap, h * 2), -777.0, device="cuda")[..., ::2]
    last = torch.full((h, b), -777.0, device="cuda").T
    lk = torch.full((b, cap, hk * 2), -777.0, device="cuda")[..., ::2]
    qp = torch.full((h, b), -777, device="cuda", dtype=torch.int32).T
    pos = torch.full((b * 2,), -777, device="cuda", dtype=torch.int64)[::2]
    for retained in [False, True, False]:
        if retained and t:
            idx.copy_(torch.arange(t, device="cuda")[None, :, None].expand(b, t, hk))
        else:
            idx.fill_(-1)
        if t:
            log[:, t // 2] = -float("inf")
        expected = [x.cpu().clone() for x in [out, last, lk, qp, pos]]
        l = log.cpu()
        ix = idx.cpu()
        for bi in range(b):
            expected[0][bi, :t] = l[bi]
            expected[1][bi] = l[bi, -1] if t else 0
            if t:
                for ti in range(t):
                    for hi in range(hk):
                        expected[2][bi, ti, hi] = (
                            l[bi, ix[bi, ti, hi], hi * (h // hk)]
                            if ix[bi, ti, hi] >= 0
                            else 0
                        )
            expected[3][bi].fill_(t - 1)
            expected[4][bi] = t
        write_prefill_metadata(log, idx, out, last, lk, qp, pos)
        for got, want in zip([out, last, lk, qp, pos], expected):
            torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_metadata_autograd(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    log = torch.randn(1, 3, 4, device=device, requires_grad=True)
    idx = torch.tensor([[[0, 0], [2, -1], [-1, -1]]], device=device)
    out = torch.zeros(1, 4, 4, device=device)
    last = torch.zeros(1, 4, device=device)
    lk = torch.zeros(1, 4, 2, device=device)
    write_prefill_metadata(
        log,
        idx,
        out,
        last,
        lk,
        torch.zeros(1, 4, device=device, dtype=torch.int32),
        torch.zeros(1, device=device, dtype=torch.int64),
    )
    (out.sum() + last.sum() + lk.sum()).backward()
    expected = torch.ones_like(log)
    expected[:, -1] += 1
    expected[0, 0, 0] += 1
    expected[0, 0, 2] += 1
    expected[0, 2, 0] += 1
    torch.testing.assert_close(log.grad, expected, atol=0, rtol=0)


def test_metadata_external_graph_replay():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    log = torch.randn(2, 65, 6, device="cuda")
    idx = torch.full((2, 65, 2), -1, device="cuda", dtype=torch.int64)
    args = (
        log,
        idx,
        torch.empty(2, 72, 6, device="cuda"),
        torch.empty(2, 6, device="cuda"),
        torch.empty(2, 72, 2, device="cuda"),
        torch.empty(2, 6, device="cuda", dtype=torch.int32),
        torch.empty(2, device="cuda", dtype=torch.int64),
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        write_prefill_metadata(*args)
    stream.synchronize()
    torch.cuda.current_stream().wait_stream(stream)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        write_prefill_metadata(*args)
    for x in [0.0, -float("inf"), 2.0]:
        log.fill_(x)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(args[2][:, :65], log, atol=0, rtol=0)
        assert (args[4][:, :65] == 0).all()
        assert (args[5] == 64).all() and (args[6] == 65).all()


@torch.inference_mode()
def test_proven_empty_metadata_preserves_timeline_and_clears_stale_logs():
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    b, t, hk, h, cap = 2, 513, 2, 6, 520
    logs = torch.randn(b, t, h, device='cuda')
    logs[:, 100] = -torch.inf
    idx = torch.full((b, t, hk), -1, device='cuda', dtype=torch.int64)
    def buffers():
        return [torch.full((b, cap, h), 7., device='cuda'),
                torch.full((b, h), 7., device='cuda'),
                torch.full((b, cap, hk), 7., device='cuda'),
                torch.full((b, h), 7, device='cuda', dtype=torch.int32),
                torch.full((b,), 7, device='cuda', dtype=torch.int64)]
    expected, actual = buffers(), buffers()
    write_prefill_metadata(logs, idx, *expected)
    write_prefill_metadata(logs, idx, *actual, retained_empty=True)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, atol=0, rtol=0)
