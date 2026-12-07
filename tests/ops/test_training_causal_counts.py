"""Non-cache packing exposes the same frontiers as generic attention search."""
import pytest
import torch
from fla.ops.ark.packed_forgetting_attention.pack_kv import compress_kv
from fla.ops.ark.packed_forgetting_attention.packed_causal import packed_causal_attention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')

@pytest.mark.parametrize('length', [0, 1, 65, 513])
@pytest.mark.parametrize('pattern', ['empty', 'full', 'uniform', 'skew'])
@pytest.mark.parametrize('fused', [False, True])
def test_training_causal_counts_match_search_reference(length, pattern, fused, monkeypatch):
    monkeypatch.setattr('fla.ops.ark.packed_forgetting_attention.pack_kv._can_fuse_pack', lambda *tensors: fused)
    torch.manual_seed(37)
    k=torch.randn(2,length,2,32,device='cuda',requires_grad=True)
    v=torch.randn_like(k,requires_grad=True)
    mask=torch.rand(2,length,2,device='cuda')<.3
    if pattern=='empty':mask[:]=False
    if pattern=='full':mask[:]=True
    if pattern=='skew':mask[:,:,0]=False;mask[:,:,1]=True
    result=compress_kv(k,v,mask,return_causal_counts=True)
    torch.testing.assert_close(result[4],mask.cumsum(1,dtype=torch.int32),rtol=0,atol=0)
    assert not result[4].requires_grad
    if length:
        reference=compress_kv(k,v,mask)
        for a,b in zip(result,reference):torch.testing.assert_close(a,b,rtol=0,atol=0)
        g=[torch.randn_like(k),torch.randn_like(v)]
        actual=torch.autograd.grad(result[:2],(k,v),g,retain_graph=True)
        expected=torch.autograd.grad(reference[:2],(k,v),g)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)

@pytest.mark.parametrize('length', [1,65,257,1024])
@pytest.mark.parametrize('decay', [False,True])
@pytest.mark.parametrize('pattern', ['empty','uniform','skew'])
def test_training_causal_counts_preserve_attention_outputs_and_gradients(length,decay,pattern,precision_policy):
    torch.manual_seed(31)
    q=torch.randn(2,length,4,32,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    k=torch.randn(2,length,2,32,device='cuda',dtype=q.dtype,requires_grad=True)
    v=torch.randn_like(k,requires_grad=True)
    log=(-torch.rand(2,length,2,device='cuda')*.01).cumsum(1).requires_grad_()
    mask=torch.rand(2,length,2,device='cuda')<.3
    if pattern=='empty':mask[:]=False
    if pattern=='skew':mask[:,:,0]=False;mask[:,:,1]=True
    kc,vc,index,n,counts=compress_kv(k,v,mask,return_causal_counts=True)
    args=dict(key_idx=index,n_valid=n,q_pos_start=torch.zeros(2,device='cuda',dtype=torch.int32),logf_cumsum=log if decay else None,scaling=32**-.5)
    base=packed_causal_attention(q,kc,vc,**args)
    got=packed_causal_attention(q,kc,vc,**args,causal_counts=counts)
    for a,b in zip(base,got):torch.testing.assert_close(a,b,rtol=0,atol=0)
    inputs=(q,k,v,log) if decay else (q,k,v)
    g=[torch.randn_like(x) for x in base]
    gb=torch.autograd.grad(base,inputs,g,retain_graph=True)
    gg=torch.autograd.grad(got,inputs,g)
    # Metadata must not change the operation; atomic dQ need not repeat bits.
    # Validate both paths against the same independent oracle, keeping exact
    # comparisons for the deterministic remaining gradients and forward.
    from tests.ops.packed_attention_reference import bounded_attention_reference as reference
    def query_reference(dtype):
        query = q.detach().to(dtype).requires_grad_()
        gate = log.detach().to(torch.float64 if dtype == torch.float64 else log.dtype)
        outputs = reference(query, kc.detach().to(dtype), vc.detach().to(dtype),
                            index, args['q_pos_start'][:, None].expand(-1, q.shape[2]),
                            gate.repeat_interleave(2, -1) if decay else None)
        return torch.autograd.grad(outputs, query, g)[0]
    oracle, low = query_reference(torch.float64), query_reference(q.dtype)
    for result in (gb[0], gg[0]):
        precision_policy.assert_close(result, oracle, baseline=low, kind="backward")
    for a,b in zip(gb[1:],gg[1:]):torch.testing.assert_close(a,b,rtol=0,atol=0)

def test_training_causal_counts_preserve_fullgraph_outputs():
    def fn(k,v,m):
        a,b,_,_,counts=compress_kv(k,v,m,return_causal_counts=True)
        return a,b,counts
    k=torch.randn(1,65,2,32,device='cuda',requires_grad=True)
    v=torch.randn_like(k,requires_grad=True);m=torch.rand(k.shape[:3],device='cuda')<.3
    baseline=fn(k,v,m);actual=torch.compile(fn,fullgraph=True)(k,v,m)
    for a,b in zip(baseline,actual):torch.testing.assert_close(a,b,rtol=0,atol=0)
    for outputs in [baseline,actual]:
        grads=torch.autograd.grad(outputs[:2],(k,v),(torch.ones_like(k),torch.ones_like(v)))
        for g in grads:torch.testing.assert_close(g,m[...,None].expand_as(g).float(),rtol=0,atol=0)

@pytest.mark.parametrize('empty', [False,True])
def test_training_causal_counts_preserve_capacity_and_strided_layouts(empty):
    from fla.ops.ark.packed_forgetting_attention.pack_kv import fused_pack_kv
    k=torch.randn(2,65,2,64,device='cuda')[...,::2].requires_grad_()
    v=torch.randn(2,65,2,48,device='cuda')[...,::2].requires_grad_()
    mask=(torch.rand(2,65,4,device='cuda')<.3)[...,::2]
    if empty:mask[:]=False
    result=fused_pack_kv(k,v,mask,retained_empty=empty,capacity=74,return_causal_counts=True)
    torch.testing.assert_close(result[4],mask.cumsum(1,dtype=torch.int32),rtol=0,atol=0)
    assert (result[2][:,65:]==-1).all()
    grads=torch.autograd.grad(result[:2],(k,v),[torch.ones_like(result[0]),torch.ones_like(result[1])])
    for g in grads:torch.testing.assert_close(g,mask[...,None].expand_as(g).float(),rtol=0,atol=0)
