"""Cache packing coverage."""

import pytest
import torch

from fla.ops.ark.packed_forgetting_attention.pack_kv import compress_kv_into

# Input/output overlap uses the shared packer with snapshot semantics.

# Independent packing oracle and ownership checks for the shared scan/scatter.

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("shift", [0, 1])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("grads", [False, True])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_source_overlap_snapshot(monkeypatch, shift, empty, grads, dtype):
    import fla.ops.ark.packed_forgetting_attention.pack_kv as mod

    def forbidden(*args, **kwargs):
        raise AssertionError("Input/output overlap must not select eager packing")

    monkeypatch.setattr(torch.Tensor, "cumsum", forbidden)
    monkeypatch.setattr(torch.Tensor, "scatter_reduce_", forbidden)
    monkeypatch.setattr(torch.Tensor, "gather", forbidden)
    torch.manual_seed(51)
    original = torch.randn(2, 66, 3, 7, device="cuda", dtype=dtype)
    mask = torch.rand(2, 65, 3, device="cuda") > 0.4
    if empty:
        mask.zero_()
    results = []
    with torch.set_grad_enabled(grads):
        for overlap in [False, True]:
            leaf = original.clone().requires_grad_(grads)
            owner = leaf * 1
            k = owner[:, :65]
            v = k * 2
            ko = owner[:, shift : 65 + shift] if overlap else torch.empty_like(k)
            vo = torch.empty_like(v)
            idx = torch.empty(mask.shape, device="cuda", dtype=torch.int64)
            nv = torch.empty(2, 3, device="cuda", dtype=torch.int32)
            compress_kv_into(k, v, mask, ko, vo, idx, nv, retained_empty=empty)
            outputs = [ko.clone(), vo.clone(), idx.clone(), nv.clone()]
            if grads:
                first = torch.autograd.grad(
                    ko.square().sum() + vo.square().sum(), leaf, create_graph=True
                )[0]
                second = torch.autograd.grad(first.sum(), leaf)[0]
                outputs.extend([first, second])
            results.append(outputs)
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_cross_input_overlap_graph_replay(monkeypatch):
    import fla.ops.ark.packed_forgetting_attention.pack_kv as mod

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected eager packing")

    monkeypatch.setattr(torch.Tensor, "cumsum", forbidden)
    monkeypatch.setattr(torch.Tensor, "scatter_reduce_", forbidden)
    monkeypatch.setattr(torch.Tensor, "gather", forbidden)
    k = torch.randn(1, 513, 2, 17, device="cuda")
    v = torch.randn_like(k)
    saved_k, saved_v = k.clone(), v.clone()
    mask = torch.rand(1, 513, 2, device="cuda") > 0.5
    idx = torch.empty(mask.shape, device="cuda", dtype=torch.int64)
    nv = torch.empty(1, 2, device="cuda", dtype=torch.int32)
    expected_k, expected_v = torch.empty_like(k), torch.empty_like(v)
    compress_kv_into(k, v, mask, expected_k, expected_v, idx, nv)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compress_kv_into(k, v, mask, v, k, idx, nv)
    torch.cuda.current_stream().wait_stream(stream)
    k.copy_(saved_k)
    v.copy_(saved_v)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        compress_kv_into(k, v, mask, v, k, idx, nv)
    for _ in range(3):
        k.copy_(saved_k)
        v.copy_(saved_v)
        graph.replay()
        torch.testing.assert_close(v, expected_k, atol=0, rtol=0)
        torch.testing.assert_close(k, expected_v, atol=0, rtol=0)


def reference(k,v,m,capacity):
    k,v,m=k.cpu(),v.cpu(),m.bool().cpu()
    b,t,h,d=k.shape;dv=v.shape[-1]
    ko=torch.zeros(b,capacity,h,d,dtype=k.dtype);vo=torch.zeros(b,capacity,h,dv,dtype=v.dtype)
    idx=torch.full((b,capacity,h),-1,dtype=torch.int64);nv=torch.empty(b,h,dtype=torch.int32)
    for bi in range(b):
        for hi in range(h):
            selected=torch.nonzero(m[bi,:,hi],as_tuple=True)[0];n=selected.numel()
            ko[bi,:n,hi]=k[bi,selected,hi];vo[bi,:n,hi]=v[bi,selected,hi]
            idx[bi,:n,hi]=selected;nv[bi,hi]=n
    return ko,vo,idx,nv


def make_case(b,t,h,d,dv,dtype,strided=False):
    def data(width):
        raw=torch.randn(b,t,h,width*(2 if strided else 1),device='cuda',dtype=dtype)
        return raw[...,::2] if strided else raw
    k,v=data(d),data(dv)
    mask=torch.rand(b,t,h*(2 if strided else 1),device='cuda')>.65
    if strided:mask=mask[...,::2]
    capacity=t+7
    ko_raw=torch.full((b,capacity+3,h*2,d*2),float('nan'),device='cuda',dtype=dtype)
    vo_raw=torch.full((b,capacity+3,h*2,dv*2),float('nan'),device='cuda',dtype=dtype)
    idx_raw=torch.full((b,capacity+3,h*2),-777,device='cuda',dtype=torch.int64)
    ko,vo,idx=ko_raw[:,:capacity,::2,::2],vo_raw[:,:capacity,::2,::2],idx_raw[:,:capacity,::2]
    nv=torch.full((h,b),-777,device='cuda',dtype=torch.int32).T
    return (k,v,mask),(ko,vo,idx,nv),(ko_raw,vo_raw,idx_raw),capacity


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('shape',[(1,0,1,3,5),(0,17,2,3,5),(1,17,0,3,5),(1,17,2,0,5),(1,17,2,3,0),(1,17,2,0,0),(2,1,3,7,5),(1,15,1,33,17),(2,17,3,31,65),(1,511,4,64,64),(2,513,3,17,33),(1,1025,2,128,128),(1,262145,1,1,1),(1,70,2,257,129)])
@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32,torch.float64])
@torch.no_grad()
def test_oracle_padding_views_and_reuse(shape,dtype):
    inputs,outputs,raws,capacity=make_case(*shape,dtype,strided=True)
    k,v,mask=inputs
    for mode in ['mixed','all','none']:
        if mode=='all':mask.fill_(True)
        if mode=='none':mask.fill_(False)
        expected=reference(k,v,mask,capacity)
        compress_kv_into(k,v,mask,*outputs)
        for got,want in zip(outputs,expected):torch.testing.assert_close(got.cpu(),want,atol=0,rtol=0,equal_nan=True)
        # Out-of-view storage belongs to the caller and must stay untouched.
        for raw in raws[:2]:
            assert torch.isnan(raw[:,capacity:]).all()
            assert torch.isnan(raw[:,:,: ,1::2]).all()
            assert torch.isnan(raw[:,:,1::2]).all()
        assert (raws[2][:,capacity:]==-777).all()
        assert (raws[2][:,:,1::2]==-777).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.no_grad()
def test_nonfinite_payload_is_copied_only_when_retained():
    inputs,outputs,_,capacity=make_case(1,513,2,3,5,torch.float32)
    k,v,m=inputs;k[:,0]=float('nan');v[:,1]=float('inf');k[:,2]=-float('inf')
    m[:,0]=False;m[:,1]=True;m[:,2]=True
    expected=reference(k,v,m,capacity);compress_kv_into(k,v,m,*outputs)
    for got,want in zip(outputs,expected):torch.testing.assert_close(got.cpu(),want,rtol=0,atol=0,equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.no_grad()
def test_capture_replay_updates_counts_and_all_output_slots():
    inputs,outputs,_,capacity=make_case(2,513,3,31,17,torch.bfloat16)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):compress_kv_into(*inputs,*outputs)
    stream.synchronize();torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):compress_kv_into(*inputs,*outputs)
    for selected in [False,True,False]:
        inputs[2].fill_(selected);graph.replay();torch.cuda.synchronize()
        for got,want in zip(outputs,reference(*inputs,capacity)):
            torch.testing.assert_close(got.cpu(),want,atol=0,rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.no_grad()
def test_compile_fullgraph_cache_mutation():
    inputs,outputs,_,capacity=make_case(1,70,2,17,31,torch.float32)
    compiled=torch.compile(compress_kv_into,fullgraph=True)
    compiled(*inputs,*outputs)
    for got,want in zip(outputs,reference(*inputs,capacity)):
        torch.testing.assert_close(got.cpu(),want,atol=0,rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cache_autograd_fallback_preserves_payload_gradients():
    k=torch.randn(1,17,2,3,device='cuda',requires_grad=True)
    v=torch.randn(1,17,2,5,device='cuda',requires_grad=True)
    m=torch.rand(1,17,2,device='cuda')>.5
    ko=torch.empty_like(k);vo=torch.empty_like(v);idx=torch.empty(1,17,2,device='cuda',dtype=torch.int64);nv=torch.empty(1,2,device='cuda',dtype=torch.int32)
    compress_kv_into(k,v,m,ko,vo,idx,nv)
    gk,gv=torch.autograd.grad(ko.sum()+vo.sum(),(k,v))
    torch.testing.assert_close(gk,m[...,None].expand_as(k).float(),atol=0,rtol=0)
    torch.testing.assert_close(gv,m[...,None].expand_as(v).float(),atol=0,rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.no_grad()
def test_int64_counts_and_independent_streams():
    cases = []
    for _ in range(2):
        inputs, outputs, raws, capacity = make_case(2, 513, 3, 17, 33, torch.float32, True)
        cases.append((inputs, list(outputs), raws, capacity))
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    expected = []
    for stream, (inputs, outputs, _, capacity) in zip(streams, cases):
        # Change only the count carrier; both supported integer widths are exact.
        outputs[-1] = outputs[-1].to(torch.int64)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            compress_kv_into(*inputs, *outputs)
        expected.append(reference(*inputs, capacity))
    for stream, (_, outputs, _, _), want in zip(streams, cases, expected):
        stream.synchronize()
        for got, ref in zip(outputs, want):
            torch.testing.assert_close(got.cpu(), ref.to(got.dtype), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_malformed_index_shape_does_not_enter_fast_path():
    inputs, outputs, _, _ = make_case(1, 17, 2, 3, 5, torch.float32)
    outputs = list(outputs)
    outputs[2] = torch.empty(1, 24, 3, device='cuda', dtype=torch.int64)
    with pytest.raises(RuntimeError):
        compress_kv_into(*inputs, *outputs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('shape', [(2, 1, 3, 7, 5), (2, 513, 3, 17, 33), (1, 1025, 2, 128, 128)])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@torch.inference_mode()
def test_proven_empty_retains_padding_and_reuse_writes(shape, dtype):
    inputs, outputs, raws, capacity = make_case(*shape, dtype, strided=True)
    # Populate every retained slot first, then reuse the buffers with an empty route.
    inputs[2].fill_(True)
    compress_kv_into(*inputs, *outputs)
    inputs[2].fill_(False)
    compress_kv_into(*inputs, *outputs, retained_empty=True)
    for got, want in zip(outputs, reference(*inputs, capacity)):
        torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)
    for raw in raws[:2]:
        assert torch.isnan(raw[:, capacity:]).all()
        assert torch.isnan(raw[..., 1::2]).all()
        assert torch.isnan(raw[:, :, 1::2]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_proven_empty_compile_and_external_replay():
    inputs, outputs, _, capacity = make_case(2, 513, 3, 17, 33, torch.bfloat16)
    inputs[2].fill_(False)
    compiled = torch.compile(compress_kv_into, fullgraph=True)
    compiled(*inputs, *outputs, retained_empty=True)
    for got, want in zip(outputs, reference(*inputs, capacity)):
        torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compress_kv_into(*inputs, *outputs, retained_empty=True)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        compress_kv_into(*inputs, *outputs, retained_empty=True)
    for _ in range(2):
        for output in outputs:
            output.fill_(7)
        graph.replay()
        torch.cuda.synchronize()
        for got, want in zip(outputs, reference(*inputs, capacity)):
            torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("internal", [False, True])
def test_conflicting_packing_destinations_rejected_before_write(grad, internal):
    k = torch.ones(1, 17, 2, 7, device="cuda", requires_grad=grad)
    mask = torch.ones(k.shape[:3], device="cuda", dtype=torch.bool)
    ko = torch.full_like(k, 7)
    vo = ko.clone()[:, :1].expand_as(ko) if internal else ko
    idx = torch.full_like(mask, 7, dtype=torch.long)
    counts = torch.full((1, 2), 7, device="cuda", dtype=torch.int32)
    with torch.set_grad_enabled(grad), pytest.raises(ValueError, match="disjoint"):
        compress_kv_into(k, k, mask, ko, vo, idx, counts)
    for x in (ko, vo, idx, counts):
        assert (x == 7).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packing_rejects_false_empty_claim_without_debug():
    import os
    import subprocess
    import sys

    # A CUDA device assertion invalidates the context. Isolate this negative test.
    result = subprocess.run([sys.executable, "-c", """
import torch
from fla.ops.ark.packed_forgetting_attention.pack_kv import fused_pack_kv
x = torch.ones(1, 17, 1, 16, device="cuda")
mask = torch.zeros(x.shape[:3], device="cuda", dtype=torch.bool)
mask[:, -1] = True
fused_pack_kv(x, x, mask, retained_empty=True)
torch.cuda.synchronize()
"""], env=dict(os.environ, DEBUG_MODE="0", TRITON_DEBUG="0"), capture_output=True, text=True)
    assert result.returncode != 0, "packing silently discarded a retained token"
    assert "retained-empty" in result.stderr, result.stderr
