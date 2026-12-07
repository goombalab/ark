"""Independent loss/VJP checks around auxiliary query/key tile boundaries."""
import math
import pytest
import torch
import triton
import triton.language as tl
from fla.ops.ark.auxiliary.positive_feature_log_dot import _log_feature, _materialize_log_feature_pair
from fla.utils import host_cdiv
from fla.ops.ark.auxiliary import alignment_budget  # registers custom operators
from tests.models.test_ark_aux_strict_feature_maps import _reference_loss

# All numerical oracle checks, including future additions, honor --precision.
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

@pytest.mark.parametrize("batch,dim", [(1, 64), (2, 64), (1, 128)])
@pytest.mark.parametrize("aggregate", [False, True])
@pytest.mark.parametrize("length,queries,groups,kv_decay,extreme", [
    (511, 10, 5, True, False),
    (512, 10, 5, True, False),
    (4097, 5, 3, True, False),
    (4095, 10, 5, True, False),
    (4096, 10, 5, True, False),
    (4097, 1, 1, False, False),
    (4097, 16, 5, True, False),
    (4097, 17, 5, True, False),
    (4097, 10, 5, False, False),
    (4097, 10, 5, True, True),
])
def test_aux_forward_tiles_loss_and_vjp(length, queries, groups, kv_decay, extreme, aggregate, batch, dim, precision_policy):
    torch.manual_seed(9031)
    b,hk,d=batch,2,dim
    h=hk*groups
    q=(torch.randn(b,length,h,d,device="cuda",dtype=torch.bfloat16)*.5).requires_grad_()
    k=(torch.randn(b,length,hk,d,device="cuda",dtype=torch.bfloat16)*.5).requires_grad_()
    lin=torch.randn(b,queries,length,hk,groups,device="cuda")*(20 if extreme else 1)
    # Entire absent rows and absent key tiles test both local and global emptiness.
    lin[:,0,:,0,:]=-float("inf")
    if queries>1:lin[:,1,128:256]=-float("inf")
    lin.requires_grad_()
    f=(-torch.rand(b,length,hk if kv_decay else h,device="cuda")*(.1 if extreme else .005)).cumsum(1).requires_grad_()
    r=(torch.randn(b,length,hk,device="cuda",dtype=torch.bfloat16)*(8 if extreme else .75)).requires_grad_()
    idx=torch.linspace(0,length-1,queries,device="cuda").long().view(1,queries).expand(b, -1).contiguous()
    if queries>2:idx[:,1]=0  # duplicate first row, with many all-future partitions
    inputs=(q,k,lin,f,r)
    def actual_call(xs):
        q,k,lin,f,r=xs
        op = torch.ops.ark.fused_aux_log_v2_aggregate if aggregate else torch.ops.ark.fused_aux_log_v2_fwd
        return op(q,k,lin,f,r,idx,d**-.5,.5)
    actual=actual_call(inputs)
    grads=torch.autograd.grad(actual[0].mean(),inputs)
    expected_count=(r<=0).sum((1,2)).float()
    assert torch.equal(actual[5],expected_count)
    if aggregate:
        assert torch.equal(actual[6], torch.full_like(actual[6],length*hk))
    again=actual_call(inputs)
    for x,y in zip(actual,again):assert torch.equal(x,y)
    def reference(low):
        xs=tuple(x.detach().to(x.dtype if low else torch.float64).requires_grad_() for x in inputs)
        q,k,lin,f,r=xs
        work=torch.float32 if low else torch.float64
        qs=q[:,idx[0]].reshape(b,queries,hk,groups,d)
        att=torch.einsum("bqhgd,bthd->bqthg",qs,k).to(work)/math.sqrt(d)
        if low:att=att.to(torch.bfloat16).float()
        f=f.repeat_interleave(groups,-1) if kv_decay else f
        f=f.reshape(b,length,hk,groups).to(work)
        decay=f[:,idx[0]].unsqueeze(2)-f.unsqueeze(1)
        causal=torch.arange(length,device=q.device)[None,None,:,None,None]<=idx[:,:,None,None,None]
        att=torch.where(causal,att+decay,-float("inf"))
        linear=torch.where(causal,lin.to(work)+decay,-float("inf"))
        rr=r.to(work)
        ps=rr.sigmoid()
        pl=(-rr).sigmoid()
        loss=_reference_loss("mix_vs_quadratic_KL",ps[:,None,:,:,None],pl[:,None,:,:,None],att,linear)
        return loss,torch.autograd.grad(loss,xs)
    want,want_grads=reference(False)
    base,base_grads=reference(True)
    precision_policy.assert_close(actual[0].mean().double(),want,baseline=base.double(),kind="forward")
    for name,got,expected,baseline in zip(("q","k","linear","decay","router"),grads,want_grads,base_grads):
        assert torch.isfinite(got).all(),name
        precision_policy.assert_close(got.double(),expected,baseline=baseline.double(),kind="backward",msg=lambda detail,name=name:f"{name}: {detail}")


@triton.jit(do_not_specialize=["N_ELEMENTS"])
def _single_log_feature_kernel(preactivation, out, N_ELEMENTS, FEATURE_CODE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    present = offsets < N_ELEMENTS
    value = tl.load(preactivation + offsets, present, 0.0).to(tl.float32)
    tl.store(out + offsets, _log_feature(value, FEATURE_CODE), present)


def _materialize_log_feature(
    preactivation: torch.Tensor,
    feature_code: int,
) -> torch.Tensor:
    """Construct canonical FP32 log-features once with the kernel arithmetic."""

    source = preactivation.detach().contiguous()
    result = torch.empty_like(
        source,
        dtype=torch.float32,
        memory_format=torch.contiguous_format,
    )
    block = 1024
    _single_log_feature_kernel[
        (host_cdiv(source.numel(), block),)
    ](
        source,
        result,
        N_ELEMENTS=source.numel(),
        FEATURE_CODE=int(feature_code),
        BLOCK=block,
        num_warps=4,
    )
    return result


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("feature_code", [0, 1])
@pytest.mark.parametrize("strided", [False, True])
def test_paired_feature_preparation_preserves_canonical_values(dtype, feature_code, strided):
    torch.manual_seed(571)
    width=256 if strided else 128
    q=torch.randn(1,5,2,3,width,device="cuda",dtype=dtype)
    k=torch.randn(1,513,2,1,width,device="cuda",dtype=dtype)
    q[...,0]=torch.finfo(dtype).max
    q[...,2]=-torch.finfo(dtype).max
    q[...,4]=float("nan")
    k[...,0]=float("inf")
    if strided:q,k=q[...,::2],k[...,::2]
    for source,got in zip((q,k),_materialize_log_feature_pair(q,k,feature_code)):
        expected=_materialize_log_feature(source,feature_code)
        # Canonical feature representation is bit-exact across scheduling.
        absent=expected.isnan()
        assert torch.equal(got.isnan(),absent)
        assert torch.equal(got[~absent],expected[~absent])
