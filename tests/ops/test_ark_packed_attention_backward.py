"""Packed-attention backward partitions, scratch ownership and gradient reductions."""

import pytest
import torch
from fla.ops.ark.packed_forgetting_attention import packed_causal as tc
from tests.ops.packed_attention_reference import bounded_attention_reference as reference
from tests.ops.test_packed_attention_bounds import test_bounded_prefill_reference_vjp as _bounded
from fla.ops.ark.packed_forgetting_attention.packed_causal import packed_causal_attention
from contextlib import nullcontext
from tests.ops.packed_attention_reference import packed_attention_reference
from fla.ops.ark.packed_forgetting_attention.packed_causal import _reduce_query_parts
import triton
import triton.language as tl
from fla.ops.ark.packed_forgetting_attention.packed_causal import _key_partition_bounds

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')

# Tall sparse query splits

# All numerical tests, including future additions, must honor --precision.

@pytest.mark.parametrize('decay', [False, True])
@pytest.mark.parametrize('length', [1023, 1024, 1025, 4095, 4096, 4097])
@pytest.mark.parametrize('live_count', [0, 1, 33])
def test_sparse_query_partition_gradients(length, live_count, decay, precision_policy, *, width=128, batch=1, kv_heads=2, last_head_only=False, shared_positions=False):
    torch.manual_seed(872)
    b, h, hk, d = batch, 5 * kv_heads, kv_heads, width
    q = torch.randn(b, length, h, d, device='cuda', dtype=torch.bfloat16).requires_grad_()
    k = torch.randn(b, length, hk, d, device='cuda', dtype=torch.bfloat16).requires_grad_()
    v = torch.randn_like(k, requires_grad=True)
    gate = (-torch.rand(b, length, hk, device='cuda') * .01).cumsum(1).requires_grad_()
    idx = torch.full((b, length, hk), -1, device='cuda', dtype=torch.int64)
    if live_count:
        idx[:, :live_count] = torch.linspace(0, length-1, live_count, device='cuda').long().view(1,live_count,1)
    nv = torch.full((b,hk), live_count, device='cuda', dtype=torch.int32)
    # One empty head exercises early returns and zeroed partial buffers.
    nv[0,0] = 0; idx[0,:,0] = -1
    if last_head_only:
        nv.zero_()
        nv[-1,-1] = live_count
        idx.masked_fill_(torch.arange(length,device='cuda')[None,:,None] >= nv[:,None,:], -1)
    pos = torch.zeros(b,1 if shared_positions else h,device='cuda',dtype=torch.int32)
    inputs = (q,k,v) + ((gate,) if decay else ())
    # A singleton's shared-decay reduction can have the same FP32 error
    # in both eager paths, so use FP64 to resolve the baseline-budget error budget.
    ref_dtype = torch.float64 if decay and live_count == 1 else torch.float32
    refs = tuple(x.detach().to(ref_dtype).requires_grad_() for x in inputs)
    low = tuple(x.detach().clone().requires_grad_() for x in inputs)
    # Trim only the independent oracle's padded capacity, preserving its
    # gradient to the complete input tensors through autograd slicing.
    count = max(1,live_count)
    def ref(xs):
        expanded_gate = xs[3].repeat_interleave(h//hk,dim=-1) if decay else None
        return reference(xs[0],xs[1][:,:count],xs[2][:,:count],idx[:,:count],pos.expand(b,h),expanded_gate)
    expected, baseline = ref(refs), ref(low)
    actual = tc.packed_causal_attention(q,k,v,key_idx=idx,q_pos_start=pos,n_valid=nv,logf_cumsum=gate if decay else None,scaling=d**-.5)
    cotangents = (torch.randn_like(actual[0], dtype=torch.bfloat16), torch.randn_like(actual[1]))
    assert actual[0].dtype == cotangents[0].dtype
    want_grads = torch.autograd.grad(expected,refs,cotangents)
    low_grads = torch.autograd.grad(baseline,low,cotangents)
    grads = torch.autograd.grad(actual,inputs,cotangents,retain_graph=True)
    for a,r,lp,kind in zip((*actual,*grads),(*expected,*want_grads),(*baseline,*low_grads),('forward','log',*('backward',)*len(inputs))):
        finite = torch.isfinite(r)
        assert torch.equal(torch.isneginf(a),torch.isneginf(r))
        if finite.any():
            try:
                precision_policy.assert_close(a.double()[finite],r[finite],baseline=lp[finite],kind=kind)
            except AssertionError as error:
                raise AssertionError(f"{kind}, shape={a.shape}: {error}") from error
    # FA-style FP32 atomic dQ accumulation is numerically repeatable, not
    # bitwise deterministic. Check each replay against the independent oracle,
    # never just against the first result; stale accumulation must still fail.
    # dK/dV may also use FP32 atomics; retain exact repeatability for decay.
    for repeat in range(3):
        again = torch.autograd.grad(actual, inputs, cotangents, retain_graph=repeat < 2)
        for index, (a, previous, reference_grad, low_grad) in enumerate(
            zip(again, grads, want_grads, low_grads)
        ):
            precision_policy.assert_close(a, reference_grad, baseline=low_grad, kind="backward")
            if index >= 3:
                assert torch.equal(a, previous)
        empty_heads = (nv == 0).repeat_interleave(h // hk, dim=-1)
        assert torch.count_nonzero(again[0].transpose(1, 2)[empty_heads]) == 0


def test_d64_query_partition_gradients(precision_policy):
    # The existing two-partition schedule keeps its initialized merge arena.
    test_sparse_query_partition_gradients(4097, 33, True, precision_policy, width=64)


@pytest.mark.parametrize("length", [4095, 4096, 4097])
def test_d64_single_live_key_partition_gradients(length, precision_policy):
    # A padded singleton must retain its exact softmax derivative on both
    # sides of the D64 split-query schedule boundary.
    test_sparse_query_partition_gradients(length, 1, True, precision_policy, width=64)


@pytest.mark.parametrize("live_count", [2047, 2048, 2049])
def test_d128_density_boundary_gradients(live_count, precision_policy):
    # Exercise both sides of the GPU-side partition decision with an empty
    # head alongside the live head. Check every output/gradient against the
    # independent oracle and repeat backward to catch stale merge partials.
    test_sparse_query_partition_gradients(4096, live_count, True, precision_policy)

@pytest.mark.parametrize("batch,live_count", [(2,33),(2,2047),(2,2048),(2,2049),(3,33)])
def test_d128_batch_partition_boundary(batch, live_count, precision_policy):
    # Only the last KV head has keys: the density decision must inspect the
    # second batch as well. B3 also checks the guard's unsplit side.
    test_sparse_query_partition_gradients(
        4096, live_count, True, precision_policy, batch=batch, kv_heads=4,
        last_head_only=True,
    )


@pytest.mark.parametrize("length", [65, 4096])
@pytest.mark.parametrize("live_count", [0, 1, 33])
def test_shared_position_decay_query_partition_gradients(length, live_count, precision_policy):
    # Shared query positions permit combining KV-head decay contributions in
    # fixed order. Keep independent precision and exact decay-repeat checks.
    test_sparse_query_partition_gradients(
        length, live_count, True, precision_policy, shared_positions=True,
    )


# Tall scratch initialization

# All numerical tests, including future additions, must honor --precision.

@pytest.fixture
def poison_empty(monkeypatch):
    original = torch.empty
    allocations = []
    def allocate(*args, **kwargs):
        result = original(*args, **kwargs)
        if result.is_cuda and result.is_floating_point() and result.numel():
            result.fill_(float("nan"))
            allocations.append(result.numel())
        return result
    monkeypatch.setattr(torch, "empty", allocate)
    yield
    assert allocations, "The test must exercise uninitialized scratch allocations"

@pytest.mark.parametrize("length,width,live", [
    (65, 128, 0), (65, 128, 33), (1024, 128, 1),
    (4096, 128, 33), (4096, 64, 33), (4097, 128, 1),
])
@pytest.mark.parametrize("decay", [False, True])
def test_poisoned_sparse_scratch(length, width, live, decay, poison_empty, precision_policy):
    # Covers unsplit and 2/4/8-partition schedules, capacity padding, empty
    # heads, repeated backward, and sentinel values in all unwritten slots.
    test_sparse_query_partition_gradients(length, live, decay, precision_policy, width=width)

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_poisoned_offset_scratch(dtype, poison_empty, precision_policy):
    # Per-head query offsets leave gate-gradient slots outside the query
    # interval: these must be zero before the key-side atomic scatter.
    _bounded(dtype, "mixed", True, True, precision_policy,
             shape=(2, 33, 65, 4, 2, 64, 64))


# Tall atomic finalize

# All numerical checks, including future cases, must use the selected precision policy.
@pytest.mark.parametrize("width", [128, 129], ids=["d128", "d129"])
@pytest.mark.parametrize("length", [4095, 4096, 4097])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("decay", [False, True])
def test_partial_finalize_mixed_output_tile(width, length, dtype, decay, poison_empty, precision_policy):
    torch.manual_seed(629)
    # NK/NV are deliberately not tile-aligned: one reduction block spans
    # K, V and decay, whose partial counts can differ.
    q = torch.randn(1, length, 3, 2 * width, device="cuda", dtype=dtype)[..., ::2].requires_grad_()
    k = torch.randn(1, 5, 1, 2 * width, device="cuda", dtype=dtype)[..., ::2].requires_grad_()
    v = torch.randn(1, 5, 1, 18, device="cuda", dtype=dtype)[..., ::2].requires_grad_()
    pos = torch.tensor([[0, 2, 5]], device="cuda", dtype=torch.int32)
    idx = torch.tensor([0, 1, length // 2, length - 1, length + 3], device="cuda").view(1, 5, 1)
    count = torch.full((1, 1), 5, device="cuda", dtype=torch.int32)
    gate = (-torch.rand(1, length + 8, 3, device="cuda") * .001).cumsum(1).requires_grad_()
    inputs = (q, k, v, gate) if decay else (q, k, v)
    high = tuple(x.detach().double().requires_grad_() for x in inputs)
    low = tuple(x.detach().clone().requires_grad_() for x in inputs)
    expected = reference(*high[:3], idx, pos, high[3] if decay else None)
    baseline = reference(*low[:3], idx, pos, low[3] if decay else None)
    actual = packed_causal_attention(q, k, v, key_idx=idx, q_pos_start=pos,
                                    n_valid=count, logf_cumsum=gate if decay else None,
                                    scaling=width ** -.5)
    cotangents = tuple(torch.randn_like(x) for x in actual)
    want = torch.autograd.grad(expected, high, cotangents)
    low_grad = torch.autograd.grad(baseline, low, cotangents)
    for repeat in range(3):
        gradients = torch.autograd.grad(actual, inputs, cotangents, retain_graph=repeat < 2)
        for a, r, lp in zip(gradients, want, low_grad):
            precision_policy.assert_close(a, r, baseline=lp, kind="backward")


# Tall backward reuse

# Numerical checks, including future additions, must honor --precision.

@pytest.mark.parametrize("length,live,group,decay", [
    (4095, [0, 1, 511, 513], 2, "kv"),
    (4096, [0, 1, 512, 513], 2, "q"),
    (4097, [0, 33, 512, 513], 2, "none"),
    (4096, [0, 1, 4080, 4096], 1, "kv"),
])
def test_mixed_head_partition_ownership(length, live, group, decay, precision_policy):
    torch.manual_seed(8721)
    b,hk,d=1,4,128
    h=hk*group
    q=torch.randn(b,length,h,d,device="cuda",dtype=torch.bfloat16).requires_grad_()
    k=torch.randn(b,length,hk,d,device="cuda",dtype=torch.bfloat16).requires_grad_()
    v=torch.randn_like(k,requires_grad=True)
    pos=(torch.arange(h,device="cuda",dtype=torch.int32)*3).view(1,h)
    gate=(-torch.rand(b,length+3*h,hk if decay=="kv" else h,device="cuda")*.01).cumsum(1).requires_grad_()
    idx=torch.full((b,length,hk),-1,device="cuda",dtype=torch.int64)
    nv=torch.tensor([live],device="cuda",dtype=torch.int32)
    for head,count in enumerate(live):
        if count:
            # One head's retained keys all lie late in the sequence.
            first=length//2 if head==1 else 0
            idx[0,:count,head]=torch.linspace(first,length-1,count,device="cuda").long()
    keys=torch.where(torch.arange(length,device="cuda")[None,:,None]<nv[:,None,:],idx,torch.iinfo(idx.dtype).max)
    queries=pos[:,:,None].long()+torch.arange(length,device="cuda")
    counts=torch.searchsorted(keys.transpose(1,2).repeat_interleave(group,1).contiguous(),queries.contiguous(),right=True).transpose(1,2).contiguous().int()
    inputs=(q,k,v)+((gate,) if decay!="none" else ())
    refs=tuple(x.detach().double().requires_grad_() for x in inputs)
    low=tuple(x.detach().clone().requires_grad_() for x in inputs)
    cap=max(live)
    def ref(xs):
        log=xs[3].repeat_interleave(group,-1) if decay=="kv" else xs[3] if decay=="q" else None
        return reference(xs[0],xs[1][:,:cap],xs[2][:,:cap],idx[:,:cap],pos,log)
    expected=ref(refs);baseline=ref(low)
    actual=tc.packed_causal_attention(q,k,v,key_idx=idx,q_pos_start=pos,n_valid=nv,logf_cumsum=gate if decay!="none" else None,scaling=d**-.5,causal_counts=counts)
    cotangents=tuple(torch.randn_like(x) for x in actual)
    want=torch.autograd.grad(expected,refs,cotangents)
    low_grads=torch.autograd.grad(baseline,low,cotangents)
    grads=torch.autograd.grad(actual,inputs,cotangents,retain_graph=True)
    for a,r,lp,kind in zip((*actual,*grads),(*expected,*want),(*baseline,*low_grads),("forward","log",*("backward",)*len(inputs))):
        assert not torch.isnan(r).any()
        assert torch.equal(torch.isneginf(a),torch.isneginf(r))
        mask=torch.isfinite(r)
        if mask.any():precision_policy.assert_close(a.double()[mask],r[mask],baseline=lp[mask],kind=kind)
    # Atomic dQ may change its final bits with CTA scheduling. Every repeat
    # must meet the unchanged selected policy against the independent oracle.
    # dK/dV can also use FP32 atomics; decay remains exactly repeatable.
    for repeat in range(3):
        again = torch.autograd.grad(actual, inputs, cotangents, retain_graph=repeat < 2)
        for index, (a, previous, reference_grad, low_grad) in enumerate(
            zip(again, grads, want, low_grads)
        ):
            precision_policy.assert_close(a, reference_grad, baseline=low_grad, kind="backward")
            if index >= 3:
                assert torch.equal(a, previous)
        empty_heads = (nv == 0).repeat_interleave(group, dim=-1)
        assert torch.count_nonzero(again[0].transpose(1, 2)[empty_heads]) == 0

@pytest.mark.parametrize("mode", ["grad", "constant", "no_grad", "inference"])
def test_causal_counts_not_saved_by_backward(mode):
    q=torch.randn(1,33,2,32,device="cuda",requires_grad=mode!="constant")
    k=torch.randn(1,33,1,32,device="cuda",requires_grad=mode!="constant")
    v=torch.randn_like(k,requires_grad=mode!="constant")
    idx=torch.arange(33,device="cuda").view(1,33,1)
    counts=torch.arange(1,34,device="cuda",dtype=torch.int32).view(1,33,1)
    saved=[]
    def pack(x):
        saved.append(x.data_ptr())
        return x
    context=torch.no_grad() if mode=="no_grad" else torch.inference_mode() if mode=="inference" else nullcontext()
    with context,torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):
        out=tc.packed_causal_attention(q,k,v,key_idx=idx,q_pos_start=torch.zeros(1,device="cuda",dtype=torch.int32),n_valid=torch.full((1,1),33,device="cuda",dtype=torch.int32),causal_counts=counts,scaling=32**-.5)
    # Structural lifetime contract; no numerical tolerance is involved.
    assert counts.data_ptr() not in saved
    if mode=="grad":torch.autograd.grad(out,(q,k,v),tuple(torch.ones_like(x) for x in out))


def test_compiled_causal_counts_vjp(precision_policy):
    torch.manual_seed(513)
    q=torch.randn(1,129,4,32,device="cuda",dtype=torch.bfloat16).requires_grad_()
    k=torch.randn(1,33,2,32,device="cuda",dtype=torch.bfloat16).requires_grad_()
    v=torch.randn_like(k,requires_grad=True)
    gate=(-torch.rand(1,140,4,device="cuda")*.01).cumsum(1).requires_grad_()
    idx=torch.arange(0,129,4,device="cuda").view(1,33,1).expand(1,33,2).contiguous()
    pos=torch.tensor([[0,1,2,3]],device="cuda",dtype=torch.int32)
    counts=((torch.arange(129,device="cuda")[None,:,None]+pos[:,None,:])//4+1).clamp_max(33).int()
    nv=torch.full((1,2),33,device="cuda",dtype=torch.int32)
    def call(q,k,v,gate):
        return tc.packed_causal_attention(q,k,v,key_idx=idx,q_pos_start=pos,n_valid=nv,logf_cumsum=gate,causal_counts=counts,scaling=32**-.5)
    actual=torch.compile(call,fullgraph=True)(q,k,v,gate)
    inputs=(q,k,v,gate)
    refs=tuple(x.detach().double().requires_grad_() for x in inputs)
    low=tuple(x.detach().clone().requires_grad_() for x in inputs)
    expected=reference(*refs[:3],idx,pos,refs[3])
    baseline=reference(*low[:3],idx,pos,low[3])
    cotangents=tuple(torch.randn_like(x) for x in actual)
    grads=torch.autograd.grad(actual,inputs,cotangents)
    want=torch.autograd.grad(expected,refs,cotangents)
    low_grads=torch.autograd.grad(baseline,low,cotangents)
    for a,r,lp,kind in zip((*actual,*grads),(*expected,*want),(*baseline,*low_grads),("forward","log",*("backward",)*4)):
        precision_policy.assert_close(a.double(),r,baseline=lp,kind=kind)


# Tall decay finalize

@pytest.mark.parametrize("group", [1, 2, 3, 4, 5, 8, 9, 16])
@pytest.mark.parametrize("shared", [False, True])
def test_decay_finalize_ownership(group, shared, precision_policy, *, query_length=33, width=16, strided=False):
    torch.manual_seed(714)
    b, t, tq, hk, d = 2, max(67, query_length + 5), query_length, 3, width
    hq = hk * group
    q = torch.randn(b, tq, hq, d, device="cuda")
    k = torch.randn(b, 1, hk, d, device="cuda")
    v = torch.randn_like(k)
    gate = -torch.rand(b, t, hk if shared else hq, device="cuda").cumsum(1)
    if strided:
        gate = gate.transpose(1, 2).contiguous().transpose(1, 2)
        assert not gate.is_contiguous()
    nv = torch.tensor([[0, 1, 1], [1, 1, 0]], device="cuda", dtype=torch.int32)
    keys = torch.tensor([[[-1, 7, 13]], [[11, 17, -1]]], device="cuda", dtype=torch.int64)
    pos = torch.arange(hq, device="cuda", dtype=torch.int32).remainder(5).expand(b, hq).contiguous()
    gl = torch.randn(b, tq, hq, device="cuda")
    gradients = []
    for dtype in (torch.float64, torch.float32):
        source = gate.to(dtype).detach().requires_grad_()
        _, log = packed_attention_reference(q.to(dtype), k.to(dtype), v.to(dtype),
            key_idx=keys, n_valid=nv, q_pos_start=pos, logf_cumsum=source, scaling=d**-.5)
        gradients.append(torch.autograd.grad(log, source, gl.to(dtype))[0])
    for _ in range(2):
        source = gate.detach().requires_grad_()
        _, log = tc.packed_causal_attention(q, k, v, key_idx=keys, n_valid=nv,
            q_pos_start=pos, logf_cumsum=source, scaling=d**-.5)
        actual = torch.autograd.grad(log, source, gl)[0]
        assert torch.isfinite(actual).all()
        precision_policy.assert_close(actual.double(), gradients[0], baseline=gradients[1].double(), kind="backward")


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("query_length", [65, 4097])
def test_decay_finalize_query_tiles(query_length, shared, precision_policy):
    # Cross a query tile and the D64 split-query launch boundary. Residuals
    # must survive both reductions and nonuniform per-head query offsets.
    test_decay_finalize_ownership(
        5, shared, precision_policy, query_length=query_length, width=64,
    )


@pytest.mark.parametrize("shared", [False, True])
def test_decay_finalize_strided_timeline(shared, precision_policy):
    test_decay_finalize_ownership(5, shared, precision_policy, strided=True)



@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("query_length,width", [(65, 16), (4097, 64)])
@pytest.mark.parametrize("live_keys", [1, 2])
def test_bf16_decay_finalize_with_output_cotangent(shared, query_length, width, live_keys, precision_policy):
    torch.manual_seed(714)
    b, hq, hk = 2, 15, 3
    q = torch.randn(b, query_length, hq, width, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, live_keys, hk, width, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    decay = (-torch.rand(b, query_length + 5, hk if shared else hq, device="cuda") * .01).cumsum(1)
    indices = torch.tensor(
        [[[-1, 7, 13], [-1, 15, 20]], [[11, 17, 19], [22, 26, 31]]],
        device="cuda", dtype=torch.int64,
    )[:, :live_keys].contiguous()
    counts = (indices >= 0).sum(dim=1, dtype=torch.int32)
    positions = torch.arange(hq, device="cuda", dtype=torch.int32).remainder(5).expand(b, hq).contiguous()
    inputs = tuple(x.requires_grad_() for x in (q, k, v, decay))
    out, log_mass = tc.packed_causal_attention(
        q, k, v, key_idx=indices, n_valid=counts, q_pos_start=positions,
        logf_cumsum=decay, scaling=width**-.5,
    )
    assert out.dtype == torch.bfloat16
    assert log_mass.dtype == torch.float32
    do, dl = torch.randn_like(out), torch.randn_like(log_mass)
    empty = torch.isneginf(log_mass)
    assert empty.any() and (~empty).any()
    assert torch.count_nonzero(out[empty]) == 0
    empty_cotangents = (do.masked_fill(~empty[..., None], 0), dl.masked_fill(~empty, 0))
    empty_grads = torch.autograd.grad((out, log_mass), inputs, empty_cotangents, retain_graph=True)
    assert all(torch.count_nonzero(grad) == 0 for grad in empty_grads)
    actual = torch.autograd.grad((out, log_mass), decay, (do, dl))[0]
    assert actual.dtype == torch.float32

    def eager_decay_gradient(dtype):
        qq, kk, vv = (x.detach().to(dtype) for x in (q, k, v))
        gate = decay.detach().to(torch.float64 if dtype == torch.float64 else torch.float32).requires_grad_()
        expanded_gate = gate.repeat_interleave(hq // hk, dim=-1) if shared else gate
        mean, log = reference(qq, kk, vv, indices, positions, expanded_gate)
        return torch.autograd.grad((mean, log), gate, (do.to(mean.dtype), dl.to(log.dtype)))[0]

    precision_policy.assert_close(
        actual.double(), eager_decay_gradient(torch.float64),
        baseline=eager_decay_gradient(torch.bfloat16).double(), kind="backward",
    )


# Tall masked parts

# All numerical comparisons honor the selected --precision policy.
@pytest.mark.parametrize("tk,dense,has_log",[(1,False,True),(17,False,True),(17,True,True),(17,False,False)])
def test_masked_partial_ownership(tk,dense,has_log,precision_policy):
 b,hk,hq,d,dv,parts=2,2,6,16,32,8
 backing=torch.zeros((b,hk*2),device="cuda",dtype=torch.int32)
 nv=backing[:,::2];nv[0,1]=1;nv[1,0]=tk if dense else min(3,tk)
 nk=b*tk*hk*d;vcount=b*tk*hk*dv;pc=b*hq*tk*(2 if tk==1 else 1) if has_log else 1
 km=(torch.arange(tk,device="cuda")[None,:,None]<nv[:,None,:]).unsqueeze(-1).expand(b,tk,hk,d).reshape(-1)
 vm=(torch.arange(tk,device="cuda")[None,:,None]<nv[:,None,:]).unsqueeze(-1).expand(b,tk,hk,dv).reshape(-1)
 pm=(torch.arange(tk,device="cuda")[None,None,:]<nv.repeat_interleave(hq//hk,1)[:,:,None]).reshape(-1).repeat(2 if tk==1 else 1) if has_log else torch.zeros(1,device="cuda",dtype=torch.bool)
 live=torch.cat((km,vm,pm));total=nk+vcount+pc
 arena=torch.full((parts,total),float("nan"),device="cuda")
 # The unified merge consumes the explicit number of producer partitions.
 # Keep excess capacity poisoned to verify that unused partitions stay unread.
 count=1 if tk>1 and dense else parts
 expected=torch.zeros(total,device="cuda")
 for part in range(count):
  vals=(torch.arange(total,device="cuda")%7+part).float();arena[part,live]=vals[live];expected+=torch.where(live,vals,0.)
 outputs=[torch.full((n,),float("nan"),device="cuda") for n in (nk,vcount,pc)]
 _reduce_query_parts[((total+255)//256,)](arena,*outputs,nk,vcount,pc,256,PART_COUNT=count,num_warps=4,N_VALID=nv,TK=tk,HK=hk,HQ=hq,D=d,DV_DIM=dv,BHK=b*hk,SNV0=nv.stride(0),SNV1=nv.stride(1),HAS_LOGF=has_log)
 actual=torch.cat(outputs)
 assert torch.isfinite(actual).all()
 assert torch.count_nonzero(actual[~live])==0
 precision_policy.assert_close(actual.double(),expected.double(),baseline=expected,kind="backward")

@pytest.mark.parametrize("per_head_position", [False, True])
@pytest.mark.parametrize("fetch", [1, 3, 4, 8])
def test_causal_partial_prefix(per_head_position, fetch, precision_policy):
    """Skip only leading zero groups, including head offsets and uneven fetches."""
    torch.manual_seed(913)
    tq, tk, hq, d, count = 128, 8, 2, 16, 8
    keys = torch.tensor([0, 31, 32, 63, 64, 95, 96, 127], device="cuda", dtype=torch.int64).view(1, tk, 1)
    positions = torch.tensor([[0, 17]] if per_head_position else [[0]], device="cuda", dtype=torch.int32)
    valid = torch.full((1, 1), tk, device="cuda", dtype=torch.int32)
    nk = tk * d
    np = hq * tk
    arena = torch.randn(count, 2 * nk + np, device="cuda")
    for part in range(count):
        end = min(tq, (part // hq + 1) * 32)
        pos = positions[0, part % hq if per_head_position else 0]
        support = keys.flatten() < pos + end
        mask = torch.cat([support.repeat_interleave(d), support.repeat_interleave(d), support.repeat(hq)])
        arena[part].masked_fill_(~mask, 0)
    common = dict(PART_COUNT=count, N_VALID=valid, TK=tk, HK=1, HQ=hq, D=d, DV_DIM=d,
                  BHK=1, SNV0=1, SNV1=1, HAS_LOGF=True, G=hq, FETCH=fetch, num_warps=4)
    results = []
    for metadata in ({}, dict(KEY_IDX=keys, QPOS=positions, TQ=tq, BQ=32, SQ0=positions.stride(0),
                              SQ1=1 if per_head_position else 0, SK0=keys.stride(0), SK1=1, SK2=1)):
        outputs = [torch.empty(n, device="cuda") for n in (nk, nk, np)]
        _reduce_query_parts[((2 * nk + np + 15) // 16,)](arena, *outputs, nk, nk, np, 16, **common, **metadata)
        results.append(torch.cat(outputs))
    # Omitting initial exact zeros must not change deterministic merge rounding.
    assert torch.equal(*results)
    precision_policy.assert_close(results[1], arena.double().sum(0), baseline=arena.sum(0), kind="backward")


# Packed key partition boundaries

# Numerical checks, including future additions, must honor --precision.

@pytest.mark.parametrize("length,width,live", [
    (1025, 64, 511), (1025, 64, 512), (1025, 64, 513),
    (4096, 128, 511), (4096, 128, 512), (4096, 128, 513),
    (8192, 128, 1023), (8192, 128, 1024), (8192, 128, 1025),
])
def test_key_partition_span_boundary(length, width, live, poison_empty, precision_policy):
    # Crossing eight key tiles expands the span and leaves trailing partitions
    # empty. Poisoned scratch, an empty head, and repeated backward check that
    # the producer and merge agree about which entries were actually written.
    test_sparse_query_partition_gradients(length, live, True, precision_policy, width=width)


@triton.jit
def _bounds_probe(C, START, END, PARTS: tl.constexpr, BK: tl.constexpr,
                  SINGLE: tl.constexpr, WIDE: tl.constexpr):
    row = tl.program_id(0)
    part = tl.arange(0, PARTS)
    count = tl.load(C + row)
    first, last = _key_partition_bounds(count, part, PARTS, BK, SINGLE, WIDE)
    tl.store(START + row * PARTS + part, first)
    tl.store(END + row * PARTS + part, last)


@pytest.mark.parametrize("parts,bk", [(1, 32), (2, 64), (8, 64), (8, 128)])
@pytest.mark.parametrize("wide,single", [(False, True), (False, False), (True, False)])
def test_key_partition_integer_bounds(parts, bk, wide, single):
    counts = [0, 1, parts * bk - 1, parts * bk]
    if not single:
        counts += [parts * bk + 1, 8193]
    if wide:
        counts += [2**31 - 513, 2**31 - 1]
    c = torch.tensor(counts, device="cuda", dtype=torch.int32)
    first = torch.empty((len(counts), parts), device="cuda", dtype=torch.int64)
    last = torch.empty_like(first)
    _bounds_probe[(len(counts),)](c, first, last, parts, bk, single, wide)
    expected_first, expected_last = [], []
    for count in counts:
        span = bk if single else ((count + parts * bk - 1) // (parts * bk)) * bk
        expected_first.append([part * span for part in range(parts)])
        expected_last.append([min(count, (part + 1) * span) for part in range(parts)])
    # Integer ownership is exact and independent of floating-point precision policy.
    assert first.cpu().tolist() == expected_first
    assert last.cpu().tolist() == expected_last
