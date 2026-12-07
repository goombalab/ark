"""Packed attention scheduling."""

import pytest
import torch
from fla.ops.ark.packed_forgetting_attention import packed_causal as tc
from tests.ops.packed_attention_reference import bounded_attention_reference as reference
from tests.ops.packed_attention_reference import check_bounded_prefill_reference_vjp as bounded_reference_vjp


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("length", [15, 16, 17, 31, 32, 33])
@pytest.mark.parametrize("width", [65, 96, 128])
def test_query_tile_edges(length, width, precision_policy):
    # D65/T33 exposes lost score-cotangent bits when the dot is rounded
    # before subtracting the row normalization; both dQ and dK need those bits.
    bounded_reference_vjp(torch.float32, "mixed", True, True, precision_policy,
                          shape=(2, length, 65, 4, 2, width, width))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(2, 1024, 1024, 16, 4, 128), (1, 4096, 512, 4, 2, 64)])
def test_dkdv_grid_reference(dtype, shape, precision_policy):
    torch.manual_seed(17)
    b, t, tk, h, hk, d = shape
    q = torch.randn(b, t, h, d, device="cuda", dtype=dtype).requires_grad_()
    k = torch.randn(b, tk, hk, d, device="cuda", dtype=dtype).requires_grad_()
    v = torch.randn_like(k, requires_grad=True)
    lc = (-torch.rand(b, t, h, device="cuda") * .01).cumsum(1).requires_grad_()
    idx = torch.arange(tk, device="cuda").view(1, tk, 1).expand(b, tk, hk).contiguous()
    pos = torch.zeros(b, h, device="cuda", dtype=torch.int32)
    nv = torch.full((b, hk), tk, device="cuda", dtype=torch.int32)
    inputs = (q, k, v, lc)
    ref_dtype = torch.float32 if dtype == torch.bfloat16 else torch.float64
    refs = tuple(x.detach().to(ref_dtype).requires_grad_() for x in inputs)
    low = tuple(x.detach().clone().requires_grad_() for x in inputs)
    expected = reference(*refs[:3], idx, pos, refs[3])
    baseline = reference(*low[:3], idx, pos, low[3])
    actual = tc.packed_causal_attention(q, k, v, key_idx=idx, q_pos_start=pos,
        n_valid=nv, logf_cumsum=lc, scaling=d**-.5)
    cotangents = tuple(torch.randn_like(x) for x in actual)
    want_grads = torch.autograd.grad(expected, refs, cotangents)
    low_grads = torch.autograd.grad(baseline, low, cotangents)
    actual_grads = torch.autograd.grad(actual, inputs, cotangents)
    for a, r, lp, kind in zip((*actual, *actual_grads), (*expected, *want_grads),
                             (*baseline, *low_grads), ("forward", "log", *("backward",) * 4)):
        precision_policy.assert_close(a.double(), r, baseline=lp, kind=kind)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_long_history_query_splitting(dtype, precision_policy):
    # H100 dispatch uses two query partitions at this boundary. Empty and
    # partially populated KV heads also exercise the partial-buffer reduction.
    bounded_reference_vjp(dtype, "mixed", False, True, precision_policy,
                          shape=(2, 4096, 65, 4, 2, 64, 64))


@pytest.mark.parametrize('dtype,d,dv,q', [(torch.bfloat16,64,64,128), (torch.bfloat16,128,128,64), (torch.bfloat16,32,64,64), (torch.float16,64,64,64), (torch.float32,64,64,64)])
def test_h100_guard(monkeypatch, dtype, d, dv, q):
    monkeypatch.setattr(tc, '_packed_attention_device_profile', lambda device: 'H100')
    meta = tc._packed_attention_fwd_launch_meta(device=torch.device('cuda'), block_d=d, block_dv=dv, dtype=dtype)
    assert (meta['BLOCK_Q'], meta['BLOCK_K']) == (q, 64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('length', [1, 63, 64, 65, 127, 128, 129, 257])
@pytest.mark.parametrize('forgetting', [False, True])
@pytest.mark.parametrize('dims', [(64,64), (63,47)])
def test_query_tile_forward_and_vjp(monkeypatch, length, forgetting, dims, precision_policy):
    if 'H100' not in torch.cuda.get_device_name():
        pytest.skip('H100 launch change')
    torch.manual_seed(7192)
    d, dv = dims
    hq, hk, tk = 4, 2, 173
    q = torch.randn(1,length,hq,d*2,device='cuda',dtype=torch.bfloat16)[...,::2].requires_grad_()
    k = torch.randn(1,tk,hk,d*2,device='cuda',dtype=torch.bfloat16)[...,::2].requires_grad_()
    v = torch.randn(1,tk,hk,dv*2,device='cuda',dtype=torch.bfloat16)[...,::2].requires_grad_()
    logf = (-torch.rand(1,max(2*tk+10,length+10),hq,device='cuda')*.1).cumsum(1).requires_grad_()
    start = torch.full((1,hq),7,device='cuda',dtype=torch.int32)
    original = tc._packed_attention_fwd_launch_meta
    def old(**kw):
        meta = original(**kw)
        meta['BLOCK_Q'] = 64
        return meta
    go = torch.randn(1,length,hq,dv,device='cuda',dtype=q.dtype)
    gl = torch.randn(1,length,hq,device='cuda')
    for counts in [(0,0), (3,tk-5), (tk,tk)]:
        nv = torch.tensor([counts],device='cuda',dtype=torch.int32)
        idx = torch.full((1,tk,hk),-1,device='cuda',dtype=torch.int64)
        for h,n in enumerate(counts):
            idx[0,:n,h] = 2*torch.arange(n,device='cuda')
        results = []
        for launch in (old, original, original):
            monkeypatch.setattr(tc,'_packed_attention_fwd_launch_meta',launch)
            out, norm = tc.packed_causal_attention(q,k,v,key_idx=idx,q_pos_start=start,
                logf_cumsum=logf if forgetting else None,n_valid=nv,scaling=d**-.5)
            leaves = (q,k,v,logf) if forgetting else (q,k,v)
            grads = torch.autograd.grad((out,norm),leaves,(go,gl))
            results.append((out,norm,*grads))
        # dQ uses FP32 atomics: ordering is not bitwise deterministic. Check
        # both tiles and repeated execution against an independent oracle,
        # under the selected policy, rather than accepting the first run.
        q_ref = q.detach().double().requires_grad_()
        q_low = q.detach().clone().requires_grad_()
        expected = reference(q_ref, k.double(), v.double(), idx, start,
                             logf.double() if forgetting else None)
        baseline = reference(q_low, k, v, idx, start, logf if forgetting else None)
        dq_ref = torch.autograd.grad(expected, q_ref, (go, gl))[0]
        dq_low = torch.autograd.grad(baseline, q_low, (go, gl))[0]
        for result in results:
            precision_policy.assert_close(result[2], dq_ref, baseline=dq_low, kind="backward")
            for index, (x, y) in enumerate(zip(results[0], result)):
                if index != 2:
                    torch.testing.assert_close(x, y, atol=0, rtol=0)

@pytest.mark.parametrize(
    "batch_heads,length,expected",
    [(128, 64, 64), (16, 1024, 64), (16, 1025, 128), (128, 1024, 128)],
)
def test_workload_query_tile_guard(monkeypatch, batch_heads, length, expected):
    monkeypatch.setattr(tc, "_packed_attention_device_profile", lambda device: "H100")
    monkeypatch.setattr(tc, "_packed_attention_sm_count", lambda device: 132)
    meta = tc._packed_attention_fwd_launch_meta(
        device=torch.device("cuda"),
        block_d=64,
        block_dv=64,
        dtype=torch.bfloat16,
        query_length=length,
        batch_heads=batch_heads,
    )
    assert (
        meta["BLOCK_Q"],
        meta["BLOCK_K"],
        meta["num_warps"],
        meta["num_stages"],
    ) == (expected, 64, 4, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("length", [1, 63, 64, 65, 127, 128, 129, 257])
@pytest.mark.parametrize("forgetting", [False, True])
def test_workload_boundary_forward_and_vjp(monkeypatch, length, forgetting, precision_policy):
    if "H100" not in torch.cuda.get_device_name():
        pytest.skip("H100 launch tuning")
    monkeypatch.setattr(tc, "_packed_attention_sm_count", lambda device: 4)
    torch.manual_seed(7192)
    hq, hk, d, tk = 4, 2, 64, 173
    q = torch.randn(1, length, hq, d * 2, device="cuda", dtype=torch.bfloat16)[
        ..., ::2
    ].requires_grad_()
    k = torch.randn(1, tk, hk, d * 2, device="cuda", dtype=torch.bfloat16)[
        ..., ::2
    ].requires_grad_()
    v = torch.randn_like(k).requires_grad_()
    logf = (
        (-torch.rand(1, max(length, 2 * tk), hq, device="cuda") * 0.1)
        .cumsum(1)
        .requires_grad_()
    )
    start = torch.zeros(1, hq, device="cuda", dtype=torch.int32)
    selected = tc._packed_attention_fwd_launch_meta

    def baseline(**kw):
        meta = selected(**kw)
        meta["BLOCK_Q"] = 128
        return meta

    go = torch.randn(1, length, hq, d, device="cuda", dtype=q.dtype)
    gl = torch.randn(1, length, hq, device="cuda")
    limit = min(tk, (length + 1) // 2)
    for counts in [(0, 0), (min(3, limit), limit), (limit, limit)]:
        nv = torch.tensor([counts], device="cuda", dtype=torch.int32)
        idx = torch.full((1, tk, hk), -1, device="cuda", dtype=torch.int64)
        for h, n in enumerate(counts):
            idx[0, :n, h] = 2 * torch.arange(n, device="cuda")
        results = []
        for launch in [baseline, selected, selected]:
            monkeypatch.setattr(tc, "_packed_attention_fwd_launch_meta", launch)
            out, norm = tc.packed_causal_attention(
                q,
                k,
                v,
                key_idx=idx,
                q_pos_start=start,
                logf_cumsum=logf if forgetting else None,
                n_valid=nv,
                scaling=d**-0.5,
            )
            leaves = (q, k, v, logf) if forgetting else (q, k, v)
            gradients = torch.autograd.grad((out, norm), leaves, (go, gl))
            results.append((out, norm, *gradients))
        # Preserve exact tile equivalence for deterministic results. Atomic
        # dQ must instead satisfy the selected policy against the oracle on
        # every tile/replay; comparison to the first run could hide an error.
        q_ref = q.detach().double().requires_grad_()
        q_low = q.detach().clone().requires_grad_()
        expected = reference(q_ref, k.double(), v.double(), idx, start,
                             logf.double() if forgetting else None)
        baseline_out = reference(q_low, k, v, idx, start, logf if forgetting else None)
        dq_ref = torch.autograd.grad(expected, q_ref, (go, gl))[0]
        dq_low = torch.autograd.grad(baseline_out, q_low, (go, gl))[0]
        for result in results:
            precision_policy.assert_close(result[2], dq_ref, baseline=dq_low, kind="backward")
            for index, (x, y) in enumerate(zip(results[0], result)):
                if index != 2:
                    torch.testing.assert_close(x, y, atol=0, rtol=0)