"""Packed attention bounds."""

import pytest
import torch
from fla.ops.ark.packed_forgetting_attention.packed_causal import packed_causal_attention
from tests.ops.packed_attention_reference import scaled_attention_reference as _packed_attention_reference
from tests.ops.packed_attention_reference import bounded_attention_reference as _low_reference
from fla.utils import device
from tests.ops.packed_attention_reference import bounded_attention_reference as reference
from tests.ops.packed_attention_reference import check_bounded_prefill_reference_vjp


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "case", ["mixed", "empty", "future", "duplicates", "extreme", "single"]
)
@pytest.mark.parametrize("decay", [False, True])
@pytest.mark.parametrize("check_backward", [False, True])
def test_bounded_prefill_reference_vjp(
    dtype, case, decay, check_backward, precision_policy,
    *, shape=(2, 65, 129, 4, 2, 17, 31),
):
    check_bounded_prefill_reference_vjp(
        dtype, case, decay, check_backward, precision_policy, shape=shape,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("query_length", [65, 129, 257])
@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("decay", [False, True])
def test_bounded_prefill_large_fp32_gradients(query_length, width, decay, precision_policy):
    # Mixed empty/short/full heads and strided inputs exposed cancellation in
    # dQ/dK and accumulation error in decay gradients beyond the small suite.
    check_bounded_prefill_reference_vjp(
        torch.float32, "mixed", decay, True, precision_policy,
        shape=(2, query_length, 129, 4, 2, width, width),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("capacity", [0, 1, 63, 64, 65, 65537])
def test_bound_groups_and_large_positions(capacity, precision_policy):
    torch.manual_seed(771)
    q = torch.randn(1, 3, 2, 16, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, capacity, 2, 16, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    pos = torch.tensor(
        [[1_000_000_000, 1_000_000_003]], device="cuda", dtype=torch.int32
    )
    idx = (
        (torch.arange(capacity, device="cuda", dtype=torch.int64) + 1_000_000_000)
        .view(1, capacity, 1)
        .expand(1, capacity, 2)
        .clone()
    )
    nv = torch.tensor([[capacity, 0]], device="cuda", dtype=torch.int32)
    idx[:, :, 1] = -1
    expected, norm_ref = reference(q.double(), k.double(), v.double(), idx, pos, None)
    baseline, _ = reference(q, k, v, idx, pos, None)
    for _ in range(2):
        out, norm = packed_causal_attention(
            q, k, v, key_idx=idx, q_pos_start=pos, n_valid=nv, scaling=16**-0.5
        )
        precision_policy.assert_close(
            out.double(), expected, kind="forward", baseline=baseline
        )
        live = torch.isfinite(norm_ref)
        assert torch.equal(torch.isneginf(norm), ~live)
        if live.any():
            precision_policy.assert_close(
                norm[live].double(), norm_ref[live], kind="log"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("length", [64, 129, 1024])
def test_wide_prefill_pipeline_reference(length, precision_policy):
    torch.manual_seed(619)
    d, hq, hk = 128, 4, 2
    q = torch.randn(1, length, hq, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, length, hk, d, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    idx = (
        torch.arange(length, device="cuda")
        .view(1, length, 1)
        .expand(1, length, hk)
        .clone()
    )
    nv = torch.tensor([[length // 3, length]], device="cuda", dtype=torch.int32)
    idx[:, length // 3 :, 0] = -1
    pos = torch.zeros(1, hq, device="cuda", dtype=torch.int32)
    lc = (-torch.rand(1, length, hq, device="cuda") * 0.01).cumsum(1)
    expected, norm_ref = reference(
        q.double(), k.double(), v.double(), idx, pos, lc.double()
    )
    baseline, _ = reference(q, k, v, idx, pos, lc)
    out, norm = packed_causal_attention(
        q,
        k,
        v,
        key_idx=idx,
        q_pos_start=pos,
        n_valid=nv,
        logf_cumsum=lc,
        scaling=d**-0.5,
    )
    precision_policy.assert_close(out.double(), expected, kind="forward", baseline=baseline)
    precision_policy.assert_close(norm.double(), norm_ref, kind="log")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('length', [64, 257, 1025])
@pytest.mark.parametrize('pattern', ['uniform','two_long','one_long','graded'])
def test_prefill_uneven_heads(length,pattern,precision_policy):
    torch.manual_seed(573)
    b,hq,hk,d=2,16,4,64
    patterns={'uniform':[length//4]*4,'two_long':[0,0,length//2,length//2],
              'one_long':[0,0,0,length], 'graded':[length//16,length//16,length//8,3*length//4]}
    nv=torch.tensor(patterns[pattern],device='cuda',dtype=torch.int32)
    nv=torch.stack([nv,nv.roll(1)])
    idx=torch.full((b,length,hk),-1,device='cuda',dtype=torch.long)
    for bi in range(b):
        for hi in range(hk):
            n=int(nv[bi,hi])
            if n:idx[bi,:n,hi]=torch.arange(n,device='cuda')*length//n
    q=torch.randn(b,length,hq,d,device='cuda',dtype=torch.bfloat16)
    k=torch.randn(b,length,hk,d,device='cuda',dtype=torch.bfloat16)
    v=torch.randn_like(k)
    logf=(-torch.rand(b,length,hq,device='cuda')*0.01).cumsum(1)
    start=torch.zeros(b,hq,device='cuda',dtype=torch.int32)
    expected,norm=_packed_attention_reference(q.double(),k.double(),v.double(),idx,start,logf.double(),d**-0.5)
    # Empty causal rows represent zero output and absent (-inf) mass.
    empty=torch.isneginf(norm)
    expected=torch.where(empty[...,None],torch.zeros_like(expected),expected)
    actual,actual_norm=packed_causal_attention(q,k,v,key_idx=idx,q_pos_start=start,logf_cumsum=logf,n_valid=nv,scaling=d**-0.5)
    baseline, _ = _low_reference(q, k, v, idx, start, logf)
    precision_policy.assert_close(actual.double(),expected,kind='forward',baseline=baseline)
    assert torch.equal(torch.isneginf(actual_norm),empty)
    precision_policy.assert_close(actual_norm[~empty].double(),norm[~empty],kind='log')
    assert torch.isfinite(actual).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('first_key', [0, 64, 128])
@pytest.mark.parametrize('with_decay', [False, True])
def test_prefill_future_tiles(first_key, with_decay, precision_policy):
    """Early exit preserves empty rows and the partially causal boundary tile."""
    torch.manual_seed(573)
    b, tq, tk, h, d = 1, 65, 129, 2, 32
    # Noncontiguous Q/K/V, sorted sparse positions, and partial query/key tiles.
    q = torch.randn(b, tq, h, d * 2, device='cuda', dtype=torch.bfloat16)[..., ::2]
    k = torch.randn(b, tk, h, d * 2, device='cuda', dtype=torch.bfloat16)[..., ::2]
    v = torch.randn_like(k)
    idx = (first_key + 2 * torch.arange(tk, device='cuda')).view(1, tk, 1).expand(b, tk, h).contiguous()
    nv = torch.full((b, h), tk, device='cuda', dtype=torch.int32)
    start = torch.zeros(b, h, device='cuda', dtype=torch.int32)
    logf = (-torch.rand(b, first_key + 2 * tk, h, device='cuda') * .01).cumsum(1)
    if not with_decay:
        logf.zero_()
    expected, norm = _packed_attention_reference(q.double(), k.double(), v.double(), idx, start, logf.double(), d**-.5)
    empty = torch.isneginf(norm)
    expected = torch.where(empty[..., None], 0., expected)
    out, actual_norm = packed_causal_attention(
        q, k, v, key_idx=idx, q_pos_start=start, n_valid=nv,
        logf_cumsum=logf if with_decay else None, scaling=d**-.5)
    baseline, _ = _low_reference(q, k, v, idx, start, logf)
    precision_policy.assert_close(out.double(), expected, kind='forward', baseline=baseline)
    assert torch.equal(torch.isneginf(actual_norm), empty)
    if (~empty).any():
        precision_policy.assert_close(actual_norm[~empty].double(), norm[~empty], kind='log')
    assert torch.equal(out[empty], torch.zeros_like(out[empty]))


@pytest.mark.parametrize("strided", [False, True])
def test_packed_attention_offsets_above_int32(strided):
    # Sparse keys keep arithmetic small while Q/output genuinely cross 2**31.
    # The strided case also crosses that address with far fewer logical elements.
    b, t, h, hk, d = (2, 17, 20, 4, 128) if strided else (14, 65536, 20, 4, 128)
    shape = (b, t, h, d)
    if strided:
        q = torch.empty_strided(
            shape, (2**31 + 128, h * d, d, 1), device=device, dtype=torch.bfloat16
        )
        q.zero_()
    else:
        q = torch.zeros(shape, device=device, dtype=torch.bfloat16)
    q.requires_grad_()
    torch.manual_seed(2037)
    k = torch.randn(
        b, 2, hk, d, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    v = torch.randn(
        b, 2, hk, 16, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    log = torch.zeros(b, t, hk, device=device, requires_grad=True)
    idx = (
        torch.tensor([0, 1], device=device, dtype=torch.int32)[None, :, None]
        .expand(b, 2, hk)
        .contiguous()
    )
    count = torch.full((b, hk), 2, device=device, dtype=torch.int32)
    pos = torch.zeros(b, device=device, dtype=torch.int32)

    def run(q, k, v, log, idx, count, pos):
        o, log_norm = packed_causal_attention(
            q,
            k,
            v,
            key_idx=idx,
            n_valid=count,
            q_pos_start=pos,
            logf_cumsum=log,
            scaling=d**-0.5,
        )
        grads = torch.autograd.grad(
            (o, log_norm),
            (q, k, v, log),
            (torch.full_like(o, 0.01), torch.full_like(log_norm, 0.001)),
        )
        return (o.detach(), log_norm.detach(), *grads)

    actual = run(q, k, v, log, idx, count, pos)
    for batch in (0, b - 1):
        inputs = [
            x[batch : batch + 1].detach().requires_grad_() for x in (q, k, v, log)
        ]
        expected = run(
            *inputs,
            idx[batch : batch + 1],
            count[batch : batch + 1],
            pos[batch : batch + 1],
        )
        for full, sliced in zip(actual, expected):
            torch.testing.assert_close(full[batch : batch + 1], sliced, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_log_grad", [False, True])
def test_query_decay_shift_vjp(dtype, with_log_grad, precision_policy):
    # Query positions do not overlap any key positions. Their decay adds a
    # common logit shift: d(output)/d(shift)=0, d(log_norm)/d(shift)=1.
    torch.manual_seed(572)
    q = torch.randn(1, 17, 4, 64, device="cuda", dtype=dtype)
    k = torch.randn(1, 5, 2, 64, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    decay = torch.randn(1, 40, 4, device="cuda", requires_grad=True)
    idx = torch.arange(5, device="cuda", dtype=torch.int32)[None, :, None].expand(1, 5, 2).contiguous()
    pos = torch.tensor([20], device="cuda", dtype=torch.int32)
    out, norm = packed_causal_attention(
        q, k, v, key_idx=idx, q_pos_start=pos, logf_cumsum=decay, scaling=0.125,
    )
    go = torch.randn_like(out)
    gn = torch.randn_like(norm) if with_log_grad else torch.zeros_like(norm)
    if with_log_grad:
        grad, = torch.autograd.grad((out, norm), (decay,), (go, gn))
    else:
        grad, = torch.autograd.grad(out, (decay,), go)
    # This analytic VJP is exactly representable in the input dtype, so the
    # low-precision baseline and independent mathematical reference coincide.
    precision_policy.assert_close(
        grad[:, 20:37].double(), gn.double(), kind="backward", baseline=gn,
    )



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("value_width", [33, 65])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_partial_value_rows_reference_vjp(value_width, dtype, precision_policy):
    # Exercise partial feature vectors beyond the Dv=31 fixture. These also
    # serve as racecheck fixtures for backward row-preparation staging.
    test_bounded_prefill_reference_vjp(
        dtype, "duplicates", True, True, precision_policy,
        shape=(2, 17, 33, 4, 2, 32, value_width),
    )
