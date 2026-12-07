"""Packed attention reference."""

import pytest
import torch
from fla.ops.ark.packed_forgetting_attention.packed_causal import packed_causal_attention
from tests.ops.packed_attention_reference import packed_attention_reference
from tests.ops.packed_attention_reference import online_softmax_reference as _reference


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "partial",
        "skew",
        "offset",
        "independent",
        "singleton",
        "long_decay",
        "noncontiguous",
    ],
)
@pytest.mark.parametrize("decay_mode", ["none", "kv", "query", "raw"])
def test_attention_reference(
    case, decay_mode, precision_policy, ark_execution, monkeypatch
):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.manual_seed(1234)
    b, tq, tk, hk, g, d, dv = 2, 65, 79, 2, 4, 32, 48
    if case == "singleton":
        b, tq, tk, g = 1, 1, 1, 5
    if case == "offset":
        tq, tk, g = 64, 144, 1
    h = hk * g

    def rand(shape):
        if case == "noncontiguous":
            return (
                torch.randn(
                    *shape[:-1], shape[-1] * 2, device="cuda", dtype=torch.bfloat16
                )[..., ::2]
                .detach()
                .requires_grad_()
            )
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16).requires_grad_()

    q = rand((b, tq, h, d))
    k = rand((b, tk, hk, d))
    v = rand((b, tk, hk, dv))
    nv = torch.full((b, hk), tk, device="cuda", dtype=torch.int32)
    if case == "empty":
        nv.zero_()
    elif case == "skew":
        nv[:, 0] = 0
    elif case == "partial":
        nv[:, 0] = tk // 2
    idx = torch.arange(tk, device="cuda").view(1, tk, 1).expand(b, tk, hk).clone()
    idx.masked_fill_(torch.arange(tk, device="cuda")[None, :, None] >= nv[:, None], -1)
    pos = torch.full(
        (b, 1), 128 if case == "offset" else 0, device="cuda", dtype=torch.int32
    )
    if case == "independent":
        pos = (
            torch.arange(h, device="cuda", dtype=torch.int32)[None]
            .expand(b, h)
            .contiguous()
        )
    length = max(tk, tq + int(pos.max())) + 8
    decay = (
        None
        if decay_mode == "none"
        else (
            -torch.rand(
                b, length, h if decay_mode in ("query", "raw") else hk, device="cuda"
            )
            * (80 if case == "long_decay" else 0.1)
        ).requires_grad_()
    )
    if decay is not None and decay_mode != "raw":
        decay = decay.cumsum(1).detach().requires_grad_()
    inputs = (q, k, v) if decay is None else (q, k, v, decay)
    ref_dtype = torch.float64 if case == "long_decay" else torch.float32
    ref_inputs = tuple(x.detach().to(ref_dtype).requires_grad_() for x in inputs)
    ref_decay = (
        None
        if decay is None
        else (
            ref_inputs[3].float().cumsum(1).to(ref_dtype)
            if decay_mode == "raw"
            else ref_inputs[3]
        )
    )
    prod_decay = decay
    args = dict(key_idx=idx, q_pos_start=pos, n_valid=nv, scaling=d**-0.5)
    def operation(*values):
        decay_arg = None if len(values) == 3 else values[3]
        return packed_causal_attention(
            *values[:3], **args,
            **({"logf": decay_arg} if decay_mode == "raw" else {"logf_cumsum": decay_arg}),
        )
    run = ark_execution.operator(operation, inputs)
    out = run(*inputs)
    ref = packed_attention_reference(
        *ref_inputs[:3], pos, ref_decay, d**-0.5, idx, n_valid=nv,
        compute_dtype=ref_dtype,
    )
    assert out[0].dtype == torch.bfloat16
    go = torch.randn(out[0].shape, device=q.device, dtype=torch.bfloat16)
    gl = torch.randn_like(out[1]).masked_fill(~torch.isfinite(ref[1]), 0)
    grads = torch.autograd.grad(out, inputs, (go, gl))
    expected = torch.autograd.grad(ref, ref_inputs, (go.to(ref[0].dtype), gl))
    assert tuple(grad.dtype for grad in grads) == tuple(value.dtype for value in inputs)
    low_inputs = tuple(x.detach().clone().requires_grad_() for x in inputs)
    low_decay = (
        None
        if decay is None
        else (low_inputs[3].cumsum(1) if decay_mode == "raw" else low_inputs[3])
    )
    low = packed_attention_reference(
        *low_inputs[:3], pos, low_decay, d**-0.5, idx, n_valid=nv, compute_dtype=q.dtype
    )
    low_grads = torch.autograd.grad(low, low_inputs, (go, gl))
    precision_policy.assert_close(
        out[0].float(), ref[0].float(), kind="forward", baseline=low[0].float()
    )
    finite = torch.isfinite(ref[1])
    torch.testing.assert_close(torch.isfinite(out[1]), finite)
    precision_policy.assert_close(out[1][finite], ref[1][finite], kind="log")
    for name, a, z, lp in zip(("dQ", "dK", "dV", "dDecay"), grads, expected, low_grads):
        precision_policy.assert_close(
            a.float(),
            z.float(),
            kind="backward",
            baseline=lp.float(),
            msg=lambda detail: name + ": " + detail,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_rejects_nonpacked_holes(monkeypatch):
    from fla.ops.ark.packed_forgetting_attention import packed_causal as tc

    monkeypatch.setattr(tc, "debug_enabled", lambda: True)
    idx = torch.tensor([[[0], [-1], [2]]], device="cuda")
    with pytest.raises(AssertionError, match="must be packed"):
        tc._assert_packed_key_idx("reference coverage", idx, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('length,dim', [(65, 32), (257, 64), (129, 128)])
@pytest.mark.parametrize('decay_step', [0., 0.01, 1.])
def test_packed_prefill_online_softmax_reference(length, dim, decay_step, precision_policy, monkeypatch):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.manual_seed(8301)
    q, k, v = [torch.randn(1, length, h, dim, device='cuda', dtype=torch.bfloat16).requires_grad_() for h in (4, 2, 2)]
    index = torch.full((1, length, 2), -1, device='cuda', dtype=torch.int64)
    counts = [length, (length+2)//3]
    for h, count in enumerate(counts):
        index[0, :count, h] = torch.arange(count, device='cuda') * (1 if h == 0 else 3)
    start = torch.tensor([[0, 1, 0, 1]], device='cuda', dtype=torch.int32)
    decay = (-torch.rand(1, length+1, 4, device='cuda')*decay_step).cumsum(1).requires_grad_()
    actual = packed_causal_attention(q,k,v,key_idx=index,q_pos_start=start,
        logf_cumsum=decay,n_valid=torch.tensor([counts],device='cuda',dtype=torch.int32),scaling=dim**-.5)
    go, gl = torch.randn_like(actual[0]), torch.randn_like(actual[1])
    gradients = torch.autograd.grad(actual,(q,k,v,decay),(go,gl))
    ref_inputs = [x.detach().float().requires_grad_() for x in (q,k,v,decay)]
    reference = _reference(*ref_inputs,index,start)
    ref_grads = torch.autograd.grad(reference,ref_inputs,(go.float(),gl))
    low_inputs = [x.detach().clone().requires_grad_() for x in (q,k,v,decay)]
    low = _reference(*low_inputs,index,start)
    low_grads = torch.autograd.grad(low,low_inputs,(go.to(low[0].dtype),gl))
    precision_policy.assert_close(actual[0].double(),reference[0],baseline=low[0],kind='forward')
    precision_policy.assert_close(actual[1].double(),reference[1],kind='log')
    for got,ref,base in zip(gradients,ref_grads,low_grads):
        precision_policy.assert_close(got.double(),ref,baseline=base,kind='backward')
