"""Prepared backward ownership: policy accuracy, padding and repeated VJPs."""
import pytest
import torch
from contextlib import nullcontext
from types import SimpleNamespace
from fla.ops.ark.attention import _prefill_attention
from fla.ops.ark.packed_forgetting_attention import compress_kv, packed_causal as pc
from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill
from tests.models.ark_backward_reference import install_attention_vjps

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("mode", ["eager", "compile", "fullgraph_compile", "cudagraph",
                                  "compile_cudagraph", "fullgraph_compile_cudagraph"])
@pytest.mark.parametrize("length", [17, 64, 65])
@pytest.mark.parametrize("final_state", [False, True])
@pytest.mark.parametrize("grad_enabled", [False, True])
def test_inference_omits_backward_workspaces(mode, length, final_state, grad_enabled, monkeypatch):
    from fla.ops.ark.log_state_recurrence import chunk
    from tests.models.test_ark_inference_execution_modes import InferenceExecution
    torch.manual_seed(803)
    q = torch.randn(1, length, 2, 16, device="cuda") * .1
    k = torch.randn(1, length, 1, 16, device="cuda") * .1
    v = torch.randn(1, length, 1, 16, device="cuda", dtype=torch.bfloat16)
    gate = torch.full((1, length, 1), -.01, device="cuda")
    route = torch.ones(1, length, 1, device="cuda", dtype=torch.bool)
    mean = torch.randn(1, length, 2, 16, device="cuda", dtype=torch.bfloat16)
    mass = torch.randn(1, length, 2, device="cuda")
    args = (q, k, v, gate, route, mean, mass)
    observed = False
    original = chunk.chunk_log_state_fwd_blend

    def inspect(*args, **kwargs):
        nonlocal observed
        result = original(*args, **kwargs)
        assert not kwargs["retain_auxiliaries"]
        observed = True
        assert result.auxiliaries is None
        return result

    monkeypatch.setattr(chunk, "chunk_log_state_fwd_blend", inspect)

    def forward():
        result = chunk.normalized_ark_log_feature_prefill(
            *args, scale=.25, layer_idx=0, output_final_state=final_state,
        )
        if final_state:
            output, state = result
            return torch.cat((output.float().flatten(), state.mean.flatten(), state.log_mass.flatten()))
        return result

    with nullcontext() if grad_enabled else torch.no_grad():
        padded, _ = chunk._pad_final_chunk(*args)
        exported = torch.ops.ark.log_feature_matrix_prefill_fwd(
            *padded, .25, 0, True, final_state, False, False,
        )
        assert all(value is None for value in exported[3:])
        assert (exported[1] is not None) == final_state
        run = InferenceExecution(forward, mode)
        for iteration in range(2):
            q.add_(.03)
            gate.mul_(.9)
            route[:, iteration::3] = False
            expected = forward()
            actual = run.run()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert observed


@pytest.mark.parametrize("value_dim", [17, 32])
@pytest.mark.parametrize("length", [1, 17, 64, 65])
@pytest.mark.parametrize("frozen", ["none", "sparse", "linear", "matrix_only"])
@pytest.mark.parametrize("dtype, table", [(torch.bfloat16, False), (torch.float32, False), (torch.bfloat16, True)])
def test_combined_attention_repeated_vjp(length, frozen, dtype, table, value_dim, monkeypatch, precision_policy):
    torch.manual_seed(93)
    B,H,HK,D = 2,2,1,32
    def leaf(shape, dtype, enabled=True):
        return (torch.randn(shape,device="cuda",dtype=dtype)*.1).requires_grad_(enabled)
    q=leaf((B,length,H,D),dtype,frozen not in ("sparse", "matrix_only"))
    k=leaf((B,length,HK,D),dtype,frozen not in ("sparse", "matrix_only"))
    v=leaf((B,length,HK,value_dim),dtype,frozen!="matrix_only")
    ql=leaf((B,length,H,D),dtype if table else torch.float32,frozen!="linear")
    kl=leaf((B,length,HK,D),dtype if table else torch.float32,frozen!="linear")
    gate=(-torch.rand(B,length,HK,device="cuda")*.01).requires_grad_(frozen!="linear")
    mask=torch.rand(B,length,HK,device="cuda")>.7
    mask[0]=False  # empty sparse rows alongside ordinary routing
    route=~mask
    pos=torch.zeros(B,device="cuda",dtype=torch.int64)
    upstream=torch.randn(B,length,H,value_dim,device="cuda",dtype=dtype if table else torch.float32)
    leaves=tuple(x for x in (q,k,v,ql,kl,gate) if x.requires_grad)
    def forward(joint):
        kp,vp,idx,nv,counts=compress_kv(k,v,mask,shrink=False,return_causal_counts=True)
        lc=None if frozen=="matrix_only" else gate.cumsum(1)
        if joint:
            features = SimpleNamespace(q=q, k=k, v=v, logf=gate,
                recurrent_features=(ql,kl), is_linear=route)
            packed = SimpleNamespace(k=kp, v=vp, key_idx=idx, n_valid=nv,
                causal_counts=counts, packed_log_cum=None)
            return _prefill_attention(features, packed, pos, lc,
                scale=.25, layer_idx=0,
                use_nope=lc is None, output_fp32=not table)[0]
        mean,log=pc.packed_causal_attention(Q=q,K=kp,V=vp,key_idx=idx,q_pos_start=pos,
                logf_cumsum=lc,n_valid=nv,causal_counts=counts,scaling=.25)
        return normalized_ark_log_feature_prefill(ql,kl,v,gate,route,mean,log,
                scale=.25,layer_idx=0,output_fp32=not table)
    baseline=forward(False)
    bg=torch.autograd.grad(baseline,leaves,upstream,allow_unused=True)
    # The integrated path must not launch standalone preparation.
    class Forbidden:
        def __getitem__(self,grid):
            raise AssertionError("standalone preparation executed")
    with monkeypatch.context() as patch:
        patch.setattr(pc,"_prepare_backward_rows",Forbidden())
        out=forward(True)
        actual=[torch.autograd.grad(out,leaves,upstream,retain_graph=True,allow_unused=True)
                for _ in range(2)]
    with monkeypatch.context() as patch:
        install_attention_vjps(patch)
        ref=forward(True)
        rg=torch.autograd.grad(ref,leaves,upstream,allow_unused=True)
    assert torch.equal(out,baseline)
    with monkeypatch.context() as patch:
        install_attention_vjps(patch, eager=True)
        low = forward(True)
        low_grads = torch.autograd.grad(low, leaves, upstream, allow_unused=True)
    for gradients in actual:
        for value, oracle, base in zip(gradients, rg, low_grads, strict=True):
            assert (value is None) == (oracle is None) == (base is None)
            if value is not None:
                precision_policy.assert_close(value, oracle, baseline=base, kind="backward")
        # Retain the comparison with separate production launches as well.
        for value,oracle,base in zip(gradients,rg,bg):
            assert (value is None)==(oracle is None)==(base is None)
            if value is not None:
                precision_policy.assert_close(value,oracle,baseline=base,kind="backward")


@pytest.mark.parametrize("grad_enabled", [False, True])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_one_forward_owner_and_conditional_saves(monkeypatch, grad_enabled, requires_grad):
    import fla.ops.ark.attention as attention_module
    torch.manual_seed(94)
    q = torch.randn(1, 17, 2, 32, device="cuda", dtype=torch.bfloat16).requires_grad_(requires_grad)
    k = torch.randn(1, 17, 1, 32, device="cuda", dtype=torch.bfloat16).requires_grad_(requires_grad)
    v = torch.randn_like(k).requires_grad_(requires_grad)
    ql = torch.randn_like(q, dtype=torch.float32).requires_grad_(requires_grad)
    kl = torch.randn_like(k, dtype=torch.float32).requires_grad_(requires_grad)
    gate = torch.full((1, 17, 1), -.01, device="cuda", requires_grad=requires_grad)
    mask = torch.arange(17, device="cuda").remainder(3).eq(0).view(1, 17, 1)
    features = SimpleNamespace(q=q, k=k, v=v, logf=gate,
                              recurrent_features=(ql, kl), is_linear=~mask)
    forward = attention_module._attention_forward
    calls, saved = [], []
    def observe(*args, **kwargs):
        calls.append(kwargs.get("joint_backward", False))
        result = forward(*args, **kwargs)
        assert bool(result[3]) == calls[-1]
        return result
    monkeypatch.setattr(attention_module, "_attention_forward", observe)
    with torch.set_grad_enabled(grad_enabled):
        kp, vp, idx, nv, counts = compress_kv(k, v, mask, shrink=False, return_causal_counts=True)
        packed = SimpleNamespace(k=kp, v=vp, key_idx=idx, n_valid=nv,
                                 causal_counts=counts, packed_log_cum=None)
        lc = gate.cumsum(1)
        def save(tensor):
            saved.append(tensor)
            return tensor
        with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
            output, attentions = _prefill_attention(
                features, packed, torch.zeros(1, device="cuda", dtype=torch.int32), lc,
                scale=.25, layer_idx=0,
                output_fp32=True,
            )
    needed = grad_enabled and requires_grad
    assert calls == [needed]
    assert bool(saved) == needed
    assert output.requires_grad == needed
    assert attentions is None
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("use_nope", [False, True])
@pytest.mark.parametrize("dtype, table", [(torch.bfloat16, False), (torch.float32, False), (torch.bfloat16, True)])
def test_combined_output_and_attention_gradients(dtype, table, use_nope, precision_policy):
    import math
    from fla.ops.ark.materialize import materialize_mixture_attention
    torch.manual_seed(95)
    def leaf(shape, dtype):
        return (torch.randn(shape, device="cuda", dtype=dtype) * .1).requires_grad_()
    q = leaf((1, 17, 2, 32), dtype)
    k, v = leaf((1, 17, 1, 32), dtype), leaf((1, 17, 1, 32), dtype)
    log_dtype = dtype if table else torch.float32
    ql, kl = leaf(q.shape, log_dtype), leaf(k.shape, log_dtype)
    gate = torch.full((1, 17, 1), -.01, device="cuda", requires_grad=True)
    leaves = (q, k, v, ql, kl, gate)
    mask = torch.arange(17, device="cuda").remainder(3).eq(0).view(1, 17, 1)
    lc = gate.cumsum(1)
    kp, vp, idx, nv, counts = compress_kv(k, v, mask, shrink=False, return_causal_counts=True)
    packed = SimpleNamespace(k=kp, v=vp, key_idx=idx, n_valid=nv,
                             causal_counts=counts, packed_log_cum=None)
    features = SimpleNamespace(q=q, k=k, v=v, logf=gate,
        recurrent_features=(ql, kl), is_linear=~mask, is_softmax=mask,
        q_feature_preactivation=ql, k_feature_preactivation=kl)
    position = torch.zeros(1, device="cuda", dtype=torch.int32)
    actual = _prefill_attention(features, packed, position, lc,
        scale=.25, layer_idx=0,
        use_nope=use_nope, output_fp32=not table, output_attentions=True, feature_map_fn=torch.exp)
    # Preserve the preceding orchestration order as the policy comparator.
    mean, log_mass = pc.packed_causal_attention(Q=q, K=kp, V=vp,
        key_idx=idx, q_pos_start=position, n_valid=nv, causal_counts=counts,
        logf_cumsum=None if use_nope else lc, scaling=.25)
    base_attention = materialize_mixture_attention(q, k, ql.exp(), kl.exp(), lc,
        mask, log_mass, scale=.25, use_nope=use_nope)
    base_output = normalized_ark_log_feature_prefill(ql, kl, v, gate, ~mask,
        mean, log_mass, scale=.25, layer_idx=0, output_fp32=not table)
    baseline = (base_output, base_attention)
    xs = tuple(x.detach().double().requires_grad_() for x in leaves)
    rq, rk, rv, rql, rkl, rg = xs
    rk, rv, rkl = (x.repeat_interleave(2, 2) for x in (rk, rv, rkl))
    prefix = rg.cumsum(1).expand(-1, -1, 2).permute(0, 2, 1)
    decay = prefix[..., :, None] - prefix[..., None, :]
    soft = torch.einsum("bqhd,bkhd->bhqk", rq, rk) * .25
    if not use_nope:
        soft = soft + decay
    linear = torch.logsumexp(
        rql.permute(0, 2, 1, 3).unsqueeze(3) + rkl.permute(0, 2, 1, 3).unsqueeze(2), -1
    ) + math.log(.25) + decay
    scores = torch.where(mask.expand(-1, -1, 2).permute(0, 2, 1).unsqueeze(2), soft, linear)
    causal = torch.ones(17, 17, device="cuda", dtype=torch.bool).tril()
    probabilities = scores.masked_fill(~causal, -torch.inf).softmax(-1)
    reference = (torch.einsum("bhqk,bkhd->bqhd", probabilities, rv), probabilities)
    upstream = tuple(torch.randn_like(x) for x in actual)
    ag = torch.autograd.grad(actual, leaves, upstream, retain_graph=True)
    bg = torch.autograd.grad(baseline, leaves, upstream)
    refg = torch.autograd.grad(reference, xs, tuple(x.double() for x in upstream))
    for got, ref, base in zip(actual, reference, baseline):
        precision_policy.assert_close(got, ref, baseline=base, kind="forward")
    for got, ref, base in zip(ag, refg, bg):
        precision_policy.assert_close(got, ref, baseline=base, kind="backward")
