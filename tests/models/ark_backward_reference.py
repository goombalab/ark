"""Test-only FP64 VJPs at unchanged production forward activations."""
import math
import torch

def dense_matrix(q,k,v,g,route,tm,tl,scale,query_start=0,query_end=None):
    b,t,h,d=q.shape
    heads=torch.arange(h,device=q.device)//(h//k.shape[2])
    k=k[:,:,heads];v=v[:,:,heads];g=g[:,:,heads]
    if route.ndim==4:route=route.squeeze(-1)
    route=route[:,:,heads]
    prefix=g.cumsum(1)
    keys=torch.arange(t,device=q.device)
    outputs=[]
    for start in range(query_start,t if query_end is None else query_end,16):
        end=min(t,start+16)
        terms = q[:, start:end, :, None, :] + k.permute(0, 2, 1, 3)[:, None]
        # Disjoint ReLU supports have zero mass and zero derivative.
        # logsumexp over only -inf has an undefined PyTorch VJP.
        absent = torch.isneginf(terms).all(-1)
        scores = torch.logsumexp(terms.masked_fill(absent[..., None], 0.), -1)
        scores = scores.masked_fill(absent, -torch.inf)
        scores=scores+(prefix[:,start:end,:,None]-prefix.permute(0,2,1)[:,None])+math.log(scale)
        valid=(keys[None,:]<=keys[start:end,None])[None,:,None,:]&route.permute(0,2,1)[:,None]
        scores=scores.masked_fill(~valid,-torch.inf)
        all_scores=torch.cat((scores,tl[:,start:end,:,None]),-1)
        live=torch.isfinite(all_scores).any(-1)
        probs=torch.softmax(torch.where(live[...,None],all_scores,0.),-1)
        probs=torch.where(live[...,None],probs,0.)
        result=torch.einsum("bqhk,bkhd->bqhd",probs[...,:t],v)+probs[...,-1,None]*tm[:,start:end]
        outputs.append(result)
    return torch.cat(outputs,1)


def install_attention_vjps(monkeypatch, *, eager=False):
    """Replace only attention derivatives, preserving actual forward/routes."""
    from tests.ark_low_precision_baseline import eager_log_feature_prefill
    from tests.ops.packed_attention_reference import packed_attention_reference
    def matrix(q_log, raw_gate, scale, k_log, value, route, tall_mean, tall_log, *rest):
        grad_output, q_dtype, k_dtype, layer_idx, strict_branch, needs = rest[-6:]
        originals = (q_log, k_log, value, raw_gate, tall_mean, tall_log)
        with torch.enable_grad():
            if eager:
                # Same saved operands and incoming gradient. The eager recurrence
                # rounds readout operands to BF16 and carries the state in FP32.
                xs = tuple(x.detach().requires_grad_() for x in originals)
                if route.ndim == 4:
                    route = route.squeeze(-1)
                y = eager_log_feature_prefill(*xs[:4], route, *xs[4:], scale=scale)
                gradients = torch.autograd.grad(y, xs, grad_output.to(y.dtype))
                dtypes = (q_dtype, k_dtype, value.dtype, raw_gate.dtype, tall_mean.dtype, tall_log.dtype)
                return tuple(g.to(dt) if need else None for g, dt, need in zip(gradients, dtypes, needs))
            xs = tuple(x.detach().double().requires_grad_() for x in originals)
            # Bound reference memory for production sequence lengths. Each
            # query block contributes to the same FP64 gradient sums; no
            # production arithmetic or attention dataflow is changed.
            gradients = tuple(torch.zeros_like(x) for x in xs)
            for start in range(0, q_log.shape[1], 16):
                end = min(start + 16, q_log.shape[1])
                out = dense_matrix(*xs[:4], route, *xs[4:], scale, start, end)
                partials = torch.autograd.grad(out, xs, grad_output[:, start:end].double())
                for accumulated, partial in zip(gradients, partials):
                    accumulated.add_(partial)
        dtypes = (q_dtype, k_dtype, value.dtype, raw_gate.dtype, tall_mean.dtype, tall_log.dtype)
        return tuple(g.to(dtype) if needed else None for g, dtype, needed in zip(gradients, dtypes, needs))
    def packed(q, k, v, key_idx, q_pos_start, out, saved_max, inv_sum, grad_out, grad_log_norm, logf_cumsum, n_valid, scaling, causal_counts=None):
        originals = (q, k, v) + ((logf_cumsum,) if logf_cumsum is not None else ())
        with torch.enable_grad():
            xs = tuple(x.detach().to(x.dtype if eager else torch.float64).requires_grad_() for x in originals)
            mean, log = packed_attention_reference(*xs[:3], q_pos_start=q_pos_start, logf_cumsum=xs[3] if len(xs)>3 else None, scaling=scaling, key_idx=key_idx, n_valid=n_valid,
                compute_dtype=torch.bfloat16 if eager else torch.float64)
            go = torch.zeros_like(mean) if grad_out is None else grad_out.double()
            gl = torch.zeros_like(log) if grad_log_norm is None else grad_log_norm.double()
            gradients = torch.autograd.grad((mean, log), xs, (go, gl))
        # The custom backward op returns FP32 work gradients, even for BF16
        # inputs. Let the surrounding autograd boundary apply storage casts.
        gradients = tuple(g.float() for g in gradients)
        return gradients if len(gradients)==4 else (*gradients, q.new_empty(0, dtype=torch.float32))
    monkeypatch.setattr(torch.ops.ark, "log_feature_matrix_prefill_bwd", matrix)
    monkeypatch.setattr(torch.ops.ark, "packed_attn_bwd", packed)


    def joint(saved, grad, scale, layer_idx, strict, needs):
        # Independent VJPs must still replace both stages under the joint
        # production autograd boundary; otherwise mode tests compare to self.
        from fla.ops.ark.log_state_recurrence.chunk import BackwardState, _unpad_gradient
        from fla.ops.ark.packed_forgetting_attention import packed_causal as pc
        tensors = iter(saved)
        sparse = pc.BackwardState.from_tensors(tensors)
        recurrent = BackwardState.from_tensors(tensors)
        q,k,v,idx,pos,lc,nv,out,log,rowmax,inv = sparse
        pq,pk,pv,pg,pr,pm,pl,aux = recurrent
        length=q.shape[1]
        if grad.shape[1] != pq.shape[1]:
            grad=torch.cat((grad,grad.new_zeros(
                (grad.shape[0],pq.shape[1]-length,*grad.shape[2:]))),1)
        need_packed=any(needs[i] for i in (0,1,2,5))
        mn=[needs[8],needs[9],needs[10],needs[11],need_packed,need_packed]
        mg=matrix(pq,pg,scale,pk,pv,pr,pm,pl,*aux,
                  grad,pq.dtype,pk.dtype,layer_idx,strict,mn)
        if need_packed:
            dq,dk,dv,dg=packed(q,k,v,idx,pos,out,rowmax,inv,
                _unpad_gradient(mg[4],length),_unpad_gradient(mg[5],length),lc,nv,scale)
            if lc is None:dg=None
            dq,dk,dv=dq.to(q.dtype),dk.to(k.dtype),dv.to(v.dtype)
        else:dq=dk=dv=dg=None
        result=[dq,dk,dv,None,None,dg,None,None,
                _unpad_gradient(mg[0],length,True),
                _unpad_gradient(mg[1],length,True),
                _unpad_gradient(mg[2],length),
                _unpad_gradient(mg[3],length),None]
        return [g if n else None for g,n in zip(result,needs)]
    monkeypatch.setattr(torch.ops.ark, "attention_bwd", joint)
