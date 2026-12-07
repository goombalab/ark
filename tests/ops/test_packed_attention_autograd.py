"""Packed attention autograd coverage."""

from contextlib import nullcontext

import pytest
import torch

from fla.ops.ark.packed_forgetting_attention import packed_causal as tc
from fla.ops.ark.packed_forgetting_attention.packed_causal import packed_causal_attention

from tests.ops.packed_attention_reference import (
    bounded_attention_reference as reference,
    packed_attention_reference,
)

# Packed attention autograd.

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("mode", ["qkv", "decay", "raw_decay", "constant", "no_grad", "inference"])
def test_normalization_saved_only_for_backward(mode, compiled, monkeypatch, precision_policy):
    torch.manual_seed(309)
    q = torch.randn(1, 33, 2, 32, device="cuda")
    k = torch.randn(1, 33, 1, 32, device="cuda")
    v = torch.randn_like(k)
    gate = -torch.rand(1, 33, 2, device="cuda") * .01
    if mode != "raw_decay":
        gate = gate.cumsum(1)
    for x in (q, k, v):
        x.requires_grad_(mode in ("qkv", "no_grad", "inference"))
    gate.requires_grad_(mode in ("decay", "raw_decay"))
    idx = torch.arange(33, device="cuda").view(1, 33, 1)
    pos = torch.zeros(1, 2, device="cuda", dtype=torch.int32)
    nv = torch.full((1, 1), 33, device="cuda", dtype=torch.int32)
    saves = []
    launch = tc._launch_packed_attention_forward

    def record(*args, **kwargs):
        saves.append(kwargs.get("save_normalization", False))
        return launch(*args, **kwargs)

    monkeypatch.setattr(tc, "_launch_packed_attention_forward", record)

    def call(q, k, v, gate):
        return tc.packed_causal_attention(
            q, k, v, key_idx=idx, q_pos_start=pos, n_valid=nv,
            scaling=32**-.5,
            **({"logf": gate} if mode == "raw_decay" else {"logf_cumsum": gate}),
        )

    if compiled:
        torch._dynamo.reset()
        call = torch.compile(call, fullgraph=True)
    context = torch.no_grad() if mode == "no_grad" else torch.inference_mode() if mode == "inference" else nullcontext()
    with context:
        actual = call(q, k, v, gate)
    needs_backward = mode in ("qkv", "decay", "raw_decay")
    assert saves and all(saved == needs_backward for saved in saves)
    assert all(x.requires_grad == needs_backward for x in actual)

    leaves = (q, k, v, gate)
    refs = tuple(x.detach().double().requires_grad_() for x in leaves)
    low = tuple(x.detach().clone().requires_grad_() for x in leaves)
    def ref(xs):
        lc = xs[3].cumsum(1) if mode == "raw_decay" else xs[3]
        return reference(*xs[:3], idx, pos, lc)
    expected, baseline = ref(refs), ref(low)
    for a, r, b, kind in zip(actual, expected, baseline, ("forward", "log")):
        precision_policy.assert_close(a.double(), r, baseline=b, kind=kind)
    if needs_backward:
        cotangents = tuple(torch.randn_like(x) for x in actual)
        active = [i for i, x in enumerate(leaves) if x.requires_grad]
        gradients = torch.autograd.grad(actual, [leaves[i] for i in active], cotangents)
        if mode == "raw_decay":
            # This is a dispatch contract: raw decay must retain the existing
            # training VJP when it is the only differentiable input. The dense
            # raw-decay accuracy coverage lives in test_packed_attention_reference.
            direct_gate = gate.detach().requires_grad_()
            # Prepare the canonical prefix independently of compilation: this
            # checks attention dispatch, not Inductor's different scan ordering.
            direct_prefix = direct_gate.cumsum(1, dtype=torch.float32)
            def training_call(prefix):
                return torch.ops.ark.packed_attn_fwd(
                    q, k, v, idx, pos, prefix,
                    nv, 32**-.5,
                )[:2]
            if compiled:
                training_call = torch.compile(training_call, fullgraph=True)
            direct = training_call(direct_prefix)
            direct_gradient, = torch.autograd.grad(direct, direct_gate, cotangents)
            assert torch.equal(gradients[0], direct_gradient)
            return
        targets = torch.autograd.grad(expected, [refs[i] for i in active], cotangents)
        low_grads = torch.autograd.grad(baseline, [low[i] for i in active], cotangents)
        for a, r, b in zip(gradients, targets, low_grads):
            precision_policy.assert_close(a.double(), r, baseline=b, kind="backward")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_compiled_attention_trajectory(precision_policy):
    torch.manual_seed(17)
    b, t, h, hk, d = 1, 65, 4, 1, 32
    inputs = [
        torch.randn(b, t, heads, d, device="cuda", dtype=torch.bfloat16)
        for heads in (h, hk, hk)
    ]
    inputs.append(-0.01 * torch.rand(b, t, hk, device="cuda"))
    idx = torch.arange(t, device="cuda")[None, :, None]
    nv = torch.full((b, hk), t, device="cuda", dtype=torch.int32)

    def fn(q, k, v, decay):
        return packed_causal_attention(
            q, k, v, key_idx=idx, n_valid=nv, logf_cumsum=decay, scaling=d**-0.5
        )

    compiled = torch.compile(fn, fullgraph=True)
    params = [[x.clone().requires_grad_() for x in inputs] for _ in range(2)]
    for step in range(60):
        outputs = [f(*p) for f, p in zip((fn, compiled), params)]
        grads = []
        for out, p in zip(outputs, params):
            loss = out[0].square().mean() + out[1].square().mean()
            grads.append(torch.autograd.grad(loss, p))
        # Atomic dQ accumulation is numerically repeatable, not bitwise
        # deterministic. Check both independently evolving trajectories against
        # the common FP64 oracle and BF16 baseline at every step, using the
        # selected policy rather than an unrelated fixed absolute threshold.
        refp = [x.detach().double().requires_grad_() for x in params[0]]
        lowp = [x.detach().clone().requires_grad_() for x in params[0]]
        ref = packed_attention_reference(
            *refp[:3], None, refp[3], d**-0.5, idx, n_valid=nv
        )
        low = packed_attention_reference(
            *lowp[:3], None, lowp[3], d**-0.5, idx, n_valid=nv,
            compute_dtype=torch.bfloat16,
        )
        rg = torch.autograd.grad(ref[0].square().mean() + ref[1].square().mean(), refp)
        lg = torch.autograd.grad(low[0].square().mean() + low[1].square().mean(), lowp)
        for out, grad in zip(outputs, grads):
            for a, r, base, kind in zip(
                out + tuple(grad), ref + tuple(rg), low + tuple(lg),
                ("forward", "log", "backward", "backward", "backward", "backward"),
            ):
                precision_policy.assert_close(a.double(), r, baseline=base, kind=kind)
        with torch.no_grad():
            for p, gr in zip(params, grads):
                for x, gx in zip(p, gr):
                    x.add_(gx, alpha=-1e-3)


@pytest.mark.parametrize('which',[0,1])
def test_attention_unused_cotangents(which, monkeypatch):
    from fla.ops.ark.packed_forgetting_attention import packed_causal as impl
    backward = impl._packed_attn_fwd_op._backward_fn
    seen = []
    def checked(ctx,go,gl,gm,gi,gs):
        assert gm is None and gi is None and gs is None
        seen.append((go is None, gl is None))
        return backward(ctx,go,gl,gm,gi,gs)
    monkeypatch.setattr(impl._packed_attn_fwd_op,'_backward_fn',checked)
    q=torch.randn(1,17,2,16,device='cuda',requires_grad=True)
    k=torch.randn_like(q,requires_grad=True)
    v=torch.randn_like(q,requires_grad=True)
    idx=torch.arange(17,device="cuda").view(1,17,1).expand(1,17,2).contiguous()
    def run():return impl.packed_causal_attention(q,k,v,key_idx=idx,scaling=.25)
    out=run();up=[torch.zeros_like(x) for x in out];up[which].normal_()
    expected=torch.autograd.grad(out,(q,k,v),up)
    out=run();actual=torch.autograd.grad(out[which],(q,k,v),up[which])
    assert seen[-1] == (which==1,which==0)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
