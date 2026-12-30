"""Pack kv coverage."""

import pytest
import torch
from tests.ops.ark_packing_reference import pack_reference

from fla.ops.ark.packed_forgetting_attention.pack_kv import _pack_kv_bwd_op, fused_pack_kv

# Bitwise parity: fused Triton pack kernel vs the eager compress_kv pipeline.
#
# For random isexp densities {0, 0.06, 0.5, 1.0} across shapes/dtypes:
#   1. forward: Kc / Vc / key_idx / n_valid must be torch.equal to the original
#      compress_kv (the eager reference) vs fused_pack_kv directly;
#   2. backward: autograd.grad of (Kc*r1).sum() + (Vc*r2).sum() w.r.t. K and V
#      must match the original path bitwise;
#   3. routing: compress_kv with CUDA inputs dispatches to the fused op
#      and reproduces the eager results.
#
# Collected by pytest and also runnable directly with one GPU:
# ``python tests/ops/test_pack_kv.py``.

# Regression: fused pack_kv must train under torch.compile.
#
# The fused pack_kv backward used `aten.nonzero` (data-dependent output shape),
# which raised DynamicOutputShapeException inside the AOTAutograd backward graph
# when training with --training.compile. This reproduces that path (compiled
# forward + backward) and asserts:
#   1. no compile error is raised, and
#   2. dK/dV from the compiled path match the eager compress_kv backward bitwise
#      (the Triton indexed writes are collision-free, so parity is exact).
#
# Collected by pytest and also runnable directly with one GPU:
# ``python tests/ops/test_pack_kv.py``.

_DTYPES = (torch.bfloat16, torch.float32)


_DENSITIES = (0.0, 0.06, 0.5, 1.0)


_SHAPES = (
    (2, 128, 2, 64, 64),
    (4, 2048, 2, 64, 64),
    (3, 128, 4, 128, 64),
    (2, 2048, 4, 128, 64),
)


def check_equal(name, a, b):
    if torch.equal(a, b):
        return
    af, bf = a.float(), b.float()
    n_bad = (af != bf).sum().item()
    dmax = (af - bf).abs().max().item()
    raise AssertionError(f"{name}: {n_bad} mismatches, max|diff|={dmax}")


def run_case(B, T, H, D, Dv, density, dtype, execution=None):
    from fla.ops.ark.packed_forgetting_attention.pack_kv import fused_pack_kv
    from fla.ops.ark.packed_forgetting_attention.pack_kv import compress_kv

    tag = f"pack[B={B} T={T} H={H} d={density} {str(dtype).split('.')[-1]}]"
    torch.manual_seed(
        hash((B, T, H, D, Dv, int(density * 100))) % (2**31)
    )

    K = torch.randn(B, T, H, D, device="cuda", dtype=dtype)
    V = torch.randn(B, T, H, Dv, device="cuda", dtype=dtype)
    # density 0.0 -> all false; 1.0 -> all true (rand in [0, 1)).
    isexp = torch.rand(B, T, H, device="cuda") < density

    r1 = torch.randn(B, T, H, D, device="cuda", dtype=dtype)
    r2 = torch.randn(B, T, H, Dv, device="cuda", dtype=dtype)

    def run(fn, production=False):
        Kg = K.detach().clone().requires_grad_(True)
        Vg = V.detach().clone().requires_grad_(True)
        call = execution.operator(fn, (Kg, Vg, isexp)) if production and execution is not None else fn
        Kc, Vc, key_idx, n_valid = call(Kg, Vg, isexp)
        loss = (Kc * r1).sum() + (Vc * r2).sum()
        dK, dV = torch.autograd.grad(loss, (Kg, Vg))
        return Kc, Vc, key_idx, n_valid, dK, dV

    ref = run(pack_reference)
    new = run(fused_pack_kv, production=True)
    for nm, a, b in zip(
        ("Kc", "Vc", "key_idx", "n_valid", "dK", "dV"), ref, new
    ):
        check_equal(f"{tag} {nm}", a, b)
    routed = run(lambda k, v, m: compress_kv(k, v, m))

    for nm, a, b in zip(
        ("Kc", "Vc", "key_idx", "n_valid", "dK", "dV"), ref, routed
    ):
        check_equal(f"{tag} routed {nm}", a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='pack_kv requires CUDA')
@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda value: str(value).split(".")[-1])
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("shape", _SHAPES)
def test_pack_kv_forward_and_backward_bitwise(shape, density, dtype, ark_execution):
    run_case(*shape, density, dtype, execution=ark_execution)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for test_pack_kv")
    for dtype in _DTYPES:
        for density in _DENSITIES:
            for shape in _SHAPES:
                run_case(*shape, density, dtype)
    print("PACK_KV: ALL OK")


_COMPILED_SHAPES = ((2, 128, 2, 64, 64), (4, 2048, 2, 128, 64))


def run_compiled_case(B, T, H, D, Dv, density, dtype):
    from fla.ops.ark.packed_forgetting_attention.pack_kv import fused_pack_kv

    tag = f"compile[B={B} T={T} H={H} d={density} {str(dtype).split('.')[-1]}]"
    torch.manual_seed(
        hash((B, T, H, D, Dv, int(density * 100))) % (2**31)
    )

    K = torch.randn(B, T, H, D, device="cuda", dtype=dtype)
    V = torch.randn(B, T, H, Dv, device="cuda", dtype=dtype)
    isexp = torch.rand(B, T, H, device="cuda") < density
    r1 = torch.randn(B, T, H, D, device="cuda", dtype=dtype)
    r2 = torch.randn(B, T, H, Dv, device="cuda", dtype=dtype)

    def loss_of(fn, Kg, Vg):
        Kc, Vc, _, _ = fn(Kg, Vg, isexp)
        return (Kc * r1).sum() + (Vc * r2).sum()

    Kg = K.detach().clone().requires_grad_(True)
    Vg = V.detach().clone().requires_grad_(True)
    loss_of(pack_reference, Kg, Vg).backward()
    ref_dK, ref_dV = Kg.grad, Vg.grad


    # compiled fused path (reproduces the --training.compile training backward)
    compiled = torch.compile(lambda k, v: loss_of(fused_pack_kv, k, v))
    Kg2 = K.detach().clone().requires_grad_(True)
    Vg2 = V.detach().clone().requires_grad_(True)
    compiled(Kg2, Vg2).backward()
    check_equal(f"{tag} dK", ref_dK, Kg2.grad)
    check_equal(f"{tag} dV", ref_dV, Vg2.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='pack_kv compile test requires CUDA')
@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda value: str(value).split(".")[-1])
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("shape", _COMPILED_SHAPES)
def test_pack_kv_compiled_backward_bitwise(shape, density, dtype):
    run_compiled_case(*shape, density, dtype)


def compiled_main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for test_pack_kv_compile")
    for dtype in _DTYPES:
        for density in _DENSITIES:
            for shape in _COMPILED_SHAPES:
                run_compiled_case(*shape, density, dtype)
    print("PACK_KV_COMPILE: ALL OK (compiles + bitwise grad parity)")


@pytest.mark.parametrize('counts',[False,True])
@pytest.mark.parametrize('which',[0,1])
@pytest.mark.parametrize('compiled',[False,True])
def test_single_peer_unpack(which, compiled, monkeypatch, counts):
    k = torch.randn(1,17,2,7,device='cuda',requires_grad=True)
    v = torch.randn(1,17,2,9,device='cuda',requires_grad=True)
    mask = torch.rand(1,17,2,device='cuda') > .5
    seen = []
    backward = _pack_kv_bwd_op._backward_fn
    def checked(ctx,*grads):
        assert grads[1-which] is None
        seen.append(True)
        return backward(ctx,*grads)
    monkeypatch.setattr(_pack_kv_bwd_op,'_backward_fn',checked)
    def pack(k,v):return fused_pack_kv(k,v,mask,return_causal_counts=counts)[which]
    fn = torch.compile(pack, fullgraph=True) if compiled else pack
    out = fn(k,v)
    first = torch.autograd.grad(out.square().sum(), (k,v)[which],create_graph=not compiled)[0]
    expected = 2*(k,v)[which]*mask[...,None]
    torch.testing.assert_close(first,expected,atol=0,rtol=0)
    if not compiled:
        second = torch.autograd.grad(first.sum(),(k,v)[which])[0]
        torch.testing.assert_close(second,2*mask[...,None].expand_as(second).float(),atol=0,rtol=0)
        assert seen
    idx = fused_pack_kv(k,v,mask)[2]
    grads = [None,None];grads[which] = torch.ones_like(out)
    result = _pack_kv_bwd_op(*grads,idx,17)
    assert result[1-which] is None

if __name__ == "__main__":
    main()
    compiled_main()


@pytest.mark.parametrize("shape", [(2,17,3,65,33),(1,1025,4,128,128)])
@pytest.mark.parametrize("retention", [0., .1, 1.])
@pytest.mark.parametrize("dtype", [torch.bfloat16,torch.float32])
def test_counts_unpack_writes_all_rows(shape, retention, dtype):
    from fla.ops.ark.packed_forgetting_attention.pack_kv import _launch_fused_unpack_kv
    b,t,h,d,dv=shape
    torch.manual_seed(731)
    k=torch.randn(b,t,h,d,device="cuda",dtype=dtype)
    v=torch.randn(b,t,h,dv,device="cuda",dtype=dtype)
    mask=torch.rand(b,t,h,device="cuda")<retention
    kc,vc,index,n,counts=fused_pack_kv(k,v,mask,capacity=t+3,return_causal_counts=True)
    # Noncontiguous upstream gradients, plus repeated allocator reuse.
    dk=torch.randn(*kc.shape,2,device="cuda",dtype=dtype)[...,0]
    dv_=torch.randn(*vc.shape,2,device="cuda",dtype=dtype)[...,0]
    expected=_launch_fused_unpack_kv(dk,dv_,index,t)
    for _ in range(3):
        actual=_launch_fused_unpack_kv(dk,dv_,index,t,causal_counts=counts)
        for a,e in zip(actual,expected):
            # Reindexing has an exact contract under both precision policies.
            torch.testing.assert_close(a,e,atol=0,rtol=0)


def test_packing_requires_cuda():
    from fla.ops.ark.packed_forgetting_attention.pack_kv import compress_kv, compress_kv_into

    k = torch.zeros(1, 4, 1, 3)
    mask = torch.ones(k.shape[:3], dtype=torch.bool)
    idx = torch.empty_like(mask, dtype=torch.long)
    counts = torch.empty(1, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="same CUDA device"):
        compress_kv(k, k, mask)
    with pytest.raises(ValueError, match="same CUDA device"):
        compress_kv_into(k, k, mask, k.clone(), k.clone(), idx, counts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("length,density", [(0, 0.), (65, 0.), (513, .25), (65, 1.)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_shrink_preserves_dense_counts_and_gradients(length, density, dtype):
    from fla.ops.ark.packed_forgetting_attention.pack_kv import compress_kv

    torch.manual_seed(37)
    k, v = [torch.randn(2, length, 3, d, device="cuda", dtype=dtype, requires_grad=True) for d in (7, 11)]
    mask = torch.rand(k.shape[:3], device="cuda") < density
    actual = compress_kv(k, v, mask, shrink=True, return_causal_counts=True)
    expected = pack_reference(k, v, mask, shrink=True, return_causal_counts=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grads = tuple(torch.randn_like(x) for x in actual[:2])
    dk, dv = torch.autograd.grad(actual[:2], (k, v), grads)
    if actual[0].size(1):
        ref = torch.autograd.grad(expected[:2], (k, v), grads)
    else:
        ref = torch.zeros_like(k), torch.zeros_like(v)
    torch.testing.assert_close((dk, dv), ref, rtol=0, atol=0)
