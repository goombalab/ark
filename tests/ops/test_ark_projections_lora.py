"""Ark LoRA projection accuracy, gradients, ownership and replay."""

import copy
import pytest
import torch
import torch.nn.functional as F
from fla.ops.ark.projections import _prepare_qkv_features
from tests.models.ark_test_helpers import _tiny_layer
from tests.ops.test_ark_layer_interfaces import _ordinary_qkv
import fla.ops.ark.projections as p
from fla.modules import linear
from tests.models.ark_test_helpers import restore_projection_samples

# Ark lora projections

def layer(ranks=(64, 64)):
    return _tiny_layer(hidden_size=2560, num_heads=20, num_kv_heads=4,
                       num_state_heads=4, head_qk_dim=128, head_v_dim=128,
                       lora_rank_q=ranks[0], lora_rank_k=ranks[1], packed_projections=True).cuda().bfloat16().eval()


def projected(a, x):
    return _prepare_qkv_features(a, a.input_proj(x))


def oracle(a, x, *, round_gemms=False):
    def linear(value, weight):
        result = F.linear(value.double(), weight.double())
        return result.to(x.dtype).double() if round_gemms else result
    q, k, v = [linear(x, m.weight)
               for m in (a.input_proj.q_proj, a.input_proj.k_proj, a.input_proj.v_proj)]
    qf, kf = q, k
    if a.num_state_heads != a.num_kv_heads:
        kf = k.unflatten(-1, (a.num_kv_heads, a.head_qk_dim)).repeat_interleave(
            a.num_kv_groups, -2).flatten(-2)
    for name, rank in (("q_feature_preactivation", a.lora_rank_q), ("k_feature_preactivation", a.lora_rank_k)):
        if rank:
            down, up = a.input_proj.get_submodule(name)
            value = linear(linear(x, down.weight), up.weight)
            if name.startswith('q'):
                qf = qf + value
            else:
                kf = kf + value
    return q, k, v, qf, kf


@pytest.mark.parametrize('batch', [1, 3, 8, 16, 64, 512])
@pytest.mark.parametrize('ranks', [(64, 64), (0, 64), (64, 0), (7, 13)])
@torch.inference_mode()
def test_lora_projections_match_independent_oracle(batch, ranks, precision_policy):
    torch.manual_seed(85)
    a = layer(ranks)
    x = torch.randn(batch, 1, 5120, device='cuda', dtype=torch.bfloat16)[..., ::2]
    expected = oracle(a, x)
    baseline = _ordinary_qkv(a, x)
    actual = projected(a, x)
    for got, ref, base in zip(actual, expected, baseline):
        assert torch.isfinite(got).all()
        precision_policy.assert_close(got.flatten(-2).double(), ref,
                                      kind='forward', baseline=base.flatten(-2).double())


@torch.inference_mode()
def test_lora_projections_cuda_graph_replay_reads_live_weights():
    torch.manual_seed(86)
    a = layer()
    x = torch.randn(8, 1, 2560, device='cuda', dtype=torch.bfloat16)
    identities = [id(p) for p in a.parameters()]
    keys = list(a.state_dict())
    up_pointers = [a.input_proj.q_feature_preactivation[1].weight.data_ptr(), a.input_proj.k_feature_preactivation[1].weight.data_ptr()]
    for _ in range(3):
        projected(a, x)
    assert up_pointers == [a.input_proj.q_feature_preactivation[1].weight.data_ptr(), a.input_proj.k_feature_preactivation[1].weight.data_ptr()]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = projected(a, x)
    for _ in range(3):
        checkpoint = {name: p.clone() for name, p in a.state_dict().items()}
        checkpoint['input_proj.q_feature_preactivation.1.weight'].mul_(0.5)
        checkpoint['input_proj.k_feature_preactivation.0.weight'].mul_(0.5)
        a.load_state_dict(checkpoint)
        x.normal_()
        graph.replay()
        for got, ref in zip(actual, _ordinary_qkv(a, x)):
            torch.testing.assert_close(got, ref, rtol=0, atol=0)
    assert identities == [id(p) for p in a.parameters()]
    assert keys == list(a.state_dict())
    assert "_decode_lora_up" not in a.__dict__
    old = a.input_proj.q_feature_preactivation[1].weight.data_ptr()
    a.input_proj.q_feature_preactivation[1].weight = torch.nn.Parameter(a.input_proj.q_feature_preactivation[1].weight.clone())
    projected(a, x)
    replacement = a.input_proj.q_feature_preactivation[1].weight.data_ptr()
    assert replacement != old
    projected(a, x)
    assert a.input_proj.q_feature_preactivation[1].weight.data_ptr() == replacement
    a.float()
    assert '_decode_lora_up' not in a.__dict__


def test_lora_projections_preserve_training_gradients_after_packing():
    torch.manual_seed(87)
    a = layer((7, 13))
    ref = copy.deepcopy(a)
    optimizers = [torch.optim.AdamW(m.parameters(), lr=.01) for m in (a, ref)]
    with torch.inference_mode():
        projected(a, torch.randn(3, 1, 2560, device='cuda', dtype=torch.bfloat16))
    a.float().train(); ref.float().train()
    x = torch.randn(3, 1, 2560, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    xr = x.detach().clone().requires_grad_(True)
    for m, inp in ((a, x), (ref, xr)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = _ordinary_qkv(m, inp)
            loss = out[3].float().square().mean() + out[4].float().square().mean()
        loss.backward()
        assert all(p.dtype == torch.float32 and (p.grad is None or p.grad.dtype == torch.float32) for p in m.parameters())
    torch.testing.assert_close(x.grad, xr.grad, rtol=0, atol=0)
    for (n, p), (_, r) in zip(a.named_parameters(), ref.named_parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, r.grad, rtol=0, atol=0, msg=n)
    for optimizer in optimizers:
        optimizer.step()
    for (n, p), (_, r) in zip(a.named_parameters(), ref.named_parameters()):
        torch.testing.assert_close(p, r, rtol=0, atol=0, msg=n)


@torch.inference_mode()
def test_lora_projections_preserve_hooks_and_tied_weights():
    a = layer()
    handle = a.input_proj.q_feature_preactivation[1].register_forward_hook(lambda m, i, o: o * 2)
    x = torch.randn(3, 1, 2560, device='cuda', dtype=torch.bfloat16)
    for got, ref in zip(projected(a, x), _ordinary_qkv(a, x)):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
    handle.remove()
    # Independent storage supports explicit tied parameters without stale packed views.
    a.input_proj.pack = False
    a.input_proj.k_feature_preactivation[0].weight = a.input_proj.q_feature_preactivation[0].weight
    for got, ref in zip(projected(a, x), _ordinary_qkv(a, x)):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
@torch.inference_mode()
def test_lora_projections_match_native_modules_across_storage_dtypes(dtype):
    a = layer().to(dtype)
    x = torch.randn(3, 1, 2560, device='cuda', dtype=dtype)
    for got, ref in zip(projected(a, x), _ordinary_qkv(a, x)):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
    assert '_decode_lora_up' not in a.__dict__


@pytest.mark.parametrize('scale', [1., 1024., 1e10])
@torch.inference_mode()
def test_lora_projections_cancellation_preserves_bf16_boundaries(scale, precision_policy):
    a = layer((7, 13))
    for m in (a.input_proj.q_proj, a.input_proj.k_proj):
        m.weight.zero_(); m.weight[:, 0] = scale; m.weight[:, 1] = .5
    for seq in (a.input_proj.q_feature_preactivation, a.input_proj.k_feature_preactivation):
        seq[0].weight.zero_(); seq[0].weight[0, 0] = 1.
        seq[1].weight.zero_(); seq[1].weight[:, 0] = -scale
    x = torch.ones(3, 1, 2560, device='cuda', dtype=torch.bfloat16)
    # nn.Linear materializes BF16 after each GEMM. For example 1024 + .5
    # rounds to 1024 before the LoRA add; preserving that boundary gives zero,
    # whereas an unrounded three-GEMM expression incorrectly expects .5.
    base, expected = _ordinary_qkv(a, x), oracle(a, x, round_gemms=True)
    for got, ref, low in zip(projected(a, x), expected, base):
        torch.testing.assert_close(got, low, rtol=0, atol=0)
        precision_policy.assert_close(got.flatten(-2).double(), ref, kind='forward',
                                      baseline=low.flatten(-2).double())


# Ark grouped lora

def ordinary(xq, xk, wq, wk, bq, bk):
    return (bq + F.linear(xq, wq), bk + F.linear(xk, wk))

@pytest.mark.parametrize('used', [3, 4])
@pytest.mark.parametrize('strided', [False, True])
@pytest.mark.parametrize('rank', [4, 7, 64])
def test_grouped_lora_partial_output_gradients_match_oracle(used, strided, rank, precision_policy, monkeypatch):
    torch.manual_seed(34)
    candidate = linear.grouped_lora_up
    rng_state = torch.random.get_rng_state()
    a = _tiny_layer(hidden_size=64, num_heads=4, num_kv_heads=2, num_state_heads=2,
                    head_qk_dim=16, head_v_dim=16, lora_rank_q=rank, lora_rank_k=4,
                    use_output_gate=True).cuda().float().train()
    restore_projection_samples(a, rng_state, replacement_q_rank=rank)
    ref = copy.deepcopy(a).double()
    x = torch.randn(2, 17, 128 if strided else 64, device='cuda')
    if strided:
        x = x[..., ::2]
    x.requires_grad_()
    xr = x.detach().double().requires_grad_()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        monkeypatch.setattr(linear, 'grouped_lora_up', ordinary)
        b = p.project_ark(a, x)
        monkeypatch.setattr(linear, 'grouped_lora_up', candidate)
        y = p.project_ark(a, x)
    monkeypatch.setattr(linear, 'grouped_lora_up', ordinary)
    r = p.project_ark(ref, xr)
    go = torch.randn_like(y[used])
    ag = torch.autograd.grad(y[used], (x, *a.parameters()), go, allow_unused=True)
    bg = torch.autograd.grad(b[used], (x, *a.parameters()), go.to(b[used].dtype), allow_unused=True)
    rg = torch.autograd.grad(r[used], (xr, *ref.parameters()), go.double(), allow_unused=True)
    precision_policy.assert_close(y[used].double(), r[used], baseline=b[used].double(), kind='forward')
    for av, bv, rv in zip(ag, bg, rg):
        assert (av is None) == (rv is None)
        if av is not None:
            precision_policy.assert_close(av.double(), rv, baseline=bv.double(), kind='backward')

@pytest.mark.parametrize("tokens", [513, 1025, 2047, 2048, 2049, 4097, 8191, 8192, 8193])
@pytest.mark.parametrize("used", ["q", "k", "both"])
def test_grouped_lora_split_gradients(tokens, used, precision_policy):
    from fla.modules.linear import grouped_lora_up
    torch.manual_seed(133)
    nq, nk, rank = 2560, 512, 64
    args = (
        torch.randn(1, tokens, rank, device="cuda", dtype=torch.bfloat16, requires_grad=True),
        torch.randn(1, tokens, rank, device="cuda", dtype=torch.bfloat16, requires_grad=True),
        (torch.randn(nq, rank, device="cuda") / rank**.5).requires_grad_(),
        (torch.randn(nk, rank, device="cuda") / rank**.5).requires_grad_(),
        torch.randn(1, tokens, nq, device="cuda", dtype=torch.bfloat16, requires_grad=True),
        torch.randn(1, tokens, nk, device="cuda", dtype=torch.bfloat16, requires_grad=True),
    )
    refs = tuple(x.detach().double().requires_grad_() for x in args)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = grouped_lora_up(*args)
        baseline = ordinary(*args)
    expected = ordinary(*refs)
    ids = [0, 1] if used == "both" else [0 if used == "q" else 1]
    gs = [torch.randn_like(actual[i]) for i in ids]
    ag = torch.autograd.grad([actual[i] for i in ids], args, gs, allow_unused=True)
    bg = torch.autograd.grad([baseline[i] for i in ids], args, gs, allow_unused=True)
    rg = torch.autograd.grad([expected[i] for i in ids], refs, [g.double() for g in gs], allow_unused=True)
    for a, b, r in zip(actual, baseline, expected):
        precision_policy.assert_close(a.double(), r, baseline=b.double(), kind="forward")
    for a, b, r in zip(ag, bg, rg):
        assert (a is None) == (r is None)
        if a is not None:
            precision_policy.assert_close(a.double(), r, baseline=b.double(), kind="backward")
