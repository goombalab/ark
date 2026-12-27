"""Public matrix prefill: independent forward, state, and six-gradient contracts."""

# Accuracy tests must use the precision_policy fixture selected by --precision.
# Validate multiple policies with separate pytest runs, not loops or parameters.
import pytest
import torch
from tests.ops.ark_log_feature_reference import (
    normalized_log_feature_gla_reference,
    merge_log_barycenters,
)
from tests.ark_low_precision_baseline import eager_log_feature_prefill
from fla.ops.ark.log_state_recurrence.chunk import _pad_final_chunk
from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill
from fla.ops.ark.log_state_recurrence.chunk_fwd import chunk_log_state_gla_fwd as fwd


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class Matrix:
    @staticmethod
    def apply(q, k, v, g, r, tm, tl, scale):
        return normalized_ark_log_feature_prefill(
            q, k, v, g, r, tm, tl, scale=scale, strict_positive=False
        )


@pytest.mark.parametrize(
    "T,HQ,HS,D,V,mode",
    [
        (1, 1, 1, 1, 1, "normal"),
        (17, 4, 2, 7, 9, "normal"),
        (65, 4, 2, 16, 16, "reset"),
        (129, 4, 2, 16, 16, "normal"),
        (64, 4, 2, 16, 16, "constant"),
        (128, 4, 2, 16, 16, "constant"),
        (193, 4, 2, 16, 16, "constant"),
        (257, 6, 3, 31, 33, "reset"),
        (65, 4, 2, 16, 16, "absent"),
        (64, 4, 2, 16, 16, "empty"),
        (128, 4, 2, 16, 16, "skew"),
        (128, 4, 2, 16, 16, "extreme"),
        (64, 16, 4, 64, 64, "normal"),
        (64, 16, 4, 128, 128, "reset"),
        # Multi-chunk D128/V128 exercises the boundary-gradient launch.
        (65, 4, 2, 128, 128, "normal"),
        (128, 4, 2, 128, 128, "reset"),
        (129, 4, 2, 128, 128, "extreme"),
        (129, 4, 2, 128, 128, "absent"),
        (129, 4, 2, 128, 128, "empty"),
        # Long H100 D128 uses split contraction/finalization; cover padding
        # on both sides of its 4096-token launch boundary with the same oracle.
        (4031, 2, 1, 128, 128, "normal"),
        (4095, 2, 1, 128, 128, "normal"),
        (4097, 2, 1, 128, 128, "reset"),
        # Nearby dimensions must retain the original launch.
        (129, 4, 2, 127, 128, "normal"),
        (129, 4, 2, 128, 127, "normal"),
    ],
)
def test_matrix_prefill_forward_and_gradients_match_oracle(T, HQ, HS, D, V, mode, precision_policy, B=1, seed=709,
                   value_dtype=torch.bfloat16):
    torch.manual_seed(seed)
    shape = (B, T)
    q = torch.randn(*shape, HQ, D, device="cuda") * 0.3
    k = torch.randn(*shape, HS, D, device="cuda") * 0.3
    v = torch.randn(*shape, HS, V, device="cuda", dtype=value_dtype)
    g = -torch.rand(*shape, HS, device="cuda") * 0.1
    tm = torch.randn(*shape, HQ, V, device="cuda")
    tl = torch.randn(*shape, HQ, device="cuda")
    r = torch.rand(*shape, HS, device="cuda") > 0.3
    if mode == "reset":
        g[:, 0::31] = -torch.inf
    if mode == "constant":
        v.fill_(1.0)
        tm.zero_()
        tl.fill_(-torch.inf)
        r.fill_(True)
    if mode == "empty":
        r.fill_(False)
    if mode == "skew":
        r[:, :, 0] = False
        r[:, :, -1] = True
    if mode == "extreme":
        q *= 100
        k *= 100
        g *= 100
    if mode == "absent":
        q[..., ::3] = -torch.inf
        k[..., ::3] = -torch.inf
    # Keep the original FP32 coordinates as a separate stress test.
    grad = torch.randn(B, T, HQ, V, device=v.device, dtype=v.dtype)
    for dtype in (torch.float32, torch.bfloat16):
        _check_matrix_values(q.to(dtype), k.to(dtype), v, g, r, tm, tl, grad, precision_policy)


def _check_matrix_values(q, k, v, g, r, tm, tl, grad, precision_policy):
    T = q.shape[1]
    value_dtype = v.dtype
    vals = (q, k, v, g, tm, tl)
    scale = 0.125

    def leaves(dt=None):
        return tuple(x.detach().to(dt or x.dtype).requires_grad_() for x in vals)

    xs = leaves()
    actual = Matrix.apply(*xs[:4], r, *xs[4:], scale)
    ag = torch.autograd.grad(actual, xs, grad)
    assert actual.dtype == value_dtype
    assert all(a.dtype == x.dtype for a, x in zip(ag, xs))
    rs = leaves(torch.float64)
    rf = normalized_log_feature_gla_reference(*rs[:4], r, scale=scale)
    expected = merge_log_barycenters(rf.mean, rf.log_mass, rs[4], rs[5]).mean
    rg = torch.autograd.grad(expected, rs, grad.double())
    bs = leaves()
    base = eager_log_feature_prefill(*bs[:4], r, *bs[4:], scale=scale)
    bg = torch.autograd.grad(base, bs, grad)
    assert base.dtype == grad.dtype == actual.dtype
    assert all(a.dtype == b.dtype == x.dtype for a, b, x in zip(ag, bg, xs))
    # Required final-state writes are part of the forward contract.
    padded, _ = _pad_final_chunk(q, k, v, g, r, tm, tl)
    state = fwd(*padded[:5], scale=scale).final_state
    from tests.ark_low_precision_baseline import _merge_barycenters

    bm = torch.zeros_like(rf.final_state.mean, dtype=torch.float32)
    bl = torch.full_like(rf.final_state.log_mass, -torch.inf, dtype=torch.float32)
    for token in range(T):
        decayed = bl + g[:, token, :, None]
        bm = torch.where(torch.isfinite(decayed)[..., None], bm, 0.0)
        incoming = torch.where(r[:, token, :, None], k[:, token], -torch.inf)
        bm, bl = _merge_barycenters(
            bm, decayed, v[:, token, :, None, :].float().expand_as(bm), incoming
        )
    assert torch.equal(
        torch.isneginf(state.log_mass), torch.isneginf(rf.final_state.log_mass)
    )
    precision_policy.assert_close(
        actual.double(), expected, baseline=base.double(), kind="forward"
    )
    precision_policy.assert_close(
        state.mean.double(), rf.final_state.mean, baseline=bm.double(), kind="state"
    )
    mask = torch.isfinite(rf.final_state.log_mass)
    if mask.any():
        precision_policy.assert_close(
            state.log_mass[mask].double(),
            rf.final_state.log_mass[mask],
            baseline=bl[mask].double(),
            kind="log",
        )
    for name, a, o, b in zip(
        ["q", "k", "v", "gate", "attention", "attention_log"], ag, rg, bg
    ):
        precision_policy.assert_close(
            a.double(),
            o,
            baseline=b.double(),
            kind="backward",
            msg=lambda err: f"{name}: {err}",
        )


run_case = test_matrix_prefill_forward_and_gradients_match_oracle


@pytest.mark.parametrize(
    "B,T,D,mode,seed",
    [
        (2, 65, 64, "normal", 1109),
        (2, 129, 64, "reset", 1109),
        (8, 64, 64, "skew", 1109),
        (1, 1024, 64, "normal", 1109),
        (8, 1024, 64, "normal", 1109),
        (1, 64, 128, "reset", 1109),
    ],
)
def test_matrix_prefill_forward_and_gradients_match_oracle_across_batch_sizes(B, T, D, mode, seed, precision_policy):
    run_case(T, 16, 4, D, D, mode, precision_policy, B, seed)


"""Group-head and long D128 reference checks for the shared matrix VJP."""


@pytest.mark.parametrize(
    "B,T,HQ,HS,D,V,mode,seed",
    [
        (1, 33, 6, 2, 17, 31, "normal", 1201),
        (2, 65, 6, 2, 31, 33, "reset", 1201),
        (1, 129, 3, 1, 16, 16, "skew", 1201),
        (1, 257, 4, 4, 64, 64, "normal", 1201),
        (1, 1024, 16, 4, 128, 128, "normal", 1201),
        (2, 257, 16, 4, 64, 64, "extreme", 1201),
    ],
)
def test_matrix_prefill_forward_and_gradients_match_oracle_across_head_groups(B, T, HQ, HS, D, V, mode, seed, precision_policy):
    test_matrix_prefill_forward_and_gradients_match_oracle(T, HQ, HS, D, V, mode, precision_policy, B=B, seed=seed)


"""Keep the existing positive sub-ULP mass contract with BF16 values."""


@pytest.mark.parametrize(
    "T,tail,gap,coordinate",
    [(64, 1, 40.0, "token"), (128, 64, 20.0, "final"), (64, 33, 40.0, "final")],
)
def test_matrix_prefill_preserves_sub_ulp_mass_tail(T, tail, gap, coordinate, precision_policy):
    q = torch.zeros((1, T, 1, 1), device="cuda")
    k = torch.full_like(q, -torch.inf)
    k[:, 0] = 0.0
    k[:, tail] = -gap
    v = torch.zeros((1, T, 1, 1), device="cuda", dtype=torch.bfloat16)
    gate = torch.zeros((1, T, 1), device="cuda")
    route = torch.zeros_like(gate, dtype=torch.bool)
    route[:, 0] = True
    route[:, tail] = True
    result = fwd(q, k, v, gate, route, scale=1.0)
    mean, log, state = result.linear_mean, result.linear_log, result.final_state
    actual = log[0, tail, 0] if coordinate == "token" else state.log_mass[0, 0, 0]
    expected = torch.log1p(
        torch.exp(torch.tensor(-gap, device="cuda", dtype=torch.float64))
    )
    assert actual.item() > 0.0, (actual.item(), expected.item())
    precision_policy.assert_close(actual.double(), expected, kind="log")
    torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=0.0)


"""Finite small/large BF16 values with compensating finite cotangents."""


@pytest.mark.parametrize(
    "value_scale,grad_scale",
    [(1e-38, 1e37), (1e30, 1e-29), ((1e-38, 1e30), (1e37, 1e-29))],
)
def test_matrix_prefill_gradients_preserve_compensating_scales(value_scale, grad_scale, precision_policy):
    torch.manual_seed(42)
    HS = len(value_scale) if isinstance(value_scale, tuple) else 1
    B, T, HQ, D, V = 1, 70, 4, 32, 32
    if isinstance(value_scale, tuple):
        value_scale = torch.tensor(value_scale, device="cuda").view(1, 1, HS, 1)
        grad_scale = (
            torch.tensor(grad_scale, device="cuda")
            .repeat_interleave(HQ // HS)
            .view(1, HQ, 1)
        )
    q = torch.randn(B, T, HQ, D, device="cuda") * 0.3
    k = torch.randn(B, T, HS, D, device="cuda") * 0.3
    value = (torch.randn(B, T, HS, V, device="cuda") * value_scale).bfloat16()
    gate = torch.full((B, T, HS), -0.1, device="cuda")
    route = torch.ones(B, T, HS, device="cuda", dtype=torch.bool)
    route[:, 7] = False
    attention = torch.zeros(B, T, HQ, V, device="cuda")
    log = torch.full((B, T, HQ), -torch.inf, device="cuda")
    cot = torch.zeros_like(attention, dtype=torch.bfloat16)
    cot[:, -1] = (torch.randn(B, HQ, V, device="cuda") * grad_scale).bfloat16()
    for dtype in (torch.float32, torch.bfloat16):
        source = (q.to(dtype), k.to(dtype), value, gate, attention, log)
        _check_compensating_scales(source, route, cot, precision_policy)


def _check_compensating_scales(source, route, cot, precision_policy):
    def leaves(dtype=None):
        return tuple(x.detach().to(dtype or x.dtype).requires_grad_() for x in source)

    xs = leaves()
    actual = Matrix.apply(*xs[:4], route, *xs[4:], 0.125)
    ag = torch.autograd.grad(actual, xs, cot)
    rs = leaves(torch.float64)
    rr = normalized_log_feature_gla_reference(*rs[:4], route, scale=0.125)
    expected = merge_log_barycenters(rr.mean, rr.log_mass, rs[4], rs[5]).mean
    rg = torch.autograd.grad(expected, rs, cot.double())
    bs = leaves()
    base = eager_log_feature_prefill(*bs[:4], route, *bs[4:], scale=0.125)
    bg = torch.autograd.grad(base, bs, cot)
    for name, a, r, b in [("output", actual, expected, base)] + list(
        zip(["q", "k", "value", "gate", "attention", "attention_log"], ag, rg, bg)
    ):
        precision_policy.assert_close(
            a.double(),
            r,
            baseline=b.double(),
            kind="forward" if name == "output" else "backward",
            msg=lambda msg: f"{name}: {msg}",
        )


@pytest.mark.parametrize("T,HQ,HS,D,V", [(64, 16, 4, 64, 64), (70, 9, 1, 128, 65)])
@pytest.mark.parametrize("value_dtype", [
    torch.bfloat16,
    pytest.param(torch.float32, marks=pytest.mark.xfail(
        reason="FP32 value inputs are outside the BF16 production path", strict=False,
    )),
])
def test_matrix_prefill_training_and_inference_share_forward(T, HQ, HS, D, V, value_dtype):
    torch.manual_seed(11)
    q = torch.randn(1, T, HQ, D, device="cuda", requires_grad=True)
    k = torch.randn(1, T, HS, D, device="cuda", requires_grad=True)
    v = torch.randn(
        1, T, HS, V, device="cuda", dtype=value_dtype, requires_grad=True
    )
    g = -torch.rand(1, T, HS, device="cuda")
    r = torch.rand(1, T, HS, device="cuda") > 0.3
    tm = torch.randn(1, T, HQ, V, device="cuda")
    tl = torch.randn(1, T, HQ, device="cuda")
    train, ts = normalized_ark_log_feature_prefill(
        q, k, v, g, r, tm, tl, scale=0.125, output_final_state=True
    )
    with torch.inference_mode():
        infer, is_ = normalized_ark_log_feature_prefill(
            q, k, v, g, r, tm, tl, scale=0.125, output_final_state=True
        )
    torch.testing.assert_close(train, infer, rtol=0, atol=0)
    torch.testing.assert_close(ts.mean, is_.mean, rtol=0, atol=0)
    torch.testing.assert_close(ts.log_mass, is_.log_mass, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_public_autograd_and_fake_schema(dtype):
    torch.manual_seed(917)
    q = torch.randn(1, 64, 4, 17, device="cuda", requires_grad=True)
    k = torch.randn(1, 64, 2, 17, device="cuda", requires_grad=True)
    v = torch.randn(1, 64, 2, 19, device="cuda", dtype=dtype, requires_grad=True)
    gate = (-torch.rand(1, 64, 2, device="cuda")).requires_grad_()
    route = torch.ones(1, 64, 2, device="cuda", dtype=torch.bool)
    attention = torch.randn(1, 64, 4, 19, device="cuda", requires_grad=True)
    log = torch.randn(1, 64, 4, device="cuda", requires_grad=True)
    torch.library.opcheck(
        torch.ops.ark.log_feature_matrix_prefill_fwd.default,
        (q, k, v, gate, route, attention, log, 0.125, None, False, True),
    )


def test_matrix_forward_fp32_prefix_storage_contract():
    """Decay prefixes and matrix state use FP32 storage."""
    torch.manual_seed(1187)
    q = torch.randn(1, 128, 4, 64, device="cuda")
    k = torch.randn(1, 128, 2, 64, device="cuda")
    v = torch.randn(1, 128, 2, 64, device="cuda", dtype=torch.bfloat16)
    gate = -torch.rand(1, 128, 2, device="cuda")
    route = torch.ones(1, 128, 2, device="cuda", dtype=torch.bool)
    result = fwd(q, k, v, gate, route, scale=0.125)
    mean, log = result.linear_mean, result.linear_log
    state, aux = result.final_state, result.auxiliaries
    assert mean.dtype == log.dtype == torch.float32
    assert state.mean.dtype == state.log_mass.dtype == torch.float32
    assert aux[0].shape == (1, 2, 2, 64, 64)  # Two 64-token chunks.
    assert aux[4].dtype == torch.float32
    assert all(t.dtype != torch.float64 for t in aux)
    # Backward reuses the forward log scores. All eight slots hold real
    # tensors, with no serial slots or empty derivative placeholders.
    assert len(aux) == 8 and all(t.numel() for t in aux)
    scores = aux.log_scores
    assert scores.shape == (1, 128, 4, 64) and scores.dtype == torch.float32
    causal = torch.ones(64, 64, device=q.device, dtype=torch.bool).tril()
    active = route.unflatten(1, (2, 64)).repeat_interleave(2, dim=3).transpose(2, 3)
    visible = active[:, :, None, :, :] & causal[:, None, :]
    assert torch.equal(scores.isfinite(), visible.flatten(1, 2))
    assert torch.equal(scores.isneginf(), ~visible.flatten(1, 2))


@pytest.mark.parametrize("T,D", [(65, 16), (129, 128)])
def test_repeated_backward_reconstructs_operand_workspaces(T, D):
    # Backward may overwrite its private reconstruction buffers, but repeating
    # autograd on a retained forward graph must reconstruct them each time.
    torch.manual_seed(743)
    q = torch.randn(1, T, 4, D, device="cuda", requires_grad=True)
    k = torch.randn(1, T, 2, D, device="cuda", requires_grad=True)
    v = torch.randn(1, T, 2, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = (-torch.rand(1, T, 2, device="cuda")).requires_grad_()
    route = torch.rand(1, T, 2, device="cuda") > 0.2
    tm = torch.randn(1, T, 4, D, device="cuda", requires_grad=True)
    tl = torch.randn(1, T, 4, device="cuda", requires_grad=True)
    inputs = (q, k, v, g, tm, tl)
    out = Matrix.apply(q, k, v, g, route, tm, tl, 0.125)
    cotangent = torch.randn_like(out)
    first = torch.autograd.grad(out, inputs, cotangent, retain_graph=True)
    second = torch.autograd.grad(out, inputs, cotangent)
    # Exact repeatability is a lifecycle invariant, not an accuracy tolerance.
    for a, b in zip(first, second):
        assert torch.equal(a, b)


@pytest.mark.parametrize("sequence", [17, 65, 129])
@pytest.mark.parametrize("value_dtype", [
    pytest.param(torch.float32, marks=pytest.mark.xfail(
        reason="FP32 value inputs are outside the BF16 production path", strict=False,
    )),
    torch.bfloat16,
])
def test_matrix_prefill_fp32_forward_state_and_gradients_match_oracle(sequence, precision_policy, value_dtype):
    test_matrix_prefill_forward_and_gradients_match_oracle(sequence, 4, 2, 16, 16, "normal", precision_policy, value_dtype=value_dtype)


@pytest.mark.parametrize("mode", ["reset", "empty", "constant", "absent", "skew", "extreme"])
@pytest.mark.parametrize("value_dtype", [
    pytest.param(torch.float32, marks=pytest.mark.xfail(
        reason="FP32 value inputs are outside the BF16 production path", strict=False,
    )),
    torch.bfloat16,
])
def test_matrix_prefill_fp32_forward_state_and_gradients_match_oracle_at_extremes(mode, precision_policy, value_dtype):
    test_matrix_prefill_forward_and_gradients_match_oracle(129, 4, 2, 16, 16, mode, precision_policy, value_dtype=value_dtype)


@pytest.mark.parametrize("T,HQ,HS,D,V", [(70, 9, 1, 128, 65), (128, 16, 4, 64, 64)])
@pytest.mark.parametrize("value_dtype", [
    pytest.param(torch.float32, marks=pytest.mark.xfail(
        reason="FP32 value inputs are outside the BF16 production path", strict=False,
    )),
    torch.bfloat16,
])
def test_matrix_prefill_fp32_forward_state_and_gradients_match_oracle_across_head_groups(T, HQ, HS, D, V, precision_policy, value_dtype):
    test_matrix_prefill_forward_and_gradients_match_oracle(T, HQ, HS, D, V, "normal", precision_policy, value_dtype=value_dtype)
