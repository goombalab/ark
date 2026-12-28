"""Logstate prefill readout."""

import pytest
import torch
from fla.ops.ark.log_state_recurrence.chunk_o import _diagonal_scores, _lower_scores, chunk_log_state_fwd_o
from tests.ops.logstate_blend_reference import blend_log_fwd
from fla.ops.ark.log_state_recurrence.chunk import chunk_log_state_fwd_blend
from fla.ops.ark.log_state_recurrence.chunk_fwd import chunk_log_state_gla_fwd


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_disjoint_visible_features_match_precision_policy(precision_policy):
    from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill

    # Two keys have complementary dominant features and equal total mass.
    # Later keys raise the shared scale but are invisible to the first two rows.
    q = torch.full((1, 64, 1, 64), -1000., device="cuda", dtype=torch.bfloat16)
    q[..., 0] = 0
    k = torch.zeros_like(q)
    k[:, 0, :, 0] = -1000
    k[:, 0, :, 1::2] = -1000
    k[:, 1, :, ::2] = -1000
    k[:, 1, :, 0] = -2000
    v = torch.ones_like(q)
    v[:, 1] = -1
    gate = torch.zeros(q.shape[:-1], device=q.device)
    incoming = torch.zeros_like(v[:, :2])
    incoming[..., 0] = 1

    def evaluate(mode):
        reference = mode == "reference"
        inputs = tuple((x.float() if reference else x).detach().requires_grad_() for x in (q, k, v, gate))
        query, key, value, decay = inputs
        if mode == "kernel":
            output = normalized_ark_log_feature_prefill(
                query, key, value, decay, torch.ones_like(decay, dtype=torch.bool),
                torch.zeros_like(value), torch.full_like(decay, -torch.inf), scale=1.,
            )[:, :2]
        else:
            # Normalize over all visible (key, feature) pairs directly.
            # The baseline rounds the weights and value product to BF16.
            terms = query[0, :2, 0, None, :].float() + key[0, None, :2, 0, :].float()
            prefix = decay[0, :2, 0].cumsum(0)
            terms = terms + (prefix[:, None] - prefix[None, :])[..., None]
            future = torch.ones(2, 2, device=q.device, dtype=torch.bool).triu(1)
            probs = terms.masked_fill(future[..., None], -torch.inf).flatten(1).softmax(-1)
            weights = probs.reshape(2, 2, 64).sum(-1).to(value.dtype)
            output = (weights @ value[0, :2, 0])[None, :, None]
        grad = incoming.float() if reference else incoming
        return (output, *torch.autograd.grad(output, inputs, grad))

    reference, baseline, actual = map(evaluate, ("reference", "baseline", "kernel"))
    for i, (result, expected, eager) in enumerate(zip(actual, reference, baseline)):
        assert result.dtype == eager.dtype == (torch.float32 if i == 4 else torch.bfloat16)
        precision_policy.assert_close(
            result.float(), expected, baseline=eager.float(), kind="forward" if i == 0 else "backward",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("gap", [10, 1000])
def test_future_key_cannot_erase_visible_value_or_gradient(dtype, gap):
    from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill

    # At t=0 the sole visible key has q + k = -gap in every feature.
    # A later key raises the block maximum but must have no effect on row 0.
    q = torch.full((1, 64, 1, 64), -float(gap), device="cuda", dtype=dtype)
    q[..., 0] = 0
    k = torch.zeros_like(q)
    k[:, 0, :, 0] = -gap
    v = torch.ones_like(q, requires_grad=True)
    gate = torch.zeros(q.shape[:-1], device="cuda")
    out = normalized_ark_log_feature_prefill(
        q.requires_grad_(), k.requires_grad_(), v, gate, torch.ones_like(gate, dtype=torch.bool),
        torch.zeros_like(v), torch.full_like(gate, -torch.inf), scale=1., output_fp32=True,
    )
    dq, dk, dv = torch.autograd.grad(out[0, 0, 0, 0], (q, k, v))
    expected = torch.zeros_like(v)
    expected[0, 0, 0, 0] = 1
    assert out[0, 0, 0, 0].item() == 1
    assert torch.equal(dv, expected)
    assert torch.count_nonzero(dq) == torch.count_nonzero(dk) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("source", ["within_chunk", "incoming_state"])
def test_readout_preserves_value_dtype(dtype, source, precision_policy):
    # Isolate both value contractions from QK and state preparation. A single
    # source must retain bits representable in V's dtype, including bits BF16
    # cannot represent. FP16 remains an internal readout-only control.
    q = torch.zeros(1, 64, 1, 16, device="cuda")
    decay = torch.zeros(1, 64, 1, device="cuda")
    epoch = torch.zeros(1, 64, 1, device="cuda", dtype=torch.int32)
    log_state = torch.full((1, 1, 1, 16), -torch.inf, device="cuda")
    k = torch.full_like(q, -torch.inf)
    route = torch.zeros_like(decay, dtype=torch.bool)
    values = (1 + torch.arange(16, device="cuda").float() / 1024).to(dtype)
    value = values.expand(1, 64, 1, 16).contiguous()
    state = values.float().expand(1, 1, 1, 16, 16).contiguous()
    if source == "within_chunk":
        k[:, 0, :, 0] = 0
        route[:, 0] = True
    else:
        log_state[..., 0] = 0
    output, log_mass, _ = chunk_log_state_fwd_o(
        q, k, value, route, decay, epoch, state, log_state, 1., chunk_size=64, gates=decay,
    )
    expected = values.double().expand_as(output)
    # An eager single-source weighted mean has zero error in this construction.
    torch.testing.assert_close(output.double(), expected, rtol=0, atol=0)
    precision_policy.assert_close(
        log_mass.double(), torch.zeros_like(log_mass).double(), kind="log",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("dimension", [1, 7, 16, 31, 64, 128, 129])
@pytest.mark.parametrize(
    "mode", ["normal", "resets", "empty", "absent", "extreme", "disjoint"]
)
@pytest.mark.parametrize("chunk_size", [64, 128])
@pytest.mark.parametrize("query_heads,state_heads", [(4, 2), (16, 4), (20, 4)])
@torch.inference_mode()
def test_diagonal_pairs_against_independent_equation(
    dimension,
    mode,
    chunk_size,
    precision_policy,
    query_heads,
    state_heads,
):
    torch.manual_seed(42)
    b, t, hq, hs = 2, 128, query_heads, state_heads
    q = torch.randn(b, t, hq, dimension, device="cuda")
    k = torch.randn(b, t, hs, dimension, device="cuda")
    route = torch.rand(b, t, hs, device="cuda") > 0.3
    p = -torch.rand(b, t, hs, device="cuda").cumsum(1)
    e = torch.zeros(b, t, hs, device="cuda", dtype=torch.int64)
    if mode == "resets":
        e.copy_((torch.arange(t, device="cuda") // 17)[None, :, None])
    elif mode == "empty":
        route.zero_()
    elif mode == "absent":
        q[:, ::3] = -torch.inf
        k[:, ::5] = -torch.inf
    elif mode == "extreme":
        q.mul_(1000)
        k.mul_(1000)
    elif mode == "disjoint":
        q.fill_(-1000)
        k.fill_(-1000)
        q[..., 0] = 0
        k[..., -1] = 0
    _check_readout(q, k, route, p, e, chunk_size, precision_policy, atol=5e-4, rtol=2e-6)


def _check_score_write_ownership(q, k, route, gates, epoch, chunk_size):
    # Run each producer alone so the other cannot overwrite evidence of a stray store.
    b, t, hq, width = q.shape
    scores = q.new_empty((b, t, hq, chunk_size), dtype=torch.float32)
    tiles = chunk_size // 16
    tile = torch.arange(chunk_size, device=q.device) // 16
    diagonal = tile[:, None] == tile[None, :]
    grid = (t // chunk_size, b * hq)
    args = (scores, t, hq, k.shape[2], width, chunk_size)
    for _ in range(2):
        scores.fill_(torch.nan)
        _lower_scores[(tiles * (tiles - 1) // 2, *grid)](
            q, k, route, gates, epoch, *args, num_warps=max(1, width // 64),
        )
        # The lower producer also writes -inf into the mirrored upper tiles.
        untouched = scores.isnan().view(b, -1, chunk_size, hq, chunk_size)
        assert (untouched == diagonal[:, None, :]).all()

    scores.fill_(torch.nan)
    for iteration in range(2):
        _diagonal_scores[(4 * tiles, *grid)](
            q, k, route, *args, 8, num_warps=min(8, max(1, width // 32)),
        )
        untouched = scores.isnan().view(b, -1, chunk_size, hq, chunk_size)
        assert (untouched == ~diagonal[:, None, :]).all()
        if iteration == 0:
            before = scores.clone()
    torch.testing.assert_close(scores, before, atol=0, rtol=0, equal_nan=True)


def _check_readout(q, k, route, prefix, epoch, chunk_size, policy, *, atol, rtol):
    # Identity values expose the complete normalized pair matrix, including
    # the causal diagonal and the inter-tile region, through the real launcher.
    b, t, hq, d = q.shape
    hs = k.shape[2]
    n = t // chunk_size
    width = max(16, 1 << (d - 1).bit_length())
    q, k = (torch.nn.functional.pad(x, (0, width - d), value=-torch.inf) for x in (q, k))
    gates = prefix.diff(dim=1, prepend=torch.zeros_like(prefix[:, :1]))
    gates[:, 1:].masked_fill_(epoch[:, 1:] != epoch[:, :-1], -torch.inf)
    _check_score_write_ownership(q, k, route, gates, epoch, chunk_size)
    values = torch.eye(chunk_size, device=q.device).repeat(b, n, 1)
    values = values.unsqueeze(2).expand(-1, -1, hs, -1).contiguous()
    state = q.new_zeros((b, n, hs, width, chunk_size), dtype=torch.float32)
    logs = q.new_full(state.shape[:-1], -torch.inf, dtype=torch.float32)

    def run():
        return chunk_log_state_fwd_o(
            q, k, values, route, prefix, epoch, state, logs, 1., chunk_size=chunk_size, gates=gates,
        )[:2]

    output, mass = run()
    repeated = run()
    assert torch.equal(output, repeated[0]) and torch.equal(mass, repeated[1])

    def grouped(x):
        return x.repeat_interleave(hq // hs, 2).unflatten(1, (n, chunk_size)).transpose(2, 3)

    queries = q.unflatten(1, (n, chunk_size)).transpose(2, 3).double()
    keys = grouped(k).double()
    active = grouped(route)
    epochs = grouped(epoch)
    p = grouped(prefix).double()
    actual = output.unflatten(1, (n, chunk_size)).transpose(2, 3)
    actual_mass = mass.unflatten(1, (n, chunk_size)).transpose(2, 3)
    positions = torch.arange(chunk_size, device=q.device)
    for start in range(0, chunk_size, 16):
        rows = slice(start, start + 16)
        terms = queries[..., rows, None, :] + keys[..., None, :, :]
        scores = torch.logsumexp(terms, dim=-1)
        causal = positions[rows, None] >= positions[None, :]
        valid = causal & active[..., None, :] & (epochs[..., rows, None] == epochs[..., None, :])
        scores += p[..., rows, None] - p[..., None, :]
        scores.masked_fill_(~valid, -torch.inf)
        expected_mass = torch.logsumexp(scores, -1)
        policy.assert_close(actual_mass[..., rows], expected_mass, kind="log")
        expected = torch.exp(scores - expected_mass.masked_fill(expected_mass.isneginf(), 0.)[..., None])
        # Eager normalization works on the shared coordinates in FP32.
        low = terms.float().logsumexp(-1) + (p[..., rows, None].float() - p[..., None, :].float())
        low.masked_fill_(~valid, -torch.inf)
        low_mass = low.logsumexp(-1, keepdim=True)
        low_weights = (low - low_mass.masked_fill(low_mass.isneginf(), 0.)).exp()
        weights = actual[..., rows, :]
        policy.assert_close(weights.double(), expected, baseline=low_weights, kind="forward")
        assert (weights[scores.isneginf()] == 0).all()
        torch.testing.assert_close(weights.double(), expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dimension", [1, 7, 16, 31, 64, 128, 129])
@pytest.mark.parametrize("mode", ["normal", "empty", "resets", "absent", "extreme"])
@torch.inference_mode()
def test_inter_tile_ownership_and_equation(dimension, mode, dtype, precision_policy):
    b, t, hq, hs = 2, 128, 4, 2
    q = torch.zeros(b, t, hq, dimension, device="cuda")
    k = torch.zeros(b, t, hs, dimension, device="cuda")
    p = torch.zeros(b, t, hs, device="cuda")
    e = torch.zeros(b, t, hs, device="cuda", dtype=torch.int64)
    r = torch.ones(b, t, hs, device="cuda", dtype=torch.bool)
    if mode == "empty":
        r.zero_()
    if mode == "resets":
        e.copy_((torch.arange(t, device="cuda") // 17)[None, :, None])
    if mode == "absent":
        k[:, ::5] = -torch.inf
        q[:, ::3] = -torch.inf
    if mode == "extreme":
        q.fill_(1000)
        k.fill_(-1000)
    _check_readout(q.to(dtype), k.to(dtype), r, p, e, 64, precision_policy, atol=1e-6, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("features,values", [(16, 16), (128, 128)])
def test_matrix_output_blend_preserves_resets_and_extreme_branch_masses(features, values):
    generator = torch.Generator(device="cuda").manual_seed(837)
    batch, tokens, query_heads, state_heads = 1, 64, 4, 2
    q = torch.log(
        0.1
        + torch.rand(
            (batch, tokens, query_heads, features), device="cuda", generator=generator
        )
    )
    k = torch.log(
        0.1
        + torch.rand(
            (batch, tokens, state_heads, features), device="cuda", generator=generator
        )
    )
    v = torch.randn(
        (batch, tokens, state_heads, values), device="cuda", generator=generator
    ).to(torch.bfloat16)
    gate = torch.full((batch, tokens, state_heads), -0.1, device="cuda")
    gate[:, 32] = -float("inf")
    route = torch.rand((batch, tokens, state_heads), device="cuda", generator=generator) > 0.5
    attention_mean = torch.randn(
        (batch, tokens, query_heads, values), device="cuda", generator=generator
    )
    attention_log = torch.zeros((batch, tokens, query_heads), device="cuda")
    attention_log[:, ::4] = -float("inf")
    attention_log[:, 1::4] = -1200.0
    attention_log[:, 2::4] = 1200.0

    result = chunk_log_state_gla_fwd(
        q, k, v, gate, route, scale=0.25, retain_auxiliaries=False,
    )
    linear_mean = result.linear_mean
    linear_log = result.linear_log
    expected = blend_log_fwd(
        linear_mean, linear_log, attention_mean, attention_log, output_dtype=torch.bfloat16,
    )
    actual, fused_linear_mean, fused_linear_log, *_ = chunk_log_state_fwd_blend(
        q, k, v, gate, route, attention_mean, attention_log, scale=0.25,
        retain_auxiliaries=False, output_dtype=torch.bfloat16,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(fused_linear_mean, linear_mean, atol=0, rtol=0)
    torch.testing.assert_close(fused_linear_log, linear_log, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch,length", [(64, 16384), (256, 4096)])
def test_production_output_launcher_at_failed_table_shapes(batch, length, precision_policy):
    """Exercise the real launcher with cheap feature/value dimensions.

    Four state heads retain the failing table's 65,536 chunk programs.
    Constant values and unit masses give an independent analytic result.
    """
    shape = (batch, length, 4, 1)
    logs = torch.zeros(shape, device="cuda")
    value = torch.full(shape, 3., device="cuda", dtype=torch.bfloat16)
    gate = torch.zeros(shape[:-1], device="cuda")
    route = torch.ones_like(gate, dtype=torch.bool)
    result = chunk_log_state_gla_fwd(
        logs, logs, value, gate, route, scale=1.,
    )
    mean = result.linear_mean
    log_mass = result.linear_log
    torch.testing.assert_close(mean, torch.full_like(mean, 3.), rtol=0, atol=0)
    expected_log = torch.arange(1, length + 1, device="cuda", dtype=torch.float32).log()
    precision_policy.assert_close(log_mass, expected_log[None, :, None].expand_as(log_mass), kind="log")
    torch.testing.assert_close(
        log_mass, expected_log[None, :, None].expand_as(log_mass),
        rtol=1e-5, atol=1e-6,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_opposing_log_offsets_preserve_key_ratio(precision_policy):
    from fla.ops.ark.log_state_recurrence.chunk import normalized_ark_log_feature_prefill

    # The two visible keys have masses 2 and 1+e. Subtracting the query
    # maximum before combining features can erase the unit difference.
    q = torch.full((1, 64, 1, 16), -1000., device="cuda", dtype=torch.bfloat16)
    q[..., 0], q[..., 1] = 2**26, 0
    k = torch.zeros_like(q)
    k[..., 0] = -(2**26)
    k[:, 1, :, 1] = 1
    v = torch.zeros_like(q)
    v[:, 1] = 1
    gate = torch.zeros(q.shape[:-1], device=q.device, dtype=torch.float32)
    route = torch.ones_like(gate, dtype=torch.bool)
    incoming = torch.ones_like(v[0, 1, 0])

    def evaluate(mode):
        reference = mode == "reference"
        inputs = [(t.float() if reference else t).detach().requires_grad_() for t in (q, k, v, gate)]
        query, key, value, decay = inputs
        if mode == "kernel":
            out = normalized_ark_log_feature_prefill(
                query, key, value, decay, route, torch.zeros_like(value),
                torch.full_like(decay, -torch.inf), scale=1.,
            )[0, 1, 0]
        else:
            terms = query[0, 1, 0].float() + key[0, :2, 0].float()
            masses = terms.exp().sum(-1)
            masses = masses * torch.stack((decay[0, 1, 0].exp(), decay.new_ones(())))
            # Eager rounds normalized weights and the value product to BF16.
            weights = (masses / masses.sum()).to(value.dtype)
            out = weights @ value[0, :2, 0]
        grad = incoming.float() if reference else incoming
        return (out, *torch.autograd.grad(out, inputs, grad))

    reference, baseline, kernel = map(evaluate, ("reference", "baseline", "kernel"))
    for i, (actual, expected, eager) in enumerate(zip(kernel, reference, baseline, strict=True)):
        assert actual.dtype == eager.dtype == (torch.float32 if i == 4 else torch.bfloat16)
        assert expected.dtype == torch.float32
        precision_policy.assert_close(actual.float(), expected, kind="backward" if i else "forward",
                                      baseline=eager.float())
