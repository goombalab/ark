"""Cache packing autograd coverage."""

import pytest
import torch

from fla.ops.ark.packed_forgetting_attention.pack_kv import _may_overlap, compress_kv_into
from tests.ops.ark_packing_reference import _write_metadata_autograd, pack_reference, write_prefill_metadata
from fla.ops.ark.packed_forgetting_attention.cache_packing import pack_prefill_cache

# GPU cache adjoints preserve storage, tails, index ownership, and gradients.

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("t", [0, 1, 17, 65, 513])
@pytest.mark.parametrize("fraction", [0.0, 0.3, 1.0])
def test_pack_metadata_outputs_and_gradients(t, fraction, ark_execution, precision_policy):
    torch.manual_seed(33)
    b, h, d = 2, 2, 7
    hq = 4
    k = torch.randn(b, t, h, d, device="cuda", requires_grad=True)
    v = torch.randn(b, t, h, 9, device="cuda", requires_grad=True)
    log = torch.randn(b, t, hq, device="cuda", requires_grad=True)
    mask = torch.rand(b, t, h, device="cuda") < fraction
    def operation(k, v, log):
        kc = torch.empty_like(k)
        vc = torch.empty_like(v)
        idx = torch.empty((b, t, h), device="cuda", dtype=torch.int64)
        counts = torch.empty((b, h), device="cuda", dtype=torch.int32)
        lo = torch.full((b, t + 9, hq), 123.0, device="cuda")
        last = torch.empty(b, hq, device="cuda")
        lk = torch.full((b, t + 9, h), 123.0, device="cuda")
        qp = torch.empty(b, hq, device="cuda", dtype=torch.int64)
        pos = torch.empty(b, device="cuda", dtype=torch.int64)
        pack_prefill_cache(k, v, mask, log, kc, vc, idx, counts, lo, last, lk, qp, pos)
        return kc, vc, idx, counts, lo, last, lk, qp, pos

    run = ark_execution.operator(operation, (k, v, log))
    kc, vc, idx, counts, lo, last, lk, qp, pos = run(k, v, log)
    kr = k * 0
    vr = v * 0
    lr = log[:, :, :h] * 0
    for i in range(b):
        for j in range(h):
            selected = torch.where(mask[i, :, j])[0]
            n = selected.numel()
            assert counts[i, j] == n
            kr[i, :n, j] = k[i, selected, j]
            vr[i, :n, j] = v[i, selected, j]
            lr[i, :n, j] = log[i, selected, j * (hq // h)]
            assert torch.equal(idx[i, :n, j], selected)
            assert bool((idx[i, n:, j] == -1).all())
    for a, r in [
        (kc, kr),
        (vc, vr),
        (lo[:, :t], log),
        (lk[:, :t], lr),
        (last, log[:, -1] if t else torch.zeros_like(last)),
    ]:
        torch.testing.assert_close(a, r, rtol=0, atol=0)
    assert bool((lo[:, t:] == 123).all()) and bool((lk[:, t:] == 123).all())
    assert bool((qp == t - 1).all()) and bool((pos == t).all())
    if t:
        g = [torch.randn_like(z) for z in [kc, vc, lo[:, :t], last, lk[:, :t]]]
        actual = torch.autograd.grad(
            (kc, vc, lo[:, :t], last, lk[:, :t]), (k, v, log), g, retain_graph=True
        )
        expected = torch.autograd.grad((kr, vr, log, log[:, -1], lr), (k, v, log), g)
        for a, r in zip(actual, expected):
            precision_policy.assert_close(a, r, kind="state")
            torch.testing.assert_close(a, r, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_pack_metadata_alias_staging_and_second_backward():
    torch.manual_seed(73)
    b, t, h, d = 1, 17, 2, 7
    k = torch.randn(b, t, h, d, device="cuda", requires_grad=True)
    v = torch.randn(b, t, h, d, device="cuda", requires_grad=True)
    log = torch.randn(b, t, 4, device="cuda", requires_grad=True)
    mask = torch.rand(b, t, h, device="cuda") > 0.5
    kc = torch.empty_like(k)
    vc = torch.empty_like(v)
    index = torch.empty(b, t, h, device="cuda", dtype=torch.long)
    counts = torch.empty(b, h, device="cuda", dtype=torch.int32)
    lo = torch.empty_like(log)
    last = torch.empty(b, 4, device="cuda")
    lk = torch.empty(b, t, h, device="cuda")
    qp = torch.empty(b, 4, device="cuda", dtype=torch.long)
    pos = torch.empty(b, device="cuda", dtype=torch.long)
    pack_prefill_cache(k, v, mask, log, kc, vc, index, counts, lo, last, lk, qp, pos)
    upstream = torch.randn_like(kc, requires_grad=True)
    dk = torch.autograd.grad(kc, k, upstream, create_graph=True)[0]
    second = torch.autograd.grad(dk.sum(), upstream)[0]
    torch.testing.assert_close(
        second, (index >= 0).unsqueeze(-1).expand_as(second).float(), rtol=0, atol=0
    )
    with torch.inference_mode():
        alias_k = k.detach().clone()
        alias_v = v.detach().clone()
        alias_log = log.detach().clone()
        pack_prefill_cache(
            alias_k,
            alias_v,
            mask,
            alias_log,
            alias_k,
            alias_v,
            index,
            counts,
            alias_log,
            last,
            lk,
            qp,
            pos,
        )
        torch.testing.assert_close(alias_k, kc, rtol=0, atol=0)
        torch.testing.assert_close(alias_v, vc, rtol=0, atol=0)
        torch.testing.assert_close(alias_log, lo, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize(
    "shape", [(2, 1, 3, 7, 5), (2, 65, 3, 17, 33), (1, 513, 2, 31, 17)]
)
@pytest.mark.parametrize("which", ["both", "key", "value"])
def test_cache_pack_gpu_first_and_second_derivatives(dtype, shape, which):
    b, t, h, d, dv = shape
    cap = t + 7
    torch.manual_seed(21)
    k = torch.randn(b, t, h, d * 2, device="cuda", dtype=dtype)[
        ..., ::2
    ].requires_grad_()
    v = torch.randn(b, t, h, dv * 2, device="cuda", dtype=dtype)[
        ..., ::2
    ].requires_grad_()
    mask = torch.rand(b, t, h, device="cuda") > 0.4
    results = []
    for fn in [pack_reference, compress_kv_into]:
        ko = torch.empty(b, cap, h, d * 2, device="cuda", dtype=dtype)[..., ::2]
        vo = torch.empty(b, cap, h, dv * 2, device="cuda", dtype=dtype)[..., ::2]
        idx = torch.empty(b, cap, h, device="cuda", dtype=torch.int64)
        nv = torch.empty(b, h, device="cuda", dtype=torch.int32)
        fn(k, v, mask, ko, vo, idx, nv)
        outputs = [ko] if which == "key" else [vo] if which == "value" else [ko, vo]
        sources = [k] if which == "key" else [v] if which == "value" else [k, v]
        loss = sum(x.square().sum() for x in outputs)
        first = torch.autograd.grad(loss, sources, create_graph=True)
        second = torch.autograd.grad(sum(x.sum() for x in first), sources)
        results.append((ko, vo, idx, nv, *first, *second))
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("ordered", [False, True])
def test_metadata_gradient_reference_precision_and_saved_indices(
    dtype, ordered, precision_policy
):
    torch.manual_seed(24)
    b, t, s, h, hk = 2, 65, 71, 6, 2
    index = torch.randint(-1, t, (b, s, hk), device="cuda")
    if ordered:
        index = (
            index.masked_fill(index < 0, t)
            .sort(dim=1)
            .values.masked_fill(
                index.masked_fill(index < 0, t).sort(dim=1).values == t, -1
            )
        )
    x = torch.randn(b, t, h * 2, device="cuda", dtype=dtype)[..., ::2].requires_grad_()
    go = torch.randn(b, t + 3, h, device="cuda", dtype=dtype)
    ga = torch.randn(b, h, device="cuda", dtype=dtype)
    gk = torch.randn(b, s + 2, hk, device="cuda")
    gradients = []
    for fn in [_write_metadata_autograd, write_prefill_metadata]:
        out = torch.zeros(b, t + 3, h * 2, device="cuda", dtype=dtype)[..., ::2]
        last = torch.zeros(b, h, device="cuda", dtype=dtype)
        packed = torch.zeros(b, s + 2, hk, device="cuda")
        local_index = index.clone()
        args = (
            x,
            local_index,
            out,
            last,
            packed,
            torch.zeros(b, h, device="cuda", dtype=torch.int32),
            torch.zeros(b, device="cuda", dtype=torch.int64),
        )
        if fn is write_prefill_metadata:
            fn(*args, packed_indices=ordered)
        else:
            fn(*args)
        # Decode may mutate the cache map after prefill. The adjoint owns it.
        local_index.fill_(-1)
        gradients.append(torch.autograd.grad((out, last, packed), x, (go, ga, gk))[0])
    # Independent FP64 derivative of the three copy/gather outputs.
    expected = go[:, :t].double().cpu().clone()
    expected[:, -1] += ga.double().cpu()
    cpu_index = index.cpu()
    cpu_gk = gk.double().cpu()
    for bi in range(b):
        for j in range(s):
            for hi in range(hk):
                src = int(cpu_index[bi, j, hi])
                if src >= 0:
                    expected[bi, src, hi * (h // hk)] += cpu_gk[bi, j, hi]
    actual, baseline = [g.double().cpu() for g in (gradients[1], gradients[0])]
    if dtype == torch.float64:
        torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-11)
    else:
        precision_policy.backward.assert_close(actual, expected, baseline=baseline)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("part", ["copy", "last", "packed", "all"])
def test_metadata_second_derivative_and_destination_tail(ordered, part, precision_policy):
    torch.manual_seed(9)
    b, t, s, h, hk = 1, 17, 23, 4, 2
    index = torch.randint(-1, t, (b, s, hk), device="cuda")
    if ordered:
        index = index.masked_fill(index < 0, t).sort(dim=1).values
        index = index.masked_fill(index == t, -1)
    x = torch.randn(b, t, h, device="cuda", dtype=torch.float64, requires_grad=True)
    owner = torch.randn(
        b, t + 3, h, device="cuda", dtype=torch.float64, requires_grad=True
    )
    results = []
    for fn in [_write_metadata_autograd, write_prefill_metadata]:
        out = owner * 1
        last = torch.zeros(b, h, device="cuda", dtype=torch.float64)
        packed = torch.zeros(b, s + 3, hk, device="cuda")
        args = (
            x,
            index,
            out,
            last,
            packed,
            torch.empty(b, h, device="cuda", dtype=torch.int32),
            torch.empty(b, device="cuda", dtype=torch.int64),
        )
        if fn is write_prefill_metadata:
            fn(*args, packed_indices=ordered)
        else:
            fn(*args)
        outputs = {"copy": out, "last": last, "packed": packed}
        loss = (
            sum(z.square().sum() for z in outputs.values())
            if part == "all"
            else outputs[part].square().sum()
        )
        first = torch.autograd.grad(
            loss, (x, owner), create_graph=True, allow_unused=True
        )
        second = torch.autograd.grad(first[0].sum(), x)[0]
        results.append((out, last, packed, first[0], second, first[1]))
    for actual, expected in zip(results[1], results[0]):
        if expected is None:
            assert actual is None
        else:
            precision_policy.assert_close(actual, expected, kind="state")
            torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-11)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.no_grad()
@pytest.mark.parametrize(
    "source_dtype,target_dtype",
    [
        (torch.int32, torch.int64),
        (torch.float32, torch.float64),
        (torch.float64, torch.float16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bool),
    ],
)
def test_real_payload_types_and_conversion_use_kernel(
    monkeypatch, source_dtype, target_dtype
):
    import fla.ops.ark.packed_forgetting_attention.pack_kv as mod

    k = (
        torch.arange(1 * 17 * 2 * 3, device="cuda")
        .reshape(1, 17, 2, 3)
        .to(source_dtype)
    )
    v = k.clone()
    mask = torch.rand(1, 17, 2, device="cuda") > 0.4
    outputs = [
        torch.empty_like(k, dtype=target_dtype),
        torch.empty_like(v, dtype=target_dtype),
        torch.empty(1, 17, 2, device="cuda", dtype=torch.int64),
        torch.empty(1, 2, device="cuda", dtype=torch.int64),
    ]
    expected = [torch.empty_like(x) for x in outputs]
    pack_reference(k, v, mask, *expected)

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected eager fallback")

    monkeypatch.setattr(torch.Tensor, "cumsum", forbidden)
    monkeypatch.setattr(torch.Tensor, "scatter_reduce_", forbidden)
    monkeypatch.setattr(torch.Tensor, "gather", forbidden)
    mod.compress_kv_into(k, v, mask, *outputs)
    for actual, want in zip(outputs, expected):
        torch.testing.assert_close(actual, want, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_interleaved_disjoint_buffers_are_not_alias_fallback(monkeypatch):
    import fla.ops.ark.packed_forgetting_attention.pack_kv as mod

    arena = torch.randn(1, 17, 2, 12, device="cuda")
    k, ko = arena[..., 0::4], arena[..., 1::4]
    v, vo = arena[..., 2::4], arena[..., 3::4]
    assert not _may_overlap(k, ko)
    assert _may_overlap(k, k)
    m = torch.ones(1, 17, 2, device="cuda", dtype=torch.bool)
    expected_k = k.clone()
    expected_v = v.clone()

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected eager fallback")

    monkeypatch.setattr(torch.Tensor, "cumsum", forbidden)
    monkeypatch.setattr(torch.Tensor, "scatter_reduce_", forbidden)
    monkeypatch.setattr(torch.Tensor, "gather", forbidden)
    idx = torch.empty(1, 17, 2, device="cuda", dtype=torch.int64)
    nv = torch.empty(1, 2, device="cuda", dtype=torch.int32)
    mod.compress_kv_into(k, v, m, ko, vo, idx, nv)
    torch.testing.assert_close(ko, expected_k, atol=0, rtol=0)
    torch.testing.assert_close(vo, expected_v, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_compile_gpu_gradients(precision_policy):
    def pack_loss(k, v, m):
        ko = torch.empty_like(k)
        vo = torch.empty_like(v)
        idx = torch.empty(m.shape, device=k.device, dtype=torch.int64)
        nv = torch.empty(m.shape[0], m.shape[2], device=k.device, dtype=torch.int32)
        compress_kv_into(k, v, m, ko, vo, idx, nv)
        return ko.square().sum() + vo.square().sum()

    k = torch.randn(1, 17, 2, 3, device="cuda", requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    m = torch.rand(1, 17, 2, device="cuda") > 0.5
    expected = torch.autograd.grad(pack_loss(k, v, m), (k, v))
    actual = torch.autograd.grad(torch.compile(pack_loss)(k, v, m), (k, v))
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, atol=0, rtol=0)
    # The allocating GPU operation itself supports fullgraph capture. Only
    # the mutable API's Python storage-overlap inspection breaks the graph.
    from fla.ops.ark.packed_forgetting_attention.pack_kv import fused_pack_kv

    def functional_loss(k, v, m):
        ko, vo, _, _ = fused_pack_kv(k, v, m)
        return ko.square().sum() + vo.square().sum()

    actual = torch.autograd.grad(
        torch.compile(functional_loss, fullgraph=True)(k, v, m), (k, v)
    )
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, atol=0, rtol=0)

    def metadata_loss(log, idx):
        out = torch.empty_like(log)
        last = torch.empty(log.shape[0], log.shape[2], device=log.device)
        packed = torch.empty(idx.shape, device=log.device)
        qp = torch.empty_like(last, dtype=torch.int32)
        pos = torch.empty(log.shape[0], device=log.device, dtype=torch.int64)
        write_prefill_metadata(log, idx, out, last, packed, qp, pos)
        return out.square().sum() + last.square().sum() + packed.square().sum()

    log = torch.randn(1, 17, 4, device="cuda", requires_grad=True)
    idx = torch.randint(-1, 17, (1, 17, 2), device="cuda")
    expected = torch.autograd.grad(metadata_loss(log, idx), log)[0]
    actual = torch.autograd.grad(
        torch.compile(metadata_loss, fullgraph=True)(log, idx), log
    )[0]
    precision_policy.assert_close(actual, expected, kind="state")
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    "shape",
    [
        (0, 17, 2, 3, 5),
        (2, 0, 2, 3, 5),
        (2, 17, 0, 3, 5),
        (2, 17, 2, 0, 5),
        (2, 17, 2, 3, 0),
    ],
)
def test_pack_empty_dimensions_gradient(shape):
    b, t, h, d, dv = shape
    k = torch.randn(b, t, h, d, device="cuda", requires_grad=True)
    v = torch.randn(b, t, h, dv, device="cuda", requires_grad=True)
    mask = torch.ones(b, t, h, device="cuda", dtype=torch.bool)
    ko = torch.empty(b, t + 3, h, d, device="cuda")
    vo = torch.empty(b, t + 3, h, dv, device="cuda")
    idx = torch.empty(b, t + 3, h, device="cuda", dtype=torch.int64)
    nv = torch.empty(b, h, device="cuda", dtype=torch.int32)
    compress_kv_into(k, v, mask, ko, vo, idx, nv)
    dk, dv_ = torch.autograd.grad(
        (ko, vo), (k, v), (torch.ones_like(ko), torch.ones_like(vo))
    )
    torch.testing.assert_close(dk, torch.ones_like(k), atol=0, rtol=0)
    torch.testing.assert_close(dv_, torch.ones_like(v), atol=0, rtol=0)
    assert (ko[:, t:] == 0).all() and (vo[:, t:] == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("empty", [False, True])
def test_metadata_masked_nonfinite_and_cancellation(empty):
    x = torch.zeros(1, 3, 2, device="cuda", requires_grad=True)
    idx = (
        torch.tensor([[[-1], [-1], [-1]]], device="cuda")
        if empty
        else torch.tensor([[[0], [0], [-1]]], device="cuda")
    )
    out = torch.empty_like(x)
    last = torch.empty(1, 2, device="cuda")
    packed = torch.empty(1, 3, 1, device="cuda")
    qp = torch.empty(1, 2, device="cuda", dtype=torch.int32)
    pos = torch.empty(1, device="cuda", dtype=torch.int64)
    write_prefill_metadata(x, idx, out, last, packed, qp, pos, retained_empty=empty)
    gk = torch.tensor([[[1e20], [-1e20], [float("nan")]]], device="cuda")
    if empty:
        gk.fill_(float("nan"))
    gradient = torch.autograd.grad(
        (out, last, packed), x, (torch.ones_like(out), torch.ones_like(last), gk)
    )[0]
    expected = torch.ones_like(x)
    expected[:, -1] += 1
    torch.testing.assert_close(gradient, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("which", ["key", "value", "metadata", "all"])
@pytest.mark.parametrize("trainable", ["all", "kv", "log"])
def test_fused_cache_pack_partial_gradients(which, trainable, monkeypatch, precision_policy):
    from fla.ops.ark.packed_forgetting_attention import cache_packing
    k = torch.randn(1, 7, 1, 3, device="cuda", requires_grad=trainable != "log")
    v = torch.randn(1, 7, 1, 5, device="cuda", requires_grad=trainable != "log")
    log = torch.randn(1, 7, 1, device="cuda", requires_grad=trainable != "kv")
    mask = torch.tensor([1, 0, 1, 1, 0, 0, 1], device="cuda", dtype=torch.bool).view(1, 7, 1)
    index = mask[0, :, 0].nonzero().flatten()
    calls = dict(kv=0, metadata=0)
    for name, key in [("_pack_kv_bwd_op", "kv"), ("_metadata_bwd_op", "metadata")]:
        original = getattr(cache_packing, name)
        def record(*args, _original=original, _key=key):
            calls[_key] += 1
            return _original(*args)
        monkeypatch.setattr(cache_packing, name, record)
    result = cache_packing._Pack.apply(k, v, mask, log, 0, False, 1)
    actual_outputs = [result[0][:, :4], result[1][:, :4], result[4], result[5], result[6][:, :4]]
    reference_outputs = [k[:, index], v[:, index], log, log[:, -1], log[:, index]]
    selected = {"key": [0], "value": [1], "metadata": [2, 3, 4], "all": list(range(5))}[which]
    upstream = [torch.randn_like(actual_outputs[i]) for i in selected]
    sources = tuple(x for x in (k, v, log) if x.requires_grad)
    actual = torch.autograd.grad([actual_outputs[i] for i in selected], sources, upstream, allow_unused=True, materialize_grads=True)
    terms = [(reference_outputs[i] * g).sum() for i, g in zip(selected, upstream)]
    # Keep a zero connection for losses that depend only on frozen inputs.
    loss = sum(terms) + sum(x.sum() * 0 for x in sources)
    expected = torch.autograd.grad(loss, sources)
    for a, b in zip(actual, expected):
        precision_policy.assert_close(a, b, kind="state")
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    assert calls["kv"] == int(trainable != "log" and which in ("key", "value", "all"))
    assert calls["metadata"] == int(trainable != "kv" and which in ("metadata", "all"))
