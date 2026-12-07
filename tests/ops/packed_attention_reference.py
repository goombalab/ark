"""Independent attention references and a shared production-comparison checker.

The reference formulas use no production kernels, custom backward, or preparation
helpers. The comparison checker invokes the production operator separately.
Optional packing metadata is deliberately ignored: the oracle derives masks
and decay terms directly from positions. The eager BF16 baseline rounds
QK scores and probabilities at the matmul boundaries and returns BF16 values.
"""

import torch


def packed_attention_reference(
    Q,
    K,
    V,
    q_pos_start,
    logf_cumsum,
    scaling,
    key_idx,
    *,
    n_valid=None,
    causal_counts=None,
    packed_log_cum=None,
    compute_dtype=torch.float64,
):
    b, tq, hq, _ = Q.shape
    tk, hk = K.shape[1:3]
    heads = torch.arange(hq, device=Q.device) // (hq // hk)
    q, k, v = (
        Q.to(compute_dtype),
        K.to(compute_dtype)[:, :, heads],
        V.to(compute_dtype)[:, :, heads],
    )
    positions = key_idx[:, :, heads].transpose(1, 2).long()
    offset = (
        torch.zeros(b, 1, device=Q.device, dtype=torch.long)
        if q_pos_start is None
        else q_pos_start.long()
    )
    if offset.ndim == 1:
        offset = offset[:, None]
    absolute = offset[:, None, :] + torch.arange(tq, device=Q.device)[None, :, None]
    absolute = absolute.expand(b, tq, hq)
    allowed = (positions[:, None] >= 0) & (positions[:, None] <= absolute[..., None])
    if n_valid is not None:
        slots = torch.arange(tk, device=Q.device)[None, None, None, :]
        allowed = allowed & (slots < n_valid[:, heads][:, None, :, None])
    scores = torch.einsum("bqhd,bkhd->bqhk", q, k)
    if compute_dtype != torch.float64:
        scores = scores.float()
    scores = scores * scaling
    if logf_cumsum is not None:
        decay = logf_cumsum.to(scores.dtype)
        if decay.shape[-1] == hk:
            decay = decay[:, :, heads]
        q_decay = decay.gather(1, absolute)
        k_decay = decay.transpose(1, 2).gather(
            2, positions.clamp(0, decay.shape[1] - 1)
        )
        scores = scores + q_decay[..., None] - k_decay[:, None]
    nonempty = allowed.any(-1)
    masked = scores.masked_fill(~allowed, -torch.inf)
    # Avoid undefined gradients of all-minus-infinity softmax/logsumexp.
    safe = torch.where(nonempty[..., None], masked, torch.zeros_like(masked))
    probs = torch.softmax(safe, -1).masked_fill(~allowed, 0)
    out = torch.einsum("bqhk,bkhd->bqhd", probs.to(compute_dtype), v)
    log_norm = torch.logsumexp(safe, -1).masked_fill(~nonempty, -torch.inf)
    return (out if compute_dtype == torch.bfloat16 else out.float()), log_norm.float()


def bounded_attention_reference(q, k, v, idx, pos, lc):
    hq, hk = q.shape[2], k.shape[2]
    heads = torch.arange(hq, device=q.device) // (hq // hk)
    keys = idx[:, :, heads].transpose(1, 2)
    qp = pos[:, None, :] + torch.arange(q.shape[1], device=q.device)[None, :, None]
    allowed = (keys[:, None] >= 0) & (keys[:, None] <= qp[..., None])
    # QK uses input storage precision; softmax/log accumulation uses FP32.
    score = torch.einsum("bqhd,bkhd->bqhk", q, k[:, :, heads])
    if score.dtype != torch.float64:
        score = score.float()
    score = score * q.shape[-1] ** -0.5
    if lc is not None:
        qd = torch.gather(lc, 1, qp.long())
        kd = torch.gather(lc.transpose(1, 2), 2, keys.clamp_min(0).long())
        score = score + qd[..., None] - kd[:, None]
    live = allowed.any(-1)
    score = torch.where(live[..., None], score.masked_fill(~allowed, -torch.inf), 0.0)
    probs = torch.where(live[..., None], score.softmax(-1), 0.0)
    out = torch.einsum("bqhk,bkhd->bqhd", probs.to(v.dtype), v[:, :, heads])
    norm = torch.where(live, score.logsumexp(-1), -torch.inf)
    return out, norm


def scaled_attention_reference(q, k, v, key_idx, q_pos_start, logf_cumsum, scale):
    """Small float64 reference using the public B,T,H,* layout."""
    _, t_q, h_q, _ = q.shape
    h_k = k.shape[2]
    group_size = h_q // h_k
    head_to_kv = torch.arange(h_q, device=q.device) // group_size

    k_expanded = k[:, :, head_to_kv, :]
    v_expanded = v[:, :, head_to_kv, :]
    key_pos = key_idx[:, :, head_to_kv].transpose(1, 2)
    q_abs = q_pos_start[:, None, :] + torch.arange(t_q, device=q.device)[None, :, None]

    scores = torch.einsum("bqhd,bkhd->bqhk", q, k_expanded) * scale
    allowed = (key_pos[:, None, :, :] >= 0) & (
        key_pos[:, None, :, :] <= q_abs[:, :, :, None]
    )

    q_log_cum = torch.gather(logf_cumsum, 1, q_abs.to(torch.int64))
    key_log_cum = torch.gather(
        logf_cumsum.transpose(1, 2),
        2,
        key_pos.clamp_min(0).to(torch.int64),
    )
    scores = scores + q_log_cum[:, :, :, None] - key_log_cum[:, None, :, :]
    scores = scores.masked_fill(~allowed, -torch.inf)

    log_norm = torch.logsumexp(scores, dim=-1)
    probabilities = torch.softmax(scores, dim=-1)
    out = torch.einsum("bqhk,bkhd->bqhd", probabilities, v_expanded)
    return out, log_norm


def online_softmax_reference(q, k, v, decay, index, start):
    heads = torch.arange(q.shape[2], device=q.device) // (q.shape[2] // k.shape[2])
    kp, vp = k[:, :, heads], v[:, :, heads]
    positions = index[:, :, heads].transpose(1, 2)
    absolute = start[:, None, :] + torch.arange(q.shape[1], device=q.device)[None, :, None]
    score = torch.einsum('bqhd,bkhd->bqhk', q, kp)
    if score.dtype == torch.bfloat16:
        score = score.float()
    score = score * q.shape[-1] ** -0.5
    query_decay = decay.gather(1, absolute.long())
    key_decay = decay.transpose(1, 2).gather(2, positions.clamp_min(0).long())
    score = score + (query_decay[..., None] - key_decay[:, None])
    allowed = (positions[:, None] >= 0) & (positions[:, None] <= absolute[..., None])
    score = score.masked_fill(~allowed, -torch.inf)
    probability = score.softmax(-1).to(v.dtype)
    return torch.einsum('bqhk,bkhd->bqhd', probability, vp), score.logsumexp(-1)


def check_bounded_prefill_reference_vjp(
    dtype, case, decay, check_backward, precision_policy,
    *, shape=(2, 65, 129, 4, 2, 17, 31),
):
    from fla.ops.ark.packed_forgetting_attention.packed_causal import packed_causal_attention

    torch.manual_seed(924)
    b, tq, tk, hq, hk, d, dv = shape
    if case == "single":
        tq, tk, d, dv = 2, 1, 16, 16
    # Strided feature vectors and indices; offsets differ within a shared KV head.
    q = torch.randn(b, tq, hq, d * 2, device="cuda", dtype=dtype)[
        ..., ::2
    ].requires_grad_()
    k = torch.randn(b, tk, hk, d * 2, device="cuda", dtype=dtype)[
        ..., ::2
    ].requires_grad_()
    v = torch.randn(b, tk, hk, dv * 2, device="cuda", dtype=dtype)[
        ..., ::2
    ].requires_grad_()
    pos = torch.tensor([[0, 7, 1, 15], [5, 3, 8, 0]], device="cuda", dtype=torch.int32)
    nv = torch.tensor(
        [[0, tk], [min(3, tk), tk // 2]], device="cuda", dtype=torch.int32
    )
    if case == "empty":
        nv.zero_()
    idx = torch.full((b, tk * 2, hk), -1, device="cuda", dtype=torch.int64)[:, ::2]
    for bi in range(b):
        for h in range(hk):
            n = int(nv[bi, h])
            key = torch.arange(n, device="cuda") * 2
            if case == "duplicates":
                key = key // 4
            if case == "future":
                key = key + 256
            idx[bi, :n, h] = key
    lc = (
        (-torch.rand(b, 600, hq, device="cuda") * (20 if case == "extreme" else 0.03))
        .cumsum(1)
        .requires_grad_()
        if decay
        else None
    )
    leaves = (q, k, v) + ((lc,) if decay else ())
    # Extreme decay and the dedicated non-BF16 configurations use the
    # diagnostic FP64 oracle. Production BF16 inputs widen to FP32.
    ref_dtype = torch.float32 if dtype == torch.bfloat16 and case != "extreme" else torch.float64
    refs = tuple(x.detach().to(ref_dtype).requires_grad_() for x in leaves)
    expected, expected_norm = bounded_attention_reference(*refs[:3], idx, pos, refs[3] if decay else None)
    go = torch.randn_like(expected, dtype=v.dtype)
    gn = torch.randn_like(expected_norm).float()
    grads_ref = torch.autograd.grad(
        (expected, expected_norm), refs, (go.to(expected.dtype), gn.to(expected_norm.dtype))
    )
    low = tuple(x.detach().clone().requires_grad_() for x in leaves)
    baseline, baseline_norm = bounded_attention_reference(*low[:3], idx, pos, low[3] if decay else None)
    baseline_grads = torch.autograd.grad((baseline, baseline_norm), low, (go.to(baseline.dtype), gn.to(baseline_norm.dtype)))
    for _ in range(2):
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
        grads = torch.autograd.grad((out, norm), leaves, (go, gn), retain_graph=True)
        precision_policy.assert_close(out.double(), expected, kind="forward", baseline=baseline)
        live = torch.isfinite(expected_norm)
        assert torch.equal(torch.isneginf(norm), ~live)
        if live.any():
            precision_policy.assert_close(norm[live].double(), expected_norm[live], kind="log")
        if check_backward:
            for name, actual, want, base in zip(("q", "k", "v", "log_cum"), grads, grads_ref, baseline_grads):
                precision_policy.assert_close(actual.double(), want, kind="backward", baseline=base, msg=lambda error, name=name: f"{name}: {error}")
        assert torch.equal(out[~live], torch.zeros_like(out[~live]))
