"""Independent PyTorch reference for CUDA packing and its gradients."""
import torch


def pack_reference(K, V, mask, Kc=None, Vc=None, key_idx=None, n_valid=None, *, shrink=False, return_causal_counts=False):
    """Reference for allocating and in-place packing."""
    batch, time, heads, key_dim = K.shape
    value_dim = V.shape[-1]
    ranks = mask.cumsum(1, dtype=torch.int32)
    counts = ranks[:, -1] if time else ranks.new_zeros((batch, heads))
    allocating = key_idx is None
    if allocating:
        capacity = int(ranks.max().item()) if shrink and time else time
        key_idx = torch.full((batch, capacity, heads), -1, device=K.device, dtype=torch.long)
    else:
        capacity = key_idx.shape[1]
        n_valid.copy_(counts)
        # Preserve the write order for caller-provided destinations that alias.
        key_idx.fill_(-1)
        Kc.zero_()
        Vc.zero_()

    if time and capacity:
        key_idx.scatter_reduce_(
            1,
            (ranks - 1).clamp_min(0).long(),
            torch.arange(time, device=K.device, dtype=key_idx.dtype)
            .view(1, time, 1).expand(batch, time, heads).masked_fill(~mask, -1),
            reduce="amax",
            include_self=True,
        )
        indices = key_idx.clamp_min(0)[..., None]
        keys = K.gather(1, indices.expand(batch, capacity, heads, key_dim)).masked_fill(key_idx[..., None] < 0, 0)
        if not allocating:
            Kc.copy_(keys)
        values = V.gather(1, indices.expand(batch, capacity, heads, value_dim)).masked_fill(key_idx[..., None] < 0, 0)
        if not allocating:
            Vc.copy_(values)
    elif allocating:
        keys = K.new_zeros((batch, capacity, heads, key_dim))
        values = V.new_zeros((batch, capacity, heads, value_dim))

    if allocating:
        result = keys, values, key_idx, counts
        return (*result, ranks) if return_causal_counts else result


def pack_prefill_reference(k, v, mask, log, kc, vc, idx, counts, lo, last, lk, qp, pos, **_):
    """Populate a CPU test cache for ownership and position checks."""

    t = k.size(1)
    pack_reference(k, v, mask, kc[:, :t], vc[:, :t], idx[:, :t], counts)
    _write_metadata_autograd(log, idx[:, :t], lo, last, lk, qp, pos)


def _write_metadata_autograd(log_cum, key_idx, log_out, last_out, logk_out, qpos, pos):
    t_pre = log_cum.shape[1]
    t_dense = key_idx.shape[1]
    if t_pre > 0:
        log_out[:, :t_pre].copy_(log_cum)
        last_out.copy_(log_cum[:, -1, :])
    else:
        last_out.zero_()
    if t_dense > 0 and t_pre > 0:
        h_kv = key_idx.shape[2]
        g = log_cum.shape[2] // h_kv
        hq = torch.arange(h_kv, device=key_idx.device) * g
        values = log_cum[:, :, hq]
        idx = key_idx.clamp_min(0)
        logk_out[:, :t_dense].copy_(
            values.gather(1, idx).masked_fill(key_idx < 0, 0.0).to(torch.float32)
        )
    qpos.fill_(t_pre - 1)
    pos.fill_(t_pre)


def write_prefill_metadata(
    log_cum,
    key_idx,
    log_out,
    last_out,
    logk_out,
    qpos,
    pos,
    *,
    retained_empty=False,
    packed_indices=False,
):
    from fla.ops.ark.packed_forgetting_attention.prefill_metadata import _launch_metadata
    if not log_cum.is_cuda:
        return _write_metadata_autograd(
            log_cum, key_idx, log_out, last_out, logk_out, qpos, pos
        )

    differentiable = torch.is_grad_enabled() and any(
        x.requires_grad for x in (log_cum, log_out, last_out, logk_out)
    )
    t, s = log_cum.shape[1], key_idx.shape[1]
    if differentiable and t:
        out, last, packed, query_pos, position = torch.ops.ark.prefill_metadata_fwd(
            log_cum, key_idx, retained_empty, packed_indices
        )
        log_out[:, :t].copy_(out)
        last_out.copy_(last)
        if s:
            logk_out[:, :s].copy_(packed)
        if qpos.shape == query_pos.shape:
            qpos.copy_(query_pos)
        else:
            qpos.fill_(t - 1)
        pos.copy_(position)
        return
    if differentiable:
        # There are no source rows or source derivatives. Preserve the
        # destination zero_ operation's autograd semantics for an empty input.
        last_out.zero_()
        qpos.fill_(-1)
        pos.zero_()
        return
    _launch_metadata(
        log_cum,
        key_idx,
        log_out,
        last_out,
        logk_out,
        qpos,
        pos,
        retained_empty=retained_empty,
    )
