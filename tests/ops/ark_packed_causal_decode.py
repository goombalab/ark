# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Test-only decode-one-step Triton kernel for packed forgetting causal attention.

import torch
import triton
import triton.language as tl

from fla.ops.utils.op import exp2, log2

@triton.jit(do_not_specialize=['T_K', 'T_LOGF'])
def _packed_causal_attn_decode_one_step_kernel(
    Q, K, V, KEY_IDX, Q_POS_START, LOG_CUM,
    OUT, LOG_NORM,
    N_VALID,
    BH, HQ, HK, G, T_K, D, D_V, T_LOGF,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kt, stride_kh, stride_kd,
    stride_vb, stride_vt, stride_vh, stride_vd,
    stride_kib, stride_kit, stride_kih,
    stride_qps_b, stride_qps_h,
    stride_lcb, stride_lct, stride_lch,
    stride_ob, stride_oh, stride_od,
    stride_lnb, stride_lnh,
    stride_nvb, stride_nvh,
    SCALING,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    pid_v = tl.program_id(0)
    pid_bh = tl.program_id(1)
    if pid_bh >= BH:
        return

    b = pid_bh // HQ
    hq = pid_bh % HQ
    hk = hq // G

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    dv_offs = pid_v * BLOCK_DV + tl.arange(0, BLOCK_DV)
    dv_mask = dv_offs < D_V

    q_pos = tl.load(Q_POS_START + b * stride_qps_b + hq * stride_qps_h).to(tl.int32)
    n_valid_bh = tl.load(N_VALID + b * stride_nvb + hk * stride_nvh).to(tl.int32)

    q_ptrs = Q + b * stride_qb + hq * stride_qh + d_offs * stride_qd
    q_vec = tl.load(q_ptrs, mask=d_mask, other=0.0).to(tl.float32)

    log_q_ptr = LOG_CUM + b * stride_lcb + q_pos * stride_lct + hq * stride_lch
    log_q = tl.load(log_q_ptr, mask=(q_pos >= 0) & (q_pos < T_LOGF), other=0.0).to(tl.float32)

    RCP_LN2: tl.constexpr = 1.4426950216
    LN2: tl.constexpr = 0.69314718056

    m_i = -float('inf')
    l_i = 0.0
    acc = tl.zeros((BLOCK_DV,), dtype=tl.float32)

    for start_k in range(0, n_valid_bh, BLOCK_K):
        k_offs = start_k + tl.arange(0, BLOCK_K)
        k_mask = k_offs < n_valid_bh

        key_idx = tl.load(
            KEY_IDX + b * stride_kib + k_offs * stride_kit + hk * stride_kih,
            mask=k_mask,
            other=-1
        ).to(tl.int32)

        valid = k_mask & (key_idx >= 0) & (key_idx <= q_pos)

        k_ptrs = K + b * stride_kb + k_offs[:, None] * stride_kt + hk * stride_kh + d_offs[None, :] * stride_kd
        k_block = tl.load(k_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

        logits = tl.sum(k_block * q_vec[None, :], axis=1) * SCALING

        s = tl.maximum(key_idx, 0)
        log_k_ptrs = LOG_CUM + b * stride_lcb + s * stride_lct + hq * stride_lch
        valid_s = valid & (s < T_LOGF)
        log_k = tl.load(log_k_ptrs, mask=valid_s, other=0.0).to(tl.float32)

        logits = logits + (log_q - log_k)
        logits = tl.where(valid, logits, -float('inf'))

        m_curr = tl.max(logits, axis=0)
        m_new = tl.maximum(m_i, m_curr)

        alpha = tl.where(m_i > -float('inf'), exp2((m_i - m_new) * RCP_LN2), 0.0)
        beta = tl.where(m_curr > -float('inf'), exp2((m_curr - m_new) * RCP_LN2), 0.0)

        m_curr_safe = tl.where(m_curr > -float('inf'), m_curr, 0.0)
        p_unnorm = exp2((logits - m_curr_safe) * RCP_LN2)
        p_unnorm = tl.where(valid, p_unnorm, 0.0)

        l_i = l_i * alpha + tl.sum(p_unnorm, axis=0) * beta

        v_ptrs = V + b * stride_vb + k_offs[:, None] * stride_vt + hk * stride_vh + dv_offs[None, :] * stride_vd
        v_block = tl.load(v_ptrs, mask=valid[:, None] & dv_mask[None, :], other=0.0).to(tl.float32)

        wv = tl.sum(p_unnorm[:, None] * v_block, axis=0)
        acc = acc * alpha + wv * beta
        m_i = m_new

    has_mass = (m_i > -float('inf')) & (l_i > 0)
    inv_l = 1.0 / tl.maximum(l_i, 1e-12)
    out = tl.where(has_mass, acc * inv_l, 0.0)

    out_ptrs = OUT + b * stride_ob + hq * stride_oh + dv_offs * stride_od
    tl.store(out_ptrs, out, mask=dv_mask)

    if pid_v == 0:
        log_norm = m_i + log2(l_i) * LN2
        log_norm = tl.where(has_mass, log_norm, -float('inf'))
        tl.store(LOG_NORM + b * stride_lnb + hq * stride_lnh, log_norm)


def _launch_packed_causal_attn_decode_one_step_triton(
    Q: torch.Tensor,              # [B, 1, HQ, D]
    K: torch.Tensor,              # [B, Tk, HK, D]
    V: torch.Tensor,              # [B, Tk, HK, Dv]
    key_idx: torch.Tensor,        # [B, Tk, HK]
    q_pos_start: torch.Tensor,    # [B, HQ]
    logf_cumsum: torch.Tensor,    # [B, T_logf, HQ]
    scaling: float,
    *,
    n_valid: torch.Tensor | None = None,
):
    B, T_q, HQ, D = Q.shape
    assert T_q == 1, f"decode-one-step expects T_q=1, got {T_q}"
    _, T_k, HK, D_k = K.shape
    _, T_v, HK_v, D_v = V.shape
    assert HK_v == HK, f"K/V kv-head mismatch: K={HK}, V={HK_v}"
    assert D_k == D, f"Q/K dim mismatch: Q={D}, K={D_k}"
    assert HQ % HK == 0, f"HQ must be divisible by HK, got HQ={HQ}, HK={HK}"
    G = HQ // HK

    q = Q[:, 0].contiguous()
    key_idx = key_idx.contiguous()

    q_pos_start = q_pos_start.to(device=Q.device, dtype=torch.int32).contiguous()
    log_cum = logf_cumsum.to(torch.float32).contiguous()
    T_logf = log_cum.shape[1]

    if n_valid is None:
        n_valid = torch.full((B, HK), T_k, device=Q.device, dtype=torch.int32)
    else:
        n_valid = n_valid.to(torch.int32).contiguous()

    out = torch.empty(B, HQ, D_v, device=Q.device, dtype=torch.float32)
    log_norm = torch.empty(B, HQ, device=Q.device, dtype=torch.float32)

    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_DV = min(triton.next_power_of_2(D_v), 64)
    # BLOCK_K = 64
    BLOCK_K = 128

    grid = (triton.cdiv(D_v, BLOCK_DV), B * HQ)
    _packed_causal_attn_decode_one_step_kernel[grid](
        q, K, V, key_idx, q_pos_start, log_cum,
        out, log_norm,
        n_valid,
        B * HQ, HQ, HK, G, T_k, D, D_v, T_logf,
        q.stride(0), q.stride(1), q.stride(2),
        K.stride(0), K.stride(1), K.stride(2), K.stride(3),
        V.stride(0), V.stride(1), V.stride(2), V.stride(3),
        key_idx.stride(0), key_idx.stride(1), key_idx.stride(2),
        q_pos_start.stride(0), q_pos_start.stride(1),
        log_cum.stride(0), log_cum.stride(1), log_cum.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        log_norm.stride(0), log_norm.stride(1),
        n_valid.stride(0), n_valid.stride(1),
        float(scaling),
        BLOCK_K=BLOCK_K,
        BLOCK_D=BLOCK_D,
        BLOCK_DV=BLOCK_DV,
    )

    return out[:, None, :, :], log_norm[:, None, :]


def _shape_check_decode(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    key_idx: torch.Tensor,
    q_pos_start: torch.Tensor,
    logf_cumsum: torch.Tensor,
) -> None:
    assert Q.ndim == 4 and Q.shape[1] == 1, f"Q must be (B, 1, HQ, D), got {tuple(Q.shape)}"
    assert K.ndim == 4, f"K must be 4D, got {K.ndim}D"
    assert V.ndim == 4, f"V must be 4D, got {V.ndim}D"
    assert key_idx.ndim == 3, f"key_idx must be 3D, got {key_idx.ndim}D"
    assert q_pos_start.ndim == 2, f"q_pos_start must be 2D, got {q_pos_start.ndim}D"
    assert logf_cumsum.ndim == 3, f"logf_cumsum must be 3D, got {logf_cumsum.ndim}D"
    B, _, HQ, D = Q.shape
    Bk, Tk, HK, Dk = K.shape
    Bv, Tv, HKv, _ = V.shape

    assert Bk == B and Bv == B, "Batch mismatch"
    assert Tk == Tv, "K/V length mismatch"
    assert HKv == HK, "K/V kv-head mismatch"
    assert Dk == D, "Q/K dim mismatch"
    assert HQ % HK == 0, f"HQ must be divisible by HK, got HQ={HQ}, HK={HK}"

    assert key_idx.shape == (B, Tk, HK)
    assert q_pos_start.shape == (B, HQ)
    assert logf_cumsum.shape[0] == B and logf_cumsum.shape[2] == HQ


def packed_attention_decode_one_step(
    Q: torch.Tensor,              # [B, 1, H, D]
    K: torch.Tensor,              # [B, Tk, H, D]
    V: torch.Tensor,              # [B, Tk, H, Dv]
    key_idx: torch.Tensor,        # [B, Tk, H]
    q_pos_start: torch.Tensor,    # [B, H]
    logf_cumsum: torch.Tensor,    # [B, T_logf, H]
    scaling: float = 1.0,
    n_valid: torch.Tensor | None = None,
):
    if Q.ndim != 4 or Q.shape[1] != 1:
        raise ValueError(f"Expected Q shape [B, 1, H, D], got {tuple(Q.shape)}")
    if key_idx is None:
        raise ValueError("key_idx is required for decode-one-step packed attention")
    if q_pos_start is None:
        raise ValueError("q_pos_start is required for decode-one-step packed attention")
    if logf_cumsum is None:
        raise ValueError("logf_cumsum is required for decode-one-step packed attention")

    _shape_check_decode(Q, K, V, key_idx, q_pos_start, logf_cumsum)

    return _launch_packed_causal_attn_decode_one_step_triton(
        Q=Q,
        K=K,
        V=V,
        key_idx=key_idx,
        q_pos_start=q_pos_start,
        logf_cumsum=logf_cumsum,
        scaling=scaling,
        n_valid=n_valid,
    )
