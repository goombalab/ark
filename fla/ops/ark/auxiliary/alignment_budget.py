# -*- coding: utf-8 -*-
"""Fused flash-style Triton kernels for Ark auxiliary alignment.

The kernels implement the epsilon-free mix_vs_quadratic_KL contract from
fla/models/ark/ark_aux_loss.py without materializing the full
[B, Qn, T, Hkv, G] attention, decay, and mixture tensors.

The current path gathers sampled queries inside the kernel and schedules all
query groups in one grid. Forward streams over keys to compute branch and
mixture normalizers, the per-row KL, and the per-sample router-budget hard count.
Backward recomputes the logits and returns gradients for attention inputs,
linear inputs, decay, and router scores. Duplicate sampled positions require
FP32 atomic query-gradient scatters. Full input backward launches groups in
fixed host order; router-only backward computes independent group partials in
parallel and combines them in the original group order on device.

ReLU uses the raw positive-feature contraction. EXP and 1+ELU use a stable
mode: their full-range log-feature contraction supplies FP32 linear log logits,
and the fused alignment kernel returns the corresponding FP32 cotangent to its
exact VJP.

Router probabilities enter the mixture linearly in probability space, absent
linear mass is represented by exact -inf log mass, and keys with zero mass
from both branches are excluded from the KL. Per-element fused math is FP32.
"""

import math
from typing import Tuple

from fla.ops.utils.op import logsigmoid_triton
from fla.ops.ark.routing import logit_threshold
from fla.ops.ark.auxiliary.positive_feature_log_dot import _is_h100
from fla.utils import host_cdiv, host_next_power_of_2

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# The eps-free contract has no floor and no clamp: the former _TINY and
# _CLAMP_MIN constants are deleted (contract: configs/tests referencing them
# fail loudly).
# (tl.constexpr instances: Triton >= 3.7 only allows constexpr globals in jit.)
_NEG_INF = tl.constexpr(float("-inf"))


# ---------------------------------------------------------------------------
# Tile helpers shared by forward and backward. Launch shapes and reduction
# schedules can differ, so shared formulas do not imply bitwise-identical logits.
# ---------------------------------------------------------------------------


@triton.jit
def _aux_mix_tile(
    att_full, lin_full,
    rz_bh_ptr, sz_t,
    t0, T, LSEa, LSEl,
    TB: tl.constexpr,
    LOG_SA=0.0, LOG_SL=0.0,
    SPLIT_NORMALIZER: tl.constexpr = False,
):
    """Per-key max-shift mixture for one tile (eps-free contract; module
    docstring and fla/models/ark/ark_aux_loss.py).

    Returns (la, ll, att_w, lin_w, mass, valid, mix_raw, ps, pl, z):
      la, ll   normalized branch log-probs, full range (fp32; -inf at masked
               keys and absent lin mass; ll forced to -inf for rows with no
               lin mass anywhere, the has_lin gate on LSEl == -inf).
      att_w, lin_w are the max-shifted weights including the router.
      mass is their sum.
      valid    mass > 0 (per-key has-mass mask; padding columns included:
               their branches are both -inf).
      mix_raw  m + log(mass) at valid keys, -inf elsewhere.
      ps, pl are FP32 router probabilities for backward.
      z is the raw router logit for the hard budget comparison.
    """
    t_off = t0 + tl.arange(0, TB)
    tmask = t_off < T
    z = tl.load(rz_bh_ptr + t_off * sz_t, mask=tmask, other=0.0).to(tl.float32)
    la = att_full - LSEa[:, None]
    if SPLIT_NORMALIZER:
        la = la - LOG_SA[:, None]
    has_lin = LSEl > _NEG_INF
    lsel_safe = tl.where(has_lin, LSEl, 0.0)
    ll = lin_full - lsel_safe[:, None]
    if SPLIT_NORMALIZER:
        ll = ll - LOG_SL[:, None]
    ll = tl.where(has_lin[:, None], ll, _NEG_INF)
    log_ps, log_pl = logsigmoid_triton(z, return_pair=True)
    att_branch = la + log_ps[None, :]
    lin_branch = ll + log_pl[None, :]
    m = tl.maximum(att_branch, lin_branch)
    m_safe = tl.where(m > _NEG_INF, m, 0.0)
    att_w = tl.exp(att_branch - m_safe)
    lin_w = tl.exp(lin_branch - m_safe)
    mass = att_w + lin_w
    ps = tl.exp(log_ps)
    pl = tl.exp(log_pl)
    valid = mass > 0.0
    mix_raw = tl.where(valid, m_safe + tl.log(mass), _NEG_INF)
    return (
        la,
        ll,
        att_w,
        lin_w,
        mass,
        valid,
        mix_raw,
        ps,
        pl,
        z,
    )


# ---------------------------------------------------------------------------
# Launchers
# ---------------------------------------------------------------------------

_TL_DTYPE = {torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}

# These conservative SM100 settings
# compile the production BF16 specialization (Qn=10, G=8, D=DL=128) to
# 24,832 bytes shared forward and 17,408 bytes backward, with no tensor-memory
# allocation.
# None is the default. A dtype key overrides it for that dtype only.
_V2_FWD_CFG = {None: (32, 2)}
_V2_BWD_CFG = {None: (32, 1)}


def alignment_budget_kernel_geometry_supported(
    dtype: torch.dtype,
    num_aux_queries: int,
    groups: int,
    attention_dim: int,
    feature_dim: int,
) -> bool:
    """Whether the fused path is in its calibrated safe envelope.

    Keep this predicate conservative: Triton otherwise compiles successfully
    and raises ``OutOfResources`` only at launch.
    """

    dimensions = (num_aux_queries, groups, attention_dim, feature_dim)
    if any(int(value) <= 0 for value in dimensions):
        return False
    # G does not change a single program's device-resource footprint. Keep the
    # independently scheduled group envelope explicitly calibrated.
    if int(groups) > 16:
        return False
    query_block = max(16, 1 << (int(num_aux_queries) - 1).bit_length())
    if dtype == torch.bfloat16:
        # QB=128 reaches Blackwell's exact 512-column tensor-memory ceiling;
        # stop at QB=64 so compiler/layout changes retain real headroom.
        return (
            query_block <= 64
            and attention_dim <= 128
            and feature_dim <= 128
        )
    if dtype == torch.float32:
        # FP32's live query/feature tiles are substantially larger; the
        # calibrated per-group boundary is QB=64, D=DL=64.
        return (
            query_block <= 64
            and attention_dim <= 64
            and feature_dim <= 64
        )
    return False


def _raise_unsupported_geometry(
    dtype: torch.dtype,
    num_aux_queries: int,
    groups: int,
    attention_dim: int,
    feature_dim: int,
) -> None:
    query_block = max(16, 1 << (int(num_aux_queries) - 1).bit_length())
    rows = query_block * int(groups)
    raise ValueError(
        "fused aux loss geometry exceeds the resource-safe Triton envelope: "
        f"dtype={dtype}, num_aux_queries={num_aux_queries}, G={groups}, "
        f"ROWS={rows}, D={attention_dim}, D_lin={feature_dim}; "
        "use AuxLoss.compute_alignment_eager for a reference computation"
    )


# ---------------------------------------------------------------------------
# Kernels and launchers
# ---------------------------------------------------------------------------



@triton.jit
def _aux_logits_tile_one_group(
    k_bh_ptr, kl_bh_ptr, linear_logits_bh_ptr, f_b_ptr,
    sk_t, sk_d, skl_t, skl_g, skl_d,
    sll_q, sll_t, sll_g, sf_t,
    q_all, ql_all, qrow, row_mask, idx_r, f_idx_r, hq_sf,
    t0, T, SQRT_D, LS,
    LOG_INPUT: tl.constexpr,
    group,
    D: tl.constexpr, DBLK: tl.constexpr,
    DL: tl.constexpr, DLBLK: tl.constexpr,
    TB: tl.constexpr,
    ROW_TILE: tl.constexpr = 0,
):
    """Logit tile for one GQA group selected by the program id.

    Keeping the group scalar avoids the ROWS=QB*G tensor-memory footprint and the
    static G loop of an all-group program.
    """
    t_off = t0 + tl.arange(0, TB)
    tmask = t_off < T
    dcols = tl.arange(0, DBLK)
    dlcols = tl.arange(0, DLBLK)

    kt = tl.load(
        k_bh_ptr + t_off[:, None] * sk_t + dcols[None, :] * sk_d,
        mask=tmask[:, None] & (dcols[None, :] < D), other=0.0,
    )
    acc = tl.dot(q_all, tl.trans(kt), input_precision="ieee")
    if ROW_TILE > 0:
        acc = tl.gather(acc, tl.broadcast_to(tl.arange(0, ROW_TILE)[:, None], (ROW_TILE, TB)), 0)
    att = acc / SQRT_D

    if LOG_INPUT:
        linlog = tl.load(
            linear_logits_bh_ptr
            + qrow[:, None] * sll_q
            + t_off[None, :] * sll_t
            + group * sll_g,
            mask=row_mask[:, None] & tmask[None, :],
            other=_NEG_INF,
        ).to(tl.float32)
        # These outputs are consumed only by the raw-feature backward branch.
        v = tl.zeros(linlog.shape, tl.float32)
        gate_lin = tl.zeros(linlog.shape, tl.int1)
    else:
        klt = tl.load(
            kl_bh_ptr + t_off[:, None] * skl_t + group * skl_g
            + dlcols[None, :] * skl_d,
            mask=tmask[:, None] & (dlcols[None, :] < DL), other=0.0,
        )
        lacc = tl.dot(ql_all, tl.trans(klt), input_precision="ieee")
        if ROW_TILE > 0:
            lacc = tl.gather(lacc, tl.broadcast_to(tl.arange(0, ROW_TILE)[:, None], (ROW_TILE, TB)), 0)
        v = lacc * LS
        gate_lin = v > 0.0
        linlog = tl.where(gate_lin, tl.log(v), _NEG_INF)

    fdense = tl.load(
        f_b_ptr + t_off[None, :] * sf_t + hq_sf,
        mask=tmask[None, :], other=0.0,
    )
    decay = f_idx_r[:, None] - fdense
    valid = (t_off[None, :] <= idx_r[:, None]) & tmask[None, :]
    att_full = tl.where(valid, att + decay, _NEG_INF)
    lin_full = tl.where(valid, linlog + decay, _NEG_INF)
    return att_full, lin_full, v, gate_lin


@triton.jit(do_not_specialize=[
    "T", "sq_b", "sk_b", "sql_b", "skl_b", "sll_b", "sll_q", "sf_b", "sz_b",
])
def _fused_aux_v2_fwd_kernel(
    q_ptr, k_ptr, ql_ptr, kl_ptr, linear_logits_ptr, f_ptr,
    rz_ptr, idx_ptr,
    klout_ptr, lsea_ptr, lsel_ptr, lsem_ptr, sqout_ptr, lsum_ptr,
    sq_b, sq_t, sq_h, sq_d,
    sk_b, sk_t, sk_h, sk_d,
    sql_b, sql_t, sql_h, sql_d,
    skl_b, skl_t, skl_h, skl_g, skl_d,
    sll_b, sll_q, sll_t, sll_h, sll_g,
    sf_b, sf_t, sf_h,
    sz_b, sz_t, sz_h,
    si_b, si_q,
    so_b, so_q, so_h, so_g,
    T, HKV, Qn,
    SQRT_D, LS, THR,
    LOG_INPUT: tl.constexpr,
    KV_DECAY: tl.constexpr,
    QB: tl.constexpr, G: tl.constexpr,
    D: tl.constexpr, DBLK: tl.constexpr,
    DL: tl.constexpr, DLBLK: tl.constexpr,
    TB: tl.constexpr,
    ROW_TILE: tl.constexpr = 0,
    BUDGET_PARTIALS: tl.constexpr = False,
    QK_BATCH_SCALE: tl.constexpr = 1,
):
    sq_b *= QK_BATCH_SCALE
    sk_b *= QK_BATCH_SCALE
    sql_b *= QK_BATCH_SCALE
    skl_b *= QK_BATCH_SCALE
    pid = tl.program_id(0)
    group = pid % G
    pid //= G
    b = pid // HKV
    h = pid % HKV

    RQ: tl.constexpr = ROW_TILE if ROW_TILE > 0 else QB
    if ROW_TILE > 0:
        qrow = tl.program_id(1) * RQ + tl.arange(0, RQ)
    else:
        qrow = tl.arange(0, QB)
    row_mask = qrow < Qn
    dcols = tl.arange(0, DBLK)
    dlcols = tl.arange(0, DLBLK)

    # In-kernel gather: sampled query rows live at t = idx[b, qrow] in the
    # full [B, T, Hq, *] tensors, head h_q = h * G + group. Masked rows read row 0 of
    # head h*G (in range) and are dropped by row_mask.
    idx_r = tl.load(idx_ptr + b * si_b + qrow * si_q, mask=row_mask, other=0)
    if ROW_TILE > 0:
        # Tensor-core contractions retain their minimum row tile; only the
        # live query rows enter the scalar mixture and normalization work.
        dot_row = tl.program_id(1) * RQ + tl.arange(0, QB)
        dot_mask = (dot_row < Qn) & (tl.arange(0, QB) < RQ)
        idx_dot = tl.load(idx_ptr + b * si_b + dot_row * si_q, mask=dot_mask, other=0)
    else:
        dot_mask = row_mask
        idx_dot = idx_r
    owns_budget = group == 0
    if ROW_TILE > 0:
        owns_budget = owns_budget & (tl.program_id(1) == 0)
    hq_row = h * G + group
    q_all = tl.load(
        q_ptr + b * sq_b + idx_dot[:, None] * sq_t + hq_row * sq_h
        + dcols[None, :] * sq_d,
        mask=dot_mask[:, None] & (dcols[None, :] < D), other=0.0,
    )
    ql_all = tl.load(
        ql_ptr + b * sql_b + idx_dot[:, None] * sql_t + hq_row * sql_h
        + dlcols[None, :] * sql_d,
        mask=dot_mask[:, None] & (dlcols[None, :] < DL), other=0.0,
    )
    hq_sf = (h if KV_DECAY else hq_row) * sf_h
    f_idx_r = tl.load(f_ptr + b * sf_b + idx_r * sf_t + hq_sf, mask=row_mask, other=0.0)

    k_bh = k_ptr + b * sk_b + h * sk_h
    kl_bh = kl_ptr + b * skl_b + h * skl_h
    linear_logits_bh = linear_logits_ptr + b * sll_b + h * sll_h
    f_b = f_ptr + b * sf_b
    rz_bh = rz_ptr + b * sz_b + h * sz_h

    # ---- pass 1: LSE_att, LSE_lin ----
    m_a = tl.full((RQ,), _NEG_INF, tl.float32)
    s_a = tl.zeros((RQ,), tl.float32)
    m_l = tl.full((RQ,), _NEG_INF, tl.float32)
    s_l = tl.zeros((RQ,), tl.float32)
    for t0 in range(0, T, TB):
        att_full, lin_full, _, _ = _aux_logits_tile_one_group(
            k_bh, kl_bh, linear_logits_bh, f_b,
            sk_t, sk_d, skl_t, skl_g, skl_d, sll_q, sll_t, sll_g, sf_t,
            q_all, ql_all, qrow, row_mask, idx_r, f_idx_r, hq_sf,
            t0, T, SQRT_D, LS,
            LOG_INPUT, group, D, DBLK, DL, DLBLK, TB, ROW_TILE,
        )
        ta = tl.max(att_full, axis=1)
        m_new = tl.maximum(m_a, ta)
        s_a = s_a * tl.exp(m_a - m_new) + tl.sum(tl.exp(att_full - m_new[:, None]), axis=1)
        m_a = m_new
        tlin = tl.max(lin_full, axis=1)
        m_new = tl.maximum(m_l, tlin)
        # All-absent lin rows keep m_l == -inf across tiles: guard the shift
        # (exp(-inf - -inf) is NaN) so their sum stays an exact 0 and
        # LSE_lin == -inf, the has_lin gate of the eps-free contract.  (The
        # att LSE needs no guard: every row sees the always-valid t == 0 key
        # in its first tile, so m_a is finite from tile 0.)
        l_scale = tl.where(m_new > _NEG_INF, tl.exp(m_l - m_new), 0.0)
        s_l = s_l * l_scale + tl.sum(
            tl.where(m_new[:, None] > _NEG_INF, tl.exp(lin_full - m_new[:, None]), 0.0),
            axis=1,
        )
        m_l = m_new
    # Normalize with separate maximum/log-sum components. Rounding their
    # sum first loses small residuals that matter for the scalar KL loss.
    log_sa = tl.log(s_a)
    log_sl = tl.log(tl.where(s_l > 0.0, s_l, 1.0))
    LSEa = m_a + log_sa
    LSEl = m_l + log_sl  # exactly -inf when linear mass is absent

    # ---- pass 2: LSE_mix (online), A, Sq + router budget hard-count.
    # Group 0 visits rs[b, :, h] once for the budget; other groups use the same
    # router scores only for their alignment mixture. ----
    m_z = tl.full((RQ,), _NEG_INF, tl.float32)
    s_z = tl.zeros((RQ,), tl.float32)
    a_acc = tl.zeros((RQ,), tl.float32)
    sq_acc = tl.zeros((RQ,), tl.float32)
    cnt = tl.zeros((TB,), tl.float32)
    for t0 in range(0, T, TB):
        att_full, lin_full, _, _ = _aux_logits_tile_one_group(
            k_bh, kl_bh, linear_logits_bh, f_b,
            sk_t, sk_d, skl_t, skl_g, skl_d, sll_q, sll_t, sll_g, sf_t,
            q_all, ql_all, qrow, row_mask, idx_r, f_idx_r, hq_sf,
            t0, T, SQRT_D, LS,
            LOG_INPUT, group, D, DBLK, DL, DLBLK, TB, ROW_TILE,
        )
        (
            la,
            _,
            _,
            _,
            _,
            valid,
            mix_raw,
            _,
            _,
            z,
        ) = _aux_mix_tile(
            att_full,
            lin_full,
            rz_bh,
            sz_t,
            t0,
            T,
            m_a,
            m_l,
            TB,
            LOG_SA=log_sa, LOG_SL=log_sl, SPLIT_NORMALIZER=True,
        )
        t_off = t0 + tl.arange(0, TB)
        tmask = t_off < T
        cnt += tl.where(
            owns_budget & tmask & (z <= THR),
            1.0,
            0.0,
        )
        # valid already excludes masked keys and padding columns; sums run
        # over valid keys only (eager per-key has-mass exclusion).
        w = tl.where(valid, tl.exp(la), 0.0)
        a_acc += tl.sum(tl.where(valid, w * (la - mix_raw), 0.0), axis=1)
        sq_acc += tl.sum(w, axis=1)
        tz = tl.max(mix_raw, axis=1)
        m_new = tl.maximum(m_z, tz)
        # Guard the online update for all-invalid tiles (mix_raw == -inf).
        z_scale = tl.where(m_new > _NEG_INF, tl.exp(m_z - m_new), 0.0)
        s_z = s_z * z_scale + tl.sum(
            tl.where(m_new[:, None] > _NEG_INF, tl.exp(mix_raw - m_new[:, None]), 0.0),
            axis=1,
        )
        m_z = m_new
    Z = m_z + tl.log(s_z)

    out_off = b * so_b + qrow * so_q + h * so_h + group * so_g
    # Empty rows: Z == -inf with a_acc == sq_acc == 0 -> exact-0 KL row.
    Z_safe = tl.where(Z > _NEG_INF, Z, 0.0)
    tl.store(klout_ptr + out_off, a_acc + Z_safe * sq_acc, mask=row_mask)
    tl.store(lsea_ptr + out_off, LSEa, mask=row_mask)
    tl.store(lsel_ptr + out_off, LSEl, mask=row_mask)
    tl.store(lsem_ptr + out_off, Z, mask=row_mask)
    tl.store(sqout_ptr + out_off, sq_acc, mask=row_mask)
    # Query tile 0 of group 0 owns each per-head count. Training writes
    # disjoint partials; the row-output API retains its per-sample atomic sum.
    if BUDGET_PARTIALS:
        tl.store(lsum_ptr + b.to(tl.int64) * HKV + h, tl.sum(cnt), mask=owns_budget)
    else:
        tl.atomic_add(lsum_ptr + b, tl.sum(cnt), mask=owns_budget)


@triton.jit(do_not_specialize=[
    "T", "sq_b", "sk_b", "sql_b", "skl_b", "sll_b", "sll_q", "sf_b", "sz_b", "sdq_b",
    "sdk_b", "sdql_b", "sdkl_b", "sdll_b", "sdll_q", "sdf_b", "sdr_b", "DRS_NUM",
])
def _fused_aux_v2_bwd_kernel(
    q_ptr, k_ptr, ql_ptr, kl_ptr, linear_logits_ptr, f_ptr,
    rz_ptr, idx_ptr,
    lsea_ptr, lsel_ptr, lsem_ptr, sqin_ptr, gkl_ptr, gls_ptr,
    dq_ptr, dk_ptr, dql_ptr, dkl_ptr, dlinear_logits_ptr, df_ptr, drs_ptr,
    dps_partial_ptr, rowsum_ptr,
    sq_b, sq_t, sq_h, sq_d,
    sk_b, sk_t, sk_h, sk_d,
    sql_b, sql_t, sql_h, sql_d,
    skl_b, skl_t, skl_h, skl_g, skl_d,
    sll_b, sll_q, sll_t, sll_h, sll_g,
    sf_b, sf_t, sf_h,
    sz_b, sz_t, sz_h,
    si_b, si_q,
    so_b, so_q, so_h, so_g,
    sg_b, sg_q, sg_h, sg_g,
    sdq_b, sdq_t, sdq_h, sdq_d,
    sdk_b, sdk_t, sdk_h, sdk_d,
    sdql_b, sdql_t, sdql_h, sdql_d,
    sdkl_b, sdkl_t, sdkl_h, sdkl_g, sdkl_d,
    sdll_b, sdll_q, sdll_t, sdll_h, sdll_g,
    sdf_b, sdf_t, sdf_h,
    sdr_b, sdr_t, sdr_h,
    T, HKV, Qn,
    SQRT_D, LS,
    DTYPE: tl.constexpr,
    LOG_INPUT: tl.constexpr,
    KV_DECAY: tl.constexpr,
    INPUT_GRADS: tl.constexpr,
    QB: tl.constexpr, G: tl.constexpr, GROUP_IDX: tl.constexpr, DRS_NUM,
    D: tl.constexpr, DBLK: tl.constexpr,
    DL: tl.constexpr, DLBLK: tl.constexpr,
    TB: tl.constexpr,
):
    pid = tl.program_id(0)
    if not INPUT_GRADS:
        pid = pid.to(tl.int64)
    GROUP = GROUP_IDX if INPUT_GRADS else pid % G
    if not INPUT_GRADS:
        pid = pid // G
    b = pid // HKV
    h = pid % HKV

    qrow = tl.arange(0, QB)
    row_mask = qrow < Qn
    dcols = tl.arange(0, DBLK)
    dlcols = tl.arange(0, DLBLK)

    idx_r = tl.load(idx_ptr + b * si_b + qrow * si_q, mask=row_mask, other=0)
    hq_row = h * G + GROUP
    q_all = tl.load(
        q_ptr + b * sq_b + idx_r[:, None] * sq_t + hq_row * sq_h
        + dcols[None, :] * sq_d,
        mask=row_mask[:, None] & (dcols[None, :] < D), other=0.0,
    )
    ql_all = tl.load(
        ql_ptr + b * sql_b + idx_r[:, None] * sql_t + hq_row * sql_h
        + dlcols[None, :] * sql_d,
        mask=row_mask[:, None] & (dlcols[None, :] < DL), other=0.0,
    )
    hq_sf = (h if KV_DECAY else hq_row) * sf_h
    f_idx_r = tl.load(f_ptr + b * sf_b + idx_r * sf_t + hq_sf, mask=row_mask, other=0.0)

    out_off = b * so_b + qrow * so_q + h * so_h + GROUP * so_g
    LSEa = tl.load(lsea_ptr + out_off, mask=row_mask, other=0.0)
    LSEl = tl.load(lsel_ptr + out_off, mask=row_mask, other=0.0)
    Z = tl.load(lsem_ptr + out_off, mask=row_mask, other=0.0)
    Sq = tl.load(sqin_ptr + out_off, mask=row_mask, other=0.0)
    c = tl.load(
        gkl_ptr + b * sg_b + qrow * sg_q + h * sg_h + GROUP * sg_g,
        mask=row_mask, other=0.0,
    )

    k_bh = k_ptr + b * sk_b + h * sk_h
    kl_bh = kl_ptr + b * skl_b + h * skl_h
    linear_logits_bh = linear_logits_ptr + b * sll_b + h * sll_h
    f_b = f_ptr + b * sf_b
    rz_bh = rz_ptr + b * sz_b + h * sz_h

    if INPUT_GRADS:
        # ---- pass B1: S_a = sum_t E, S_l = sum_t F ----
        s_a = tl.zeros((QB,), tl.float32)
        s_l = tl.zeros((QB,), tl.float32)
        for t0 in range(0, T, TB):
            att_full, lin_full, v, gate_lin = _aux_logits_tile_one_group(
                k_bh, kl_bh, linear_logits_bh, f_b,
                sk_t, sk_d, skl_t, skl_g, skl_d, sll_q, sll_t, sll_g, sf_t,
                q_all, ql_all, qrow, row_mask, idx_r, f_idx_r, hq_sf,
                t0, T, SQRT_D, LS,
                LOG_INPUT, GROUP, D, DBLK, DL, DLBLK, TB,
            )
            la, ll, att_w, lin_w, mass, valid, mix_raw, ps, pl, _ = _aux_mix_tile(
                att_full,
                lin_full,
                rz_bh,
                sz_t,
                t0,
                T,
                LSEa,
                LSEl,
                TB,
            )
            # Exact-zero masks replace the old -1e4 clamp gates: everything is
            # gated on valid (mass > 0); invalid keys have w == sigma == 0 and
            # alpha/beta forced to an exact 0 (mix' is a constant -inf there, so
            # no gradient flows by definition of the masked limit).
            w = tl.where(valid, tl.exp(la), 0.0)
            sigma = tl.where(valid, tl.exp(mix_raw - Z[:, None]), 0.0)
            Gt = Sq[:, None] * sigma - w
            alpha = tl.where(valid, att_w / mass, 0.0)
            beta = tl.where(valid, lin_w / mass, 0.0)
            s_a += tl.sum(Gt * alpha, axis=1)
            s_l += tl.sum(Gt * beta, axis=1)

    # ---- pass B2: emit all gradients. d_k and d_rs reduce across fixed-order
    # group launches; d_k_lin / d_logf-dense / rowsum are group-disjoint. Only
    # the final dq/dq_lin scatter needs atomics (duplicate idx rows). ----
    dq_acc = tl.zeros((QB, DBLK), tl.float32)
    dql_acc = tl.zeros((QB, DLBLK), tl.float32)
    rowsum = tl.zeros((QB,), tl.float32)
    # Router-only gradients are independent across key tiles. Full input
    # gradients retain one key partition for their cross-key row reductions.
    for t0 in range(tl.program_id(1) * TB, T, tl.num_programs(1) * TB):
        att_full, lin_full, v, gate_lin = _aux_logits_tile_one_group(
            k_bh, kl_bh, linear_logits_bh, f_b,
            sk_t, sk_d, skl_t, skl_g, skl_d, sll_q, sll_t, sll_g, sf_t,
            q_all, ql_all, qrow, row_mask, idx_r, f_idx_r, hq_sf,
            t0, T, SQRT_D, LS,
            LOG_INPUT, GROUP, D, DBLK, DL, DLBLK, TB,
        )
        la, ll, att_w, lin_w, mass, valid, mix_raw, ps, pl, _ = _aux_mix_tile(
            att_full,
            lin_full,
            rz_bh,
            sz_t,
            t0,
            T,
            LSEa,
            LSEl,
            TB,
        )
        t_off = t0 + tl.arange(0, TB)
        tmask1 = t_off < T
        tmask = tmask1[None, :]
        w = tl.where(valid, tl.exp(la), 0.0)
        sigma = tl.where(valid, tl.exp(mix_raw - Z[:, None]), 0.0)
        Gt = Sq[:, None] * sigma - w
        alpha = tl.where(valid, att_w / mass, 0.0)
        beta = tl.where(valid, lin_w / mass, 0.0)
        E = Gt * alpha
        F = Gt * beta

        rv = row_mask[:, None]
        drs_off = b * sdr_b + t_off * sdr_t + h * sdr_h
        # Direct logit VJP.  For p=sigmoid(z), the derivative of one
        # mixture log-mass is
        #   alpha*(1-p) - beta*p,
        # where alpha/beta are normalized branch responsibilities.  It
        # is bounded in [-1, 1], so neither reciprocal probabilities nor
        # score-space Inf-Inf cancellation can occur.
        dlogmix_dz = alpha * pl[None, :] - beta * ps[None, :]
        sdz = tl.sum(
            tl.where(rv, c[:, None] * Gt * dlogmix_dz, 0.0),
            axis=0,
        )
        if not INPUT_GRADS and G != 1:
            tl.store(dps_partial_ptr + GROUP * DRS_NUM + drs_off,
                     sdz, mask=tmask1)
        else:
            if G == 1:
                sdz_total = sdz
            elif GROUP == 0:
                sdz_total = sdz
            else:
                sdz_total = tl.load(
                    dps_partial_ptr + drs_off,
                    mask=tmask1,
                    other=0.0,
                ) + sdz
            if G == 1 or GROUP == G - 1:
                # The budget STE soft path is 1-sigmoid(z), whose derivative
                # is exactly -p*(1-p).  Both factors come from stable
                # log-sigmoid weights above.
                tl.store(
                    drs_ptr + drs_off,
                    sdz_total - tl.load(gls_ptr + b) * ps * pl,
                    mask=tmask1,
                )
            else:
                tl.store(
                    dps_partial_ptr + drs_off,
                    sdz_total,
                    mask=tmask1,
                )

        if INPUT_GRADS:
            # --- logits grads (full-range la/ll; exact 0 at -inf, no clamp
            # gates) ---
            pi = tl.where(tmask, tl.exp(la), 0.0)
            rho = tl.where(tmask, tl.exp(ll), 0.0)
            gatt = tl.where(rv, c[:, None] * (E - pi * s_a[:, None]), 0.0)
            glin = tl.where(rv, c[:, None] * (F - rho * s_l[:, None]), 0.0)

            # --- att branch -> d_q (gathered rows), d_k ---
            gq2 = (gatt / SQRT_D).to(DTYPE)
            kt = tl.load(
                k_bh + t_off[:, None] * sk_t + dcols[None, :] * sk_d,
                mask=tmask1[:, None] & (dcols[None, :] < D), other=0.0,
            )
            dq_acc = tl.dot(gq2, kt, dq_acc, input_precision="ieee")
            dk_tile = tl.dot(tl.trans(gq2), q_all, input_precision="ieee")
            dk_off = (
                b * sdk_b + t_off[:, None] * sdk_t + h * sdk_h
                + dcols[None, :] * sdk_d
            )
            dk_mask = tmask1[:, None] & (dcols[None, :] < D)
            if GROUP != 0:
                dk_tile += tl.load(dk_ptr + dk_off, mask=dk_mask, other=0.0)
            tl.store(
                dk_ptr + dk_off,
                dk_tile, mask=dk_mask,
            )

            if LOG_INPUT:
                # The stable log-feature contraction is a separate custom op.  Its
                # exact VJP consumes this cotangent without materializing unsafe
                # EXP/1+ELU features or a raw positive-feature dot.
                tl.store(
                    dlinear_logits_ptr
                    + b * sdll_b
                    + qrow[:, None] * sdll_q
                    + t_off[None, :] * sdll_t
                    + h * sdll_h
                    + GROUP * sdll_g,
                    glin,
                    mask=row_mask[:, None] & tmask,
                )
            else:
                # Raw-feature branch -> d_q_lin (gathered rows), d_k_lin.
                g1 = glin / tl.where(gate_lin, v, 1.0)
                g1 = tl.where(gate_lin, g1, 0.0)
                g2 = (g1 * LS).to(DTYPE)
                klt = tl.load(
                    kl_bh + t_off[:, None] * skl_t + GROUP * skl_g
                    + dlcols[None, :] * skl_d,
                    mask=tmask1[:, None] & (dlcols[None, :] < DL), other=0.0,
                )
                dql_acc = tl.dot(g2, klt, dql_acc, input_precision="ieee")
                dkl_tile = tl.dot(tl.trans(g2), ql_all, input_precision="ieee")
                tl.store(
                    dkl_ptr + b * sdkl_b + t_off[:, None] * sdkl_t + h * sdkl_h
                    + GROUP * sdkl_g + dlcols[None, :] * sdkl_d,
                    dkl_tile, mask=tmask1[:, None] & (dlcols[None, :] < DL),
                )

            # --- decay -> d_logf_cumsum (dense part + per-row idx sums) ---
            gdecay = gatt + glin
            sumq = tl.sum(gdecay, axis=0)
            tl.store(
                df_ptr + b * sdf_b + t_off * sdf_t + (h * G + GROUP) * sdf_h,
                -sumq, mask=tmask1,
            )
            rowsum += tl.sum(gdecay, axis=1)

    if INPUT_GRADS:
        # Scatter dq/dq_lin into the FULL [B, T, Hq, *] grads at the gathered
        # rows. idx may contain duplicates within this program (same g, same
        # sampled t), so the adds must be atomic.
        tl.atomic_add(
            dq_ptr + b * sdq_b + idx_r[:, None] * sdq_t + hq_row * sdq_h
            + dcols[None, :] * sdq_d,
            dq_acc, mask=row_mask[:, None] & (dcols[None, :] < D),
        )
        if not LOG_INPUT:
            tl.atomic_add(
                dql_ptr + b * sdql_b + idx_r[:, None] * sdql_t + hq_row * sdql_h
                + dlcols[None, :] * sdql_d,
                dql_acc, mask=row_mask[:, None] & (dlcols[None, :] < DL),
            )
        tl.store(rowsum_ptr + out_off, rowsum, mask=row_mask)


# ---------------------------------------------------------------------------
# v2 launchers
# ---------------------------------------------------------------------------


def _common_meta_v2(q, q_lin, k, router_logits, logf_cumsum, idx):
    B, T, Hq, D = q.shape
    Dl = 1 if q_lin is None else q_lin.shape[-1]
    Hkv = k.shape[2]
    if router_logits.shape != (B, T, Hkv):
        raise ValueError(f"router_logits must have shape {(B, T, Hkv)}, got {tuple(router_logits.shape)}")
    if Hq % Hkv != 0:
        raise ValueError(f"Hq={Hq} must be divisible by Hkv={Hkv}")
    G = Hq // Hkv
    Qn = idx.shape[1]
    if q.dtype not in _TL_DTYPE or router_logits.dtype not in _TL_DTYPE:
        raise ValueError(
            f"fused aux loss supports bf16/fp32 inputs, got q={q.dtype}, "
            f"router_logits={router_logits.dtype}"
        )
    if logf_cumsum.shape not in ((B, T, Hkv), (B, T, Hq)):
        raise ValueError("decay must have shape [B,T,Hkv] or [B,T,Hq]")
    if logf_cumsum.dtype != torch.float32:
        raise ValueError(f"fused aux loss expects fp32 logf_cumsum, got {logf_cumsum.dtype}")
    if idx.dtype != torch.int64:
        raise ValueError(f"fused aux loss v2 expects int64 idx, got {idx.dtype}")
    QB = max(16, host_next_power_of_2(Qn))
    if not alignment_budget_kernel_geometry_supported(q.dtype, Qn, G, D, Dl):
        _raise_unsupported_geometry(q.dtype, Qn, G, D, Dl)
    DBLK = max(16, host_next_power_of_2(D))
    DLBLK = max(16, host_next_power_of_2(Dl))
    return B, T, Qn, Hkv, G, D, Dl, QB, DBLK, DLBLK


def _launch_fused_aux_v2_fwd(
    q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx, linear_scale, router_threshold,
    linear_logits=None, budget_partials=False,
):
    B, T, Qn, Hkv, G, D, Dl, QB, DBLK, DLBLK = _common_meta_v2(
        q, q_lin, k, router_logits, logf_cumsum, idx
    )
    stats = [
        torch.empty((B, Qn, Hkv, G), device=q.device, dtype=torch.float32)
        for _ in range(5)
    ]
    kl_row, lse_att, lse_lin, lse_mix, sq = stats
    # Aggregated training outputs use fully written per-head partials,
    # avoiding initialization before finalizing the mean and sample counts.
    linear_sum = (torch.empty((B, Hkv), device=q.device, dtype=torch.float32)
                  if budget_partials else torch.zeros((B,), device=q.device, dtype=torch.float32))
    log_input = linear_logits is not None
    linear_logits_arg = q if linear_logits is None else linear_logits
    linear_logits_stride = (0,) * 5 if linear_logits is None else linear_logits.stride()
    row_tile = 0
    tb, num_stages = _V2_FWD_CFG.get(q.dtype, _V2_FWD_CFG[None])
    num_warps = 8
    # H100 small-batch log-feature training underfills the original
    # one-program-per-head grid. Tile sampled queries while keeping the same
    # two streaming passes and one launch; no partial arrays or extra saves.
    if (
        log_input and q.dtype == torch.bfloat16 and D in (64, 128)
        and 4 <= Qn <= 16 and B * Hkv * G <= 64 and T >= 512
        and _is_h100(q.device)
    ):
        # D64's wider head/batch grids benefit from four sampled rows per
        # program; the smallest grids use two to expose enough parallelism.
        row_tile = 4 if D == 64 and B * Hkv * G > 16 else 2
        tb, num_stages = 512, 1
    grid = (B * Hkv * G, host_cdiv(Qn, row_tile)) if row_tile else (B * Hkv * G,)
    # A dense batch of aligned token rows has the same alignment at any T.
    qs, ks = q.stride(), k.stride()
    qls = (0,) * 4 if log_input else q_lin.stride()
    kls = (0,) * 5 if log_input else k_lin_g.stride()
    qk_batch_scale = 16 if all(s[1] % 16 == 0 and s[0] == T * s[1] for s in (qs, ks, qls, kls)) else 1
    _fused_aux_v2_fwd_kernel[grid](
        q, k, q if log_input else q_lin, k if log_input else k_lin_g, linear_logits_arg, logf_cumsum,
        router_logits, idx,
        kl_row, lse_att, lse_lin, lse_mix, sq, linear_sum,
        qs[0] // qk_batch_scale, *qs[1:],
        ks[0] // qk_batch_scale, *ks[1:],
        qls[0] // qk_batch_scale, *qls[1:],
        kls[0] // qk_batch_scale, *kls[1:],
        *linear_logits_stride,
        *logf_cumsum.stride(),
        *router_logits.stride(), *idx.stride(),
        *kl_row.stride(),
        T, Hkv, Qn,
        math.sqrt(D), float(linear_scale),
        logit_threshold(router_threshold),
        LOG_INPUT=log_input,
        KV_DECAY=logf_cumsum.shape[-1] == Hkv,
        QB=QB, G=G,
        D=D, DBLK=DBLK, DL=Dl, DLBLK=DLBLK, TB=tb,
        ROW_TILE=row_tile, BUDGET_PARTIALS=budget_partials, QK_BATCH_SCALE=qk_batch_scale,
        # Keep normalization/mixture updates separately rounded. Contraction
        # with accurate log-sigmoid can exceed the scalar KL error budget.
        enable_fp_fusion=False, num_warps=num_warps, num_stages=num_stages,
    )
    return kl_row, lse_att, lse_lin, lse_mix, sq, linear_sum


@triton.jit(do_not_specialize=["T", "N", "sz_b"])
def _fused_aux_group_finalize(
    DPS, DRS, RZ, GLS,
    sz_b, sz_t, sz_h,
    T, HKV: tl.constexpr, N,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = x < N
    # Start from group zero, rather than adding to zero, and retain the
    # original left-to-right FP32 accumulation through the budget subtraction.
    psum = tl.load(DPS + x, mask, 0.0)
    for group in range(1, G):
        psum = psum + tl.load(DPS + group.to(tl.int64) * N + x, mask, 0.0)
    batch = x // (T * HKV)
    time = (x // HKV) % T
    head = x % HKV
    budget = tl.load(GLS + batch, mask, 0.0)
    z = tl.load(RZ + batch * sz_b + time * sz_t + head * sz_h, mask, 0.0).to(tl.float32)
    log_ps, log_pl = logsigmoid_triton(z, return_pair=True)
    ps = tl.exp(log_ps)
    pl = tl.exp(log_pl)
    out = psum - budget * ps * pl
    tl.store(DRS + x, out, mask)


def _launch_fused_aux_v2_bwd(
    q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx,
    lse_att, lse_lin, lse_mix, sq, grad_kl, grad_linear_sum, linear_scale,
    linear_logits=None, input_grads=True, router_grad_dtype=None,
):
    B, T, Qn, Hkv, G, D, Dl, QB, DBLK, DLBLK = _common_meta_v2(
        q, q_lin, k, router_logits, logf_cumsum, idx
    )
    Hq = Hkv * G
    dev = q.device
    f32 = torch.float32
    # Full-shape scatter targets must start zeroed (only sampled rows are hit).
    dq = torch.zeros((B, T, Hq, D) if input_grads else (0, 0, 0, 0), device=dev, dtype=f32)
    log_input = linear_logits is not None
    if log_input:
        dql = dkl = None
        dlinear_logits = torch.empty_like(linear_logits, dtype=f32) if input_grads else torch.empty((0,)*5, device=dev, dtype=f32)
        linear_logits_arg = linear_logits
        linear_logits_stride = linear_logits.stride()
    else:
        dql = torch.zeros((B, T, Hq, Dl) if input_grads else (0, 0, 0, 0), device=dev, dtype=f32)
        dkl = torch.empty((B, T, Hkv, G, Dl) if input_grads else (0, 0, 0, 0, 0), device=dev, dtype=f32)
        dlinear_logits = torch.empty((1, 1, 1, 1, 1), device=dev, dtype=f32)
        linear_logits_arg = q
        linear_logits_stride = (0,) * 5
    dk = torch.empty((B, T, Hkv, D) if input_grads else (0, 0, 0, 0), device=dev, dtype=f32)
    df = torch.empty((B, T, Hq) if input_grads else (0, 0, 0), device=dev, dtype=f32)
    drs = torch.empty((B, T, Hkv), device=dev, dtype=router_grad_dtype or f32)
    if G == 1:
        # Unused by the single-group specialization; valid placeholders avoid
        # allocating reduction scratch that cannot be touched.
        dps_partial = drs
    else:
        dps_partial = torch.empty_like(drs, dtype=f32) if input_grads else torch.empty((G, B, T, Hkv), device=dev, dtype=f32)
    rowsum = torch.empty((B, Qn, Hkv, G) if input_grads else (0, 0, 0, 0), device=dev, dtype=f32)
    grad_kl = grad_kl.to(torch.float32)
    # Per-sample [B] incoming budget grad; kernel indexes gls[b].
    gls = grad_linear_sum.to(torch.float32).contiguous()
    tb, num_stages = _V2_BWD_CFG.get(q.dtype, _V2_BWD_CFG[None])
    # Router-only groups write independent partials in one launch, then merge
    # in the original order. Full-input gradients keep the existing schedule:
    # parallel dK partials change dot accumulation, and grouping full VJPs in
    # one program regresses long-sequence complete-operation latency.
    grid = (B * Hkv if input_grads else B * Hkv * G,
            1 if input_grads else host_cdiv(T, tb))
    for group in range(G if input_grads else 1):
        _fused_aux_v2_bwd_kernel[grid](
            q, k, q if log_input else q_lin, k if log_input else k_lin_g, linear_logits_arg, logf_cumsum,
            router_logits, idx,
            lse_att, lse_lin, lse_mix, sq, grad_kl, gls,
            dq, dk, dql, dkl, dlinear_logits, df, drs,
            dps_partial, rowsum,
            *q.stride(), *k.stride(),
            *((0,) * 4 if log_input else q_lin.stride()),
            *((0,) * 5 if log_input else k_lin_g.stride()),
            *linear_logits_stride,
            *logf_cumsum.stride(),
            *router_logits.stride(), *idx.stride(),
            *lse_att.stride(), *grad_kl.stride(),
            *dq.stride(), *dk.stride(),
            *((0,) * 4 if log_input else dql.stride()),
            *((0,) * 5 if log_input else dkl.stride()),
            *dlinear_logits.stride(),
            *df.stride(), *drs.stride(),
            T, Hkv, Qn,
            math.sqrt(D), float(linear_scale),
            DTYPE=_TL_DTYPE[q.dtype],
            LOG_INPUT=log_input,
            KV_DECAY=logf_cumsum.shape[-1] == Hkv,
            INPUT_GRADS=input_grads,
            QB=QB, G=G, GROUP_IDX=group, DRS_NUM=0 if input_grads else B*T*Hkv,
            D=D, DBLK=DBLK, DL=Dl, DLBLK=DLBLK, TB=tb,
            num_warps=8, num_stages=num_stages,
        )
    if G != 1 and not input_grads:
        _fused_aux_group_finalize[(host_cdiv(drs.numel(), 256),)](
            dps_partial, drs, router_logits, gls,
            *router_logits.stride(), T, Hkv, drs.numel(), G,
            256, num_warps=4,
        )
    if input_grads:
        # Scatter the sampled-query part of d_logf_cumsum after the kernel.
        flat = df.view(B * T, Hq)
        rowsum_hq = rowsum.view(B, Qn, Hq)
        bvec = torch.arange(B, device=dev)
        for qi in range(Qn):
            flat.index_add_(0, bvec * T + idx[:, qi], rowsum_hq[:, qi])
        if logf_cumsum.shape[-1] == Hkv and G != 1:
            # Preserve the original per-query accumulation order, then sum the
            # shared decay adjoints exactly as repeat_interleave backward did.
            df = df.view(B, T, Hkv, G).sum(-1)
    return dq, dk, dql, dkl, dlinear_logits, df, drs


# ---------------------------------------------------------------------------
# v2 torch.library custom ops
# ---------------------------------------------------------------------------


@torch.library.custom_op("ark::fused_aux_v2_fwd", mutates_args=())
def _fused_aux_v2_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    q_lin: torch.Tensor,
    k_lin_g: torch.Tensor,
    logf_cumsum: torch.Tensor,
    router_logits: torch.Tensor,
    idx: torch.Tensor,
    linear_scale: float,
    router_threshold: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_fused_aux_v2_fwd(
        q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx,
        linear_scale, router_threshold,
    )


@_fused_aux_v2_fwd_op.register_fake
def _fused_aux_v2_fwd_fake(
    q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx,
    linear_scale, router_threshold,
):
    B, _, Hq, _ = q.shape
    Hkv = k.shape[2]
    G = Hq // Hkv
    Qn = idx.shape[1]
    stats = tuple(
        q.new_empty((B, Qn, Hkv, G), dtype=torch.float32) for _ in range(5)
    )
    return stats + (q.new_empty((B,), dtype=torch.float32),)


@torch.library.custom_op("ark::fused_aux_v2_bwd", mutates_args=())
def _fused_aux_v2_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    q_lin: torch.Tensor,
    k_lin_g: torch.Tensor,
    logf_cumsum: torch.Tensor,
    router_logits: torch.Tensor,
    idx: torch.Tensor,
    lse_att: torch.Tensor,
    lse_lin: torch.Tensor,
    lse_mix: torch.Tensor,
    sq: torch.Tensor,
    grad_kl: torch.Tensor,
    grad_linear_sum: torch.Tensor,
    linear_scale: float,
    input_grads: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dq, dk, dql, dkl, _, df, drs = _launch_fused_aux_v2_bwd(
        q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx,
        lse_att, lse_lin, lse_mix, sq, grad_kl, grad_linear_sum, linear_scale,
        input_grads=input_grads,
    )
    return dq, dk, dql, dkl, df, drs


@_fused_aux_v2_bwd_op.register_fake
def _fused_aux_v2_bwd_fake(
    q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx,
    lse_att, lse_lin, lse_mix, sq, grad_kl, grad_linear_sum, linear_scale,
    input_grads=True,
):
    B, T, Hq, D = q.shape
    Hkv = k.shape[2]
    G = Hq // Hkv
    Dl = q_lin.shape[-1]
    f32 = torch.float32
    result = (
        q.new_empty((B, T, Hq, D), dtype=f32),
        q.new_empty((B, T, Hkv, D), dtype=f32),
        q.new_empty((B, T, Hq, Dl), dtype=f32),
        q.new_empty((B, T, Hkv, G, Dl), dtype=f32),
        logf_cumsum.new_empty(logf_cumsum.shape, dtype=f32),
        q.new_empty((B, T, Hkv), dtype=f32),
    )

    return tuple(t if input_grads or i == 5 else t.new_empty((0,)*t.ndim) for i, t in enumerate(result))


def _fused_aux_v2_setup_context(ctx, inputs, output):
    (
        q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx,
        linear_scale, _,
    ) = inputs
    _, lse_att, lse_lin, lse_mix, sq, _ = output
    ctx.save_for_backward(
        q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx,
        lse_att, lse_lin, lse_mix, sq,
    )
    ctx.linear_scale = linear_scale
    ctx.mark_non_differentiable(lse_att, lse_lin, lse_mix, sq)
    ctx.set_materialize_grads(False)


def _fused_aux_v2_backward(
    ctx, grad_kl, grad_lse_att, grad_lse_lin, grad_lse_mix, grad_sq, grad_linear_sum,
):
    if grad_kl is None and grad_linear_sum is None:
        return (None,) * 9
    (
        q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx,
        lse_att, lse_lin, lse_mix, sq,
    ) = ctx.saved_tensors
    B = router_logits.shape[0]
    if grad_kl is None:
        probability_product = torch.exp(
            F.logsigmoid(router_logits.float())
            + F.logsigmoid(-router_logits.float())
        )
        drz = (
            grad_linear_sum.to(torch.float32)
            .neg()
            .view(B, 1, 1)
            * probability_product
        ).to(router_logits.dtype)
        return (
            None, None, None, None, None, drz, None, None, None
        )
    input_grads = any(ctx.needs_input_grad[:5])
    gls = grad_linear_sum
    if gls is None:
        gls = torch.zeros((B,), device=grad_kl.device, dtype=torch.float32)
    dq, dk, dql, dkl, df, drs = torch.ops.ark.fused_aux_v2_bwd(
        q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx,
        lse_att, lse_lin, lse_mix, sq, grad_kl, gls, ctx.linear_scale,
        input_grads,
    )
    router_logit_grad = drs.to(router_logits.dtype)
    return (
        dq.to(q.dtype) if input_grads else None,
        dk.to(k.dtype) if input_grads else None,
        dql.to(q_lin.dtype) if input_grads else None,
        dkl.to(k_lin_g.dtype) if input_grads else None,
        df.to(logf_cumsum.dtype) if input_grads else None,
        router_logit_grad,
        None,  # idx
        None,  # linear_scale
        None,  # router_threshold
    )


torch.library.register_autograd(
    "ark::fused_aux_v2_fwd", _fused_aux_v2_backward, setup_context=_fused_aux_v2_setup_context
)


# ---------------------------------------------------------------------------
# v2 stable log-feature custom ops
# ---------------------------------------------------------------------------


@torch.library.custom_op("ark::fused_aux_log_v2_fwd", mutates_args=())
def _fused_aux_log_v2_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    linear_logits: torch.Tensor,
    logf_cumsum: torch.Tensor,
    router_logits: torch.Tensor,
    idx: torch.Tensor,
    linear_scale: float,
    router_threshold: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # The log-input kernel does not access the raw linear operands.
    return _launch_fused_aux_v2_fwd(
        q,
        k,
        None,
        None,
        logf_cumsum,
        router_logits,
        idx,
        linear_scale,
        router_threshold,
        linear_logits=linear_logits,
    )


@_fused_aux_log_v2_fwd_op.register_fake
def _fused_aux_log_v2_fwd_fake(
    q, k, linear_logits, logf_cumsum, router_logits, idx,
    linear_scale, router_threshold,
):
    B, _, _, _ = q.shape
    Hkv = k.shape[2]
    G = q.shape[2] // Hkv
    Qn = idx.shape[1]
    stats = tuple(
        q.new_empty((B, Qn, Hkv, G), dtype=torch.float32) for _ in range(5)
    )
    return stats + (q.new_empty((B,), dtype=torch.float32),)


def _fused_aux_log_v2_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    linear_logits: torch.Tensor,
    logf_cumsum: torch.Tensor,
    router_logits: torch.Tensor,
    idx: torch.Tensor,
    lse_att: torch.Tensor,
    lse_lin: torch.Tensor,
    lse_mix: torch.Tensor,
    sq: torch.Tensor,
    grad_kl: torch.Tensor,
    grad_linear_sum: torch.Tensor,
    linear_scale: float,
    input_grads: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dq, dk, _, _, dlinear_logits, df, drs = _launch_fused_aux_v2_bwd(
        q,
        k,
        None,
        None,
        logf_cumsum,
        router_logits,
        idx,
        lse_att,
        lse_lin,
        lse_mix,
        sq,
        grad_kl,
        grad_linear_sum,
        linear_scale,
        linear_logits=linear_logits,
        input_grads=input_grads,
        router_grad_dtype=router_logits.dtype,
    )
    return dq, dk, dlinear_logits, df, drs


torch.library.define(
    "ark::fused_aux_log_v2_bwd", torch.library.infer_schema(_fused_aux_log_v2_bwd_op, mutates_args=()),
    tags=(torch.Tag.pt2_compliant_tag,),
)
torch.library.impl("ark::fused_aux_log_v2_bwd", "default", _fused_aux_log_v2_bwd_op)


@torch.library.register_fake("ark::fused_aux_log_v2_bwd")
def _fused_aux_log_v2_bwd_fake(
    q,
    k,
    linear_logits,
    logf_cumsum,
    router_logits,
    idx,
    lse_att,
    lse_lin,
    lse_mix,
    sq,
    grad_kl,
    grad_linear_sum,
    linear_scale,
    input_grads=True,
):
    f32 = torch.float32
    result = (
        q.new_empty(q.shape, dtype=f32),
        k.new_empty(k.shape, dtype=f32),
        linear_logits.new_empty(linear_logits.shape, dtype=f32),
        logf_cumsum.new_empty(logf_cumsum.shape, dtype=f32),
        router_logits.new_empty(router_logits.shape),
    )

    return tuple(t if input_grads or i == 4 else t.new_empty((0,)*t.ndim) for i, t in enumerate(result))


def _fused_aux_log_v2_setup_context(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    (
        q,
        k,
        linear_logits,
        logf_cumsum,
        router_logits,
        idx,
        linear_scale,
        _,
    ) = inputs
    _, lse_att, lse_lin, lse_mix, sq, _ = output
    ctx.save_for_backward(
        q,
        k,
        linear_logits,
        logf_cumsum,
        router_logits,
        idx,
        lse_att,
        lse_lin,
        lse_mix,
        sq,
    )
    ctx.kl_shape = tuple(output[0].shape)
    ctx.linear_scale = linear_scale
    ctx.mark_non_differentiable(lse_att, lse_lin, lse_mix, sq)
    ctx.set_materialize_grads(False)


def _fused_aux_log_v2_backward(
    ctx, grad_kl, grad_lse_att, grad_lse_lin, grad_lse_mix, grad_sq, grad_linear_sum,
):
    if grad_kl is None and grad_linear_sum is None:
        return (None,) * 8
    (
        q,
        k,
        linear_logits,
        logf_cumsum,
        router_logits,
        idx,
        lse_att,
        lse_lin,
        lse_mix,
        sq,
    ) = ctx.saved_tensors
    B = router_logits.shape[0]
    if grad_kl is None:
        # Reuse the same router VJP arithmetic as the joint-output backward.
        # Only materialize this consumed cotangent, never saved-output metadata.
        grad_kl = torch.zeros(ctx.kl_shape, device=q.device, dtype=torch.float32)
    input_grads = any(ctx.needs_input_grad[:4])
    gls = grad_linear_sum
    if gls is None:
        gls = torch.zeros((B,), device=grad_kl.device, dtype=torch.float32)
    dq, dk, dlinear_logits, df, drs = torch.ops.ark.fused_aux_log_v2_bwd(
        q,
        k,
        linear_logits,
        logf_cumsum,
        router_logits,
        idx,
        lse_att,
        lse_lin,
        lse_mix,
        sq,
        grad_kl,
        gls,
        ctx.linear_scale,
        input_grads,
    )
    router_logit_grad = drs.to(router_logits.dtype)
    return (
        dq.to(q.dtype) if input_grads else None,
        dk.to(k.dtype) if input_grads else None,
        dlinear_logits.to(linear_logits.dtype) if input_grads else None,
        df.to(logf_cumsum.dtype) if input_grads else None,
        router_logit_grad,
        None,
        None,
        None,
    )


torch.library.register_autograd(
    "ark::fused_aux_log_v2_fwd",
    _fused_aux_log_v2_backward,
    setup_context=_fused_aux_log_v2_setup_context,
)


# ---------------------------------------------------------------------------
# v2 public entry point
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["TOKENS"])
def _alignment_finalize_kernel(X, PARTIALS, MEAN, SUM, COUNT,
                               N: tl.constexpr, B: tl.constexpr,
                               H: tl.constexpr, TOKENS,
                               BLOCK: tl.constexpr, HB: tl.constexpr):
    batch = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, HB)
    count = tl.sum(tl.load(PARTIALS + batch * H + h, (batch < B) & (h < H), 0))
    tl.store(SUM + batch, count, batch < B)
    tl.store(COUNT + batch, TOKENS, batch < B)
    if batch == 0:
        x = tl.arange(0, BLOCK).to(tl.int64)
        total = tl.full((BLOCK,), 0, tl.float32)
        for start in range(tl.cdiv(N, BLOCK)):
            i = start * BLOCK + x
            total += tl.load(X + i, i < N, 0).to(tl.float32)
        tl.store(MEAN, tl.div_rn(tl.sum(total, 0), N))


def _finalize_alignment(outputs, q, k):
    rows, *stats, partials = outputs
    batch, tokens = q.shape[:2]
    heads = k.shape[2]
    mean = rows.new_empty(())
    sums = rows.new_empty((batch,))
    counts = rows.new_empty((batch,))
    _alignment_finalize_kernel[(max(1, batch),)](
        rows, partials, mean, sums, counts, rows.numel(), batch, heads,
        tokens * heads, BLOCK=min(1024, host_next_power_of_2(max(1, rows.numel()))),
        HB=host_next_power_of_2(heads),
    )
    return mean, *stats, sums, counts


@torch.library.custom_op("ark::fused_aux_v2_aggregate", mutates_args=())
def _fused_aux_v2_aggregate(q: torch.Tensor,
    k: torch.Tensor,
    q_lin: torch.Tensor,
    k_lin_g: torch.Tensor,
    logf_cumsum: torch.Tensor,
    router_logits: torch.Tensor,
    idx: torch.Tensor,
    linear_scale: float,
    router_threshold: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    outputs = _launch_fused_aux_v2_fwd(
        q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx, linear_scale, router_threshold,
        budget_partials=True,
    )
    return _finalize_alignment(outputs, q, k)


@_fused_aux_v2_aggregate.register_fake
def _fused_aux_v2_aggregate_fake(q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx, linear_scale, router_threshold):
    outputs = _fused_aux_v2_fwd_fake(q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx, linear_scale, router_threshold)
    return (q.new_empty((), dtype=torch.float32), *outputs[1:],
            q.new_empty((q.shape[0],), dtype=torch.float32))


def _fused_aux_v2_aggregate_setup(ctx, inputs, output):
    _fused_aux_v2_setup_context(ctx, inputs, output[:6])
    q, k = inputs[:2]
    idx = inputs[6]
    ctx.mean_shape = (q.shape[0], idx.shape[1], k.shape[2], q.shape[2] // k.shape[2])
    ctx.kl_shape = ctx.mean_shape
    ctx.mean_numel = math.prod(ctx.mean_shape)
    # Retain the original zero-cotangent behavior for partial-output backward.
    ctx.mark_non_differentiable(*output[1:5], output[6])


def _fused_aux_v2_aggregate_backward(ctx, grad, ga, gl, gm, gs, gb, gc):
    rows = None if grad is None else (grad / ctx.mean_numel).expand(ctx.mean_shape)
    return _fused_aux_v2_backward(ctx, rows, None, None, None, None, gb)


torch.library.register_autograd("ark::fused_aux_v2_aggregate",
    _fused_aux_v2_aggregate_backward, setup_context=_fused_aux_v2_aggregate_setup)


def _fused_aux_log_v2_aggregate(q: torch.Tensor,
    k: torch.Tensor,
    linear_logits: torch.Tensor,
    logf_cumsum: torch.Tensor,
    router_logits: torch.Tensor,
    idx: torch.Tensor,
    linear_scale: float,
    router_threshold: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    outputs = _launch_fused_aux_v2_fwd(
        q, k, None, None, logf_cumsum, router_logits, idx, linear_scale, router_threshold,
        linear_logits=linear_logits,
        budget_partials=True,
    )
    return _finalize_alignment(outputs, q, k)


torch.library.define(
    "ark::fused_aux_log_v2_aggregate", torch.library.infer_schema(_fused_aux_log_v2_aggregate, mutates_args=()),
    tags=(torch.Tag.pt2_compliant_tag,),
)
torch.library.impl("ark::fused_aux_log_v2_aggregate", "default", _fused_aux_log_v2_aggregate)


@torch.library.register_fake("ark::fused_aux_log_v2_aggregate")
def _fused_aux_log_v2_aggregate_fake(q, k, linear_logits, logf_cumsum, router_logits, idx, linear_scale, router_threshold):
    outputs = _fused_aux_log_v2_fwd_fake(q, k, linear_logits, logf_cumsum, router_logits, idx, linear_scale, router_threshold)
    return (q.new_empty((), dtype=torch.float32), *outputs[1:],
            q.new_empty((q.shape[0],), dtype=torch.float32))


def _fused_aux_log_v2_aggregate_setup(ctx, inputs, output):
    _fused_aux_log_v2_setup_context(ctx, inputs, output[:6])
    q, k = inputs[:2]
    idx = inputs[5]
    ctx.mean_shape = (q.shape[0], idx.shape[1], k.shape[2], q.shape[2] // k.shape[2])
    ctx.kl_shape = ctx.mean_shape
    ctx.mean_numel = math.prod(ctx.mean_shape)
    # Retain the original zero-cotangent behavior for partial-output backward.
    ctx.mark_non_differentiable(*output[1:5], output[6])


def _fused_aux_log_v2_aggregate_backward(ctx, grad, ga, gl, gm, gs, gb, gc):
    rows = None if grad is None else (grad / ctx.mean_numel).expand(ctx.mean_shape)
    return _fused_aux_log_v2_backward(ctx, rows, None, None, None, None, gb)


torch.library.register_autograd("ark::fused_aux_log_v2_aggregate",
    _fused_aux_log_v2_aggregate_backward, setup_context=_fused_aux_log_v2_aggregate_setup)


def materialized_feature_alignment_and_budget(
    q: torch.Tensor,
    k: torch.Tensor,
    q_lin: torch.Tensor,
    k_lin: torch.Tensor,
    logf_cumsum: torch.Tensor,
    idx: torch.Tensor,
    linear_scale: float,
    router_threshold: float,
    *,
    router_logits: torch.Tensor,
    return_token_count: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Fused "mix_vs_quadratic_KL" alignment loss + router budget STE sum.

    Takes the full ungathered query tensors; the kernel gathers sampled rows
    via ``idx``.

    Args:
        q: [B, T, Hq, D] attention queries (full, ungathered).
        k: [B, T, Hkv, D].
        q_lin: [B, T, Hq, D_lin] linear queries (full, ungathered).
        k_lin: [B, T, Hq, D_lin] (HQ-headed), [B, T, Hkv, D_lin] (broadcast
            over G) or pre-grouped [B, T, Hkv, G, D_lin]. Views/expands only;
            grads flow back through the view so both layouts match eager.
        logf_cumsum: [B, T, Hkv] or [B, T, Hq] fp32.
        router_logits: [B, T, Hkv] pre-sigmoid router logits.
        idx: [B, Qn] int64 sampled query positions (non-differentiable).
        linear_scale: scale applied to the linear kernel before the log
            (log_zero_absent semantics: v <= 0 keys carry -inf log-mass).
        router_threshold: hard routing threshold for the budget count.

    With return_token_count=True, also returns per-sample FP32 token counts
    from the same finalization kernel. No count gradient is defined.

    Returns (alignment_loss, linear_sum):
        alignment_loss: scalar, mean of per-row KL over B*Qn*Hkv*G rows.
        linear_sum: fp32 [B], per-sample sum of hard routing decisions
            with a straight-through gradient through 1 - sigmoid(logits).
    """
    B, T, Hq, _ = q.shape
    Dl = q_lin.shape[-1]
    Hkv = k.shape[2]
    G = Hq // Hkv
    if k_lin.dim() == 4:
        if k_lin.shape[2] == Hq:
            k_lin_g = k_lin.reshape(B, T, Hkv, G, Dl)
        elif k_lin.shape[2] == Hkv:
            k_lin_g = k_lin.unsqueeze(3).expand(B, T, Hkv, G, Dl)
        else:
            raise ValueError(
                f"k_lin heads={k_lin.shape[2]} incompatible with Hq={Hq}, Hkv={Hkv}"
            )
    elif k_lin.dim() == 5:
        k_lin_g = k_lin
    else:
        raise ValueError(f"k_lin must be 4D or 5D, got {k_lin.dim()}D")
    op = torch.ops.ark.fused_aux_v2_aggregate if return_token_count else torch.ops.ark.fused_aux_v2_fwd
    outputs = op(
        q, k, q_lin, k_lin_g, logf_cumsum, router_logits, idx, float(linear_scale), float(router_threshold),
    )
    if return_token_count:
        return outputs[0], outputs[5], outputs[6]
    return outputs[0].mean(), outputs[5]


def log_feature_alignment_and_budget_from_preactivations(
    q: torch.Tensor,
    k: torch.Tensor,
    q_lin_preactivation: torch.Tensor,
    k_lin_preactivation: torch.Tensor,
    logf_cumsum: torch.Tensor,
    idx: torch.Tensor,
    linear_scale: float,
    router_threshold: float,
    feature_map: str,
    *,
    router_logits: torch.Tensor,
    return_token_count: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Stable fused aux path for EXP and 1+ELU feature preactivations.

    The existing full-range log-feature kernel owns the feature contraction
    and exact VJP.  Its FP32 log logits feed the same streaming fused v2
    alignment/budget kernel as the raw-feature path, so no unsafe materialized
    EXP features or raw positive-feature dot are introduced.
    """

    from fla.ops.ark.auxiliary.positive_feature_log_dot import (
        log_positive_feature_dot_from_preactivations,
    )

    B, T, Hq, _ = q.shape
    Hkv = k.shape[2]
    if Hq % Hkv != 0:
        raise ValueError(f"Hq={Hq} must be divisible by Hkv={Hkv}")
    G = Hq // Hkv
    Dl = q_lin_preactivation.shape[-1]
    if q_lin_preactivation.shape[:3] != (B, T, Hq):
        raise ValueError(
            "q_lin_preactivation must have shape [B,T,Hq,D_lin], got "
            f"{tuple(q_lin_preactivation.shape)}"
        )
    if k_lin_preactivation.shape[:2] != (B, T):
        raise ValueError(
            "k_lin_preactivation must share B/T with q, got "
            f"{tuple(k_lin_preactivation.shape)}"
        )
    if k_lin_preactivation.shape[-1] != Dl:
        raise ValueError("q/k linear preactivations must share D_lin")

    # One gather avoids batch-index construction and advanced-index layout copies.
    q_selected = q_lin_preactivation.gather(
        1, idx[:, :, None, None].expand(-1, -1, Hq, Dl)
    ).reshape(B, idx.shape[1], Hkv, G, Dl)
    if k_lin_preactivation.shape[2] == Hq:
        k_grouped = k_lin_preactivation.reshape(B, T, Hkv, G, Dl)
    elif k_lin_preactivation.shape[2] == Hkv:
        # Keep one physical KV group.  The stable log-feature VJP performs the
        # cancellation-safe reduction over logical query groups itself.
        k_grouped = k_lin_preactivation.unsqueeze(3)
    else:
        raise ValueError(
            f"k linear heads={k_lin_preactivation.shape[2]} incompatible "
            f"with Hq={Hq}, Hkv={Hkv}"
        )

    linear_logits = log_positive_feature_dot_from_preactivations(
        q_selected,
        k_grouped,
        float(linear_scale),
        feature_map,
    )
    op = torch.ops.ark.fused_aux_log_v2_aggregate if return_token_count else torch.ops.ark.fused_aux_log_v2_fwd
    outputs = op(
        q,
        k,
        linear_logits,
        logf_cumsum,
        router_logits,
        idx,
        float(linear_scale),
        float(router_threshold),
    )
    if return_token_count:
        return outputs[0], outputs[5], outputs[6]
    return outputs[0].mean(), outputs[5]


__all__ = [
    "alignment_budget_kernel_geometry_supported",
    "log_feature_alignment_and_budget_from_preactivations",
    "materialized_feature_alignment_and_budget",
]
