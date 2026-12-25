########################################################
# Triton interpreter support
########################################################
import os
from functools import lru_cache
from typing import NamedTuple, Optional, Tuple

import torch
from packaging import version
from fla.ops.utils.cumsum import sequence_cumsum
import triton
import triton.language as tl
from triton.language.extra import libdevice

from fla.ops.utils.dot import dot_fp32_fp32
from fla.debug_utils import assert_finite
from fla.ops.utils.op import compensated_add, exp2, log2
from fla.utils import host_cdiv, host_next_power_of_2
from fla.ops.utils.dot import dot_n, dot_residual

from fla.debug_utils import debug_enabled

from .pack_kv import compress_kv
from .screening_bounds import (
    BACKWARD_LOG_GAP, BACKWARD_SCORE_FACTOR, MAX_ABS_COMPONENT,
    MAX_ABS_COTANGENT, MAX_ABS_LOG_SCORE,
)

USE_TRITON_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"

_PACKED_ATTN_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _validate_packed_attention_qkv_dtypes(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> None:
    """Validate the dtype/device contract shared by public and custom-op paths."""
    if not (Q.dtype == K.dtype == V.dtype):
        raise TypeError(
            "Q, K, and V must have the same dtype; "
            f"got Q={Q.dtype}, K={K.dtype}, V={V.dtype}"
        )
    if Q.dtype not in _PACKED_ATTN_DTYPES:
        raise TypeError(
            "Q, K, and V must use torch.bfloat16, torch.float16, or "
            f"torch.float32; got {Q.dtype}"
        )
    if not (Q.device == K.device == V.device):
        raise ValueError(
            "Q, K, and V must be on the same device; "
            f"got Q={Q.device}, K={K.device}, V={V.device}"
        )


def _packed_attention_output_dtype(input_dtype):
    return torch.bfloat16 if input_dtype == torch.bfloat16 else torch.float32


def _apply_packed_causal_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    q_pos_start: torch.Tensor | None,
    logf_cumsum: torch.Tensor | None,
    scaling: float,
    key_idx: torch.Tensor,
    *,
    n_valid: torch.Tensor | None,
    causal_counts: torch.Tensor | None = None,
    packed_log_cum: torch.Tensor | None = None,
):
    # torch.library custom ops are opaque to Dynamo
    # nodes (it traces neither forward nor backward), so Inductor cannot
    # re-codegen the Triton kernels with its own launch constants — the exact
    # mechanism behind the historical "_bwd_kernel_dq diverges" bug. The op
    # body executes the same eager-built kernel binary in eager and compiled
    # runs.
    #
    # 2026-07-18 (follow-up): compiler-owned binaries may also infer different
    # scalar types; the explicit FP32 materialization below fixes that case.
    if q_pos_start is None:
        q_pos_start_t = torch.zeros(Q.shape[0], device=Q.device, dtype=torch.int32)
    else:
        q_pos_start_t = q_pos_start.to(device=Q.device, dtype=torch.int32)
    # Decide outside the custom op: its implementation runs with grad disabled
    # even when the caller needs autograd. eval() alone must still save state.
    needs_backward = torch.is_grad_enabled() and any(
        x is not None and x.requires_grad for x in (Q, K, V, logf_cumsum)
    )
    if not needs_backward:
        if torch.compiler.is_compiling():
            return torch.ops.ark.packed_attn_inference(
                Q, K, V, key_idx, q_pos_start_t, logf_cumsum, n_valid,
                float(scaling), causal_counts, packed_log_cum,
            )
        return _launch_packed_attention_forward(
            Q, K, V, key_idx, q_pos_start_t, float(scaling),
            n_valid=n_valid, logf_cumsum=logf_cumsum,
            causal_counts=causal_counts, packed_log_cum=packed_log_cum,
        )
    return torch.ops.ark.packed_attn_fwd(
        Q, K, V, key_idx, q_pos_start_t, logf_cumsum, n_valid,
        float(scaling), causal_counts, packed_log_cum, True,
    )[:2]


def _can_recompute_packed_mean(q, k, v, log_cum, *metadata):
    if log_cum is not None:
        batch, queries, heads, dim = q.shape
        # Replay offsets the saved-state traffic on large multi-batch
        # prompts. Smaller arenas favor retaining the FP32 working mean.
        padded_queries = host_cdiv(queries, 128) * 128
        saved_mean_bytes = batch * padded_queries * heads * dim * 4
        return (
            not USE_TRITON_INTERPRET and q.device.type == "cuda"
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and dim == v.shape[-1] == 64
            and batch >= 2 and queries >= 48 * 1024 and saved_mean_bytes >= 512 * 1024**2
            and 129 <= k.shape[1] <= 320
            and _packed_attention_device_profile(q.device) == "H100"
            and all(t is None or (t.is_contiguous() and t.numel() <= 2**30)
                    for t in (q, k, v, log_cum, *metadata))
        )
    # Recompute only on the standalone backward with direct dQ ownership.
    if (USE_TRITON_INTERPRET or log_cum is not None or q.dtype != torch.bfloat16
            or q.device.type != "cuda" or q.shape[-1] != 64 or v.shape[-1] != 64):
        return False
    batch, queries, heads, _ = q.shape
    capacity = k.shape[1]
    return (
        queries >= 32768 and 32 <= capacity <= 128 and q.is_contiguous()
        and batch * host_cdiv(queries, 128) * 128 * heads * 64 * 4 < 2**31
        and 7 * (k.numel() + v.numel() + batch * heads * capacity + 15) * 4 < 2**31
        and _packed_attention_device_profile(q.device) == "H100"
        and _hopper_backward() is not None
    )


@torch.library.custom_op("ark::packed_attn_fwd", mutates_args=())
def _packed_attn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_idx: torch.Tensor,
    q_pos_start: torch.Tensor,
    logf_cumsum: Optional[torch.Tensor],
    n_valid: Optional[torch.Tensor],
    scaling: float,
    causal_counts: Optional[torch.Tensor] = None,
    packed_log_cum: Optional[torch.Tensor] = None,
    allow_remat: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    remat_mean = allow_remat and _can_recompute_packed_mean(
        q, k, v, logf_cumsum, q_pos_start, n_valid, causal_counts, packed_log_cum,
    )
    return forward_for_backward(
        q, k, v, key_idx, q_pos_start, logf_cumsum, n_valid,
        scaling, causal_counts, packed_log_cum, remat_mean=remat_mean,
    )


def forward_for_backward(
    q, k, v, key_idx, q_pos_start, logf_cumsum, n_valid,
    scaling, causal_counts=None, packed_log_cum=None, *, remat_mean=False,
):
    """Compute packed output and save normalization for an owning autograd operation."""
    return _launch_packed_attention_forward(
        q, k, v, key_idx, q_pos_start, scaling,
        n_valid=n_valid,
        logf_cumsum=logf_cumsum,
        causal_counts=causal_counts, packed_log_cum=packed_log_cum,
        save_normalization=True, remat_mean=remat_mean,
    )


@_packed_attn_fwd_op.register_fake
def _packed_attn_fwd_fake(q, k, v, key_idx, q_pos_start, logf_cumsum, n_valid, scaling, causal_counts=None, packed_log_cum=None, allow_remat=False):
    remat_mean = allow_remat and _can_recompute_packed_mean(
        q, k, v, logf_cumsum, q_pos_start, n_valid, causal_counts, packed_log_cum,
    )
    _validate_packed_attention_qkv_dtypes(q, k, v)
    B, T_q, H, _ = q.shape
    D_v = v.shape[-1]
    out = q.new_empty((B, T_q, H, D_v), dtype=_packed_attention_output_dtype(v.dtype))
    log_norm = q.new_empty((B, T_q, H), dtype=torch.float32)
    saved_mean = out.new_empty(out.shape if out.dtype == torch.bfloat16 and not remat_mean else (0,), dtype=torch.float32)
    return out, log_norm, torch.empty_like(log_norm), torch.empty_like(log_norm), saved_mean


@torch.library.custom_op("ark::packed_attn_inference", mutates_args=())
def _packed_attn_inference_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_idx: torch.Tensor,
    q_pos_start: torch.Tensor,
    logf_cumsum: Optional[torch.Tensor],
    n_valid: Optional[torch.Tensor],
    scaling: float,
    causal_counts: Optional[torch.Tensor] = None,
    packed_log_cum: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Same forward kernel, without backward-only normalization allocations/stores.
    return _launch_packed_attention_forward(
        q, k, v, key_idx, q_pos_start, scaling,
        n_valid=n_valid, logf_cumsum=logf_cumsum,
        causal_counts=causal_counts, packed_log_cum=packed_log_cum,
    )


@_packed_attn_inference_op.register_fake
def _packed_attn_inference_fake(
    q, k, v, key_idx, q_pos_start, logf_cumsum, n_valid, scaling,
    causal_counts=None, packed_log_cum=None,
):
    _validate_packed_attention_qkv_dtypes(q, k, v)
    shape = q.shape[:3]
    return (
        q.new_empty((*shape, v.shape[-1]), dtype=_packed_attention_output_dtype(v.dtype)),
        q.new_empty(shape, dtype=torch.float32),
    )


@torch.library.custom_op("ark::packed_attn_bwd", mutates_args=())
def _packed_attn_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_idx: torch.Tensor,
    q_pos_start: torch.Tensor,
    out: torch.Tensor,
    saved_max: torch.Tensor,
    inv_sum: torch.Tensor,
    grad_out: torch.Tensor,
    grad_log_norm: Optional[torch.Tensor],
    logf_cumsum: Optional[torch.Tensor],
    n_valid: Optional[torch.Tensor],
    scaling: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dQ, dK, dV, d_log_cum = _launch_packed_attention_backward(
        q, k, v, key_idx, q_pos_start,
        out, saved_max,
        grad_out, grad_log_norm,
        scaling,
        n_valid=n_valid,
        logf_cumsum=logf_cumsum, inv_sum=inv_sum,
        output_dtypes=(q.dtype, k.dtype, v.dtype),
    )
    if d_log_cum is None:
        d_log_cum = q.new_empty(0, dtype=torch.float32)
    return dQ, dK, dV, d_log_cum


@_packed_attn_bwd_op.register_fake
def _packed_attn_bwd_fake(q, k, v, key_idx, q_pos_start, out, saved_max, inv_sum,
                        grad_out, grad_log_norm, logf_cumsum, n_valid, scaling):
    _validate_packed_attention_qkv_dtypes(q, k, v)
    B, T_q, H, D = q.shape
    _, T_k, H_k, _ = k.shape
    D_v = v.shape[-1]
    dQ = q.new_empty((B, T_q, H, D))
    dK = k.new_empty((B, T_k, H_k, D))
    dV = v.new_empty((B, T_k, H_k, D_v))
    if logf_cumsum is not None:
        d_log_cum = q.new_empty(logf_cumsum.shape, dtype=torch.float32)
    else:
        d_log_cum = q.new_empty(0, dtype=torch.float32)
    return dQ, dK, dV, d_log_cum


def _packed_attn_setup_context(ctx, inputs, output):
    q, k, v, key_idx, q_pos_start, logf_cumsum, n_valid, scaling, *_ = inputs
    # Prepared metadata is derived from key_idx/logf_cumsum. Backward reads
    # those original inputs and returns their gradients directly.
    ctx.input_count = len(inputs)
    out, _, saved_max, inv_sum, saved_mean = output
    ctx.mark_non_differentiable(saved_max, inv_sum, saved_mean)
    ctx.set_materialize_grads(False)
    mean = saved_mean if out.dtype == torch.bfloat16 else out
    ctx.save_for_backward(q, k, v, key_idx, q_pos_start, logf_cumsum, n_valid, mean, saved_max, inv_sum)
    ctx.scaling = scaling


def _packed_attn_backward(ctx, grad_out, grad_log_norm, _grad_saved_max, _grad_inv_sum, _grad_saved_mean):
    if grad_out is None and grad_log_norm is None:
        return (None,) * ctx.input_count
    q, k, v, key_idx, q_pos_start, logf_cumsum, n_valid, out, saved_max, inv_sum = ctx.saved_tensors

    # Backward row preparation masks absent rows without mutating autograd inputs.
    if grad_out is None:
        grad_out = torch.zeros_like(out if out.ndim == 4 else q, dtype=_packed_attention_output_dtype(v.dtype))
    dQ, dK, dV, d_log_cum = torch.ops.ark.packed_attn_bwd(
        q, k, v, key_idx, q_pos_start, out, saved_max, inv_sum,
        grad_out, grad_log_norm, logf_cumsum, n_valid,
        ctx.scaling,
    )
    d_logf_cumsum = d_log_cum if logf_cumsum is not None else None
    # Grad order matches op inputs:
    # (q, k, v, key_idx, q_pos_start, logf_cumsum, n_valid, scaling)
    return (dQ, dK, dV, None, None, d_logf_cumsum, None, None) + (None,) * (ctx.input_count - 8)


torch.library.register_autograd(
    "ark::packed_attn_fwd", _packed_attn_backward, setup_context=_packed_attn_setup_context
)

def _launch_meta(**kwargs):
    # Provide fixed constexprs when running under the interpreter.
    if USE_TRITON_INTERPRET:
        kwargs.setdefault("BLOCK_Q", 64)
        kwargs.setdefault("BLOCK_K", 64)
        kwargs.setdefault("num_warps", 4)
    return kwargs


def _packed_attention_device_name(device: torch.device) -> str:
    if device.type != "cuda":
        raise RuntimeError(f"packed causal attention fixed configs require CUDA, got device={device}")
    return torch.cuda.get_device_name(device).upper()


def _packed_attention_device_profile(device: torch.device) -> str:
    name = _packed_attention_device_name(device)
    # B300 SXM (HGX, x86) and GB300 (Grace-paired) are the same Blackwell Ultra die
    # (sm_103); reuse the GB300-tuned configs for B300. "B300" also matches "GB300".
    if "B300" in name:
        return "GB300"
    if "H100" in name:
        return "H100"
    raise RuntimeError(
        "packed causal attention fixed configs are only defined for GB300/B300 and H100; "
        f"got {name}. Add an explicit config for this GPU before running."
    )


@lru_cache(maxsize=1)
def _hopper_backward():
    # Triton 3.8 provides the Gluon TMA reduction and barrier APIs used here.
    if version.parse(triton.__version__) < version.parse("3.8.0"):
        return None
    try:
        from . import packed_backward_hopper
    except ImportError:
        return None
    return packed_backward_hopper


def _packed_attention_launch_meta(
    *,
    block_q: int,
    block_k: int,
    num_warps: int,
    num_stages: int,
    block_d: int,
    block_dv: int,
):
    return _launch_meta(
        BLOCK_Q=block_q,
        BLOCK_K=block_k,
        BLOCK_D=block_d,
        BLOCK_DV=block_dv,
        num_warps=num_warps,
        num_stages=num_stages,
    )


@lru_cache(maxsize=None)
def _packed_attention_sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _packed_attention_fwd_launch_meta(
    *,
    device: torch.device,
    block_d: int,
    block_dv: int,
    dtype: torch.dtype | None = None,
    query_length: int | None = None,
    batch_heads: int | None = None,
):
    profile = _packed_attention_device_profile(device)
    if dtype == torch.float32:
        # Compensated FP32 contractions hold several operand components live.
        # Single-token decode needs only the minimum 16-query tensor-core tile;
        # a 64-query tile wastes masked products and spills at D128. Keep the
        # key traversal and numerical operations unchanged.
        return _packed_attention_launch_meta(
            block_q=16 if query_length == 1 or max(block_d, block_dv) > 128 else 64,
            block_k=32 if max(block_d, block_dv) > 128 else 64,
            num_warps=4,
            num_stages=2,
            block_d=block_d,
            block_dv=block_dv,
        )
    if profile == "GB300":
        # Best measured GB300 full-model B=16 split-query setting:
        # fwd128x256w8s3_dq128x64w4s3_dkdv64x64w4s3.
        return _packed_attention_launch_meta(
            block_q=128,
            block_k=256,
            num_warps=8,
            num_stages=3,
            block_d=block_d,
            block_dv=block_dv,
        )
    # H100: reuse each 64-key tile across twice as many queries for the
    # measured BF16 64-wide feature tiles. Keep the key-block order unchanged
    # to preserve the online normalization and probability rounding. Wider
    # feature tiles retain 64 queries: 128 queries regressed at D=V=128.
    block_q = 128 if dtype == torch.bfloat16 and block_d == block_dv == 64 else 64
    # Keep the same key-block order and kernel. A 64-query tile avoids
    # masked work on short prompts and adds blocks when 128-query tiles
    # supply at most one block per SM. Larger workloads retain query reuse.
    if (
        block_q == 128
        and query_length is not None
        and batch_heads is not None
        and batch_heads * host_cdiv(query_length, 128) <= _packed_attention_sm_count(device)
    ):
        block_q = 64
    return _packed_attention_launch_meta(
        block_q=block_q,
        block_k=64,
        num_warps=4,
        num_stages=3,
        block_d=block_d,
        block_dv=block_dv,
    )








def _ensure_contiguous(*tensors):
    """Ensure all input tensors are contiguous."""
    # all_contiguous = all(t.is_contiguous() if t is not None else True for t in tensors)
    # if all_contiguous:
    #     return tensors
    # else:
    #     print(f"Non-contiguous tensors")
    return tuple(t.contiguous() if t is not None else None for t in tensors)


def _assert_packed_key_idx(fn_name: str, key_idx: torch.Tensor, n_valid: torch.Tensor | None) -> None:
    if not debug_enabled():
        return

    B, T_k, H_k = key_idx.shape
    valid = key_idx >= 0
    if n_valid is None:
        n_valid_i64 = valid.sum(dim=1, dtype=torch.int64)
    else:
        n_valid_i64 = n_valid.to(device=key_idx.device, dtype=torch.int64)

    slots = torch.arange(T_k, device=key_idx.device, dtype=torch.int64).view(1, T_k, 1)
    prefix = slots < n_valid_i64.view(B, 1, H_k)
    assert torch.equal(valid, prefix), (
        f"{fn_name}: key_idx must be packed per (batch, KV head): valid keys in "
        "key_idx[:, :n_valid] and -1 padding only after n_valid. StaticArkCache.step "
        "and compress_kv maintain this invariant. A '<keys>, -1 padding, <keys>' layout "
        "breaks the block early-exit used by the forward and dQ kernels; compact the KV "
        "slots or pass the correct packed n_valid instead."
    )

    if T_k > 1:
        prev = key_idx[:, :-1].to(torch.int64)
        curr = key_idx[:, 1:].to(torch.int64)
        both_valid = prefix[:, :-1] & prefix[:, 1:]
        assert not (both_valid & (prev > curr)).any(), (
            f"{fn_name}: key_idx valid prefix must be sorted by source position. "
            "The packed attention block early-exit assumes later packed slots cannot contain "
            "smaller key positions."
        )

@triton.jit(do_not_specialize=["T_LOGF", "T_K", "T_Q", "KIB", "stride_dlcb", "stride_dlct"])
def _bwd_forget_gate_scatter_atomic(
    D_LOG_CUM,      # [B, T_LOGF, H]
    KEY_IDX,        # [B, T_K, Hkv]
    SUM_DP_K,       # [BH, T_K]
    BH, HQ, T_LOGF, T_K,
    stride_dlcb, stride_dlct, stride_dlch,
    BLOCK: tl.constexpr,
    G: tl.constexpr,
    KIB = 0, KIT: tl.constexpr = 0, KIH: tl.constexpr = 0,
    N_VALID=None, GRAD_LOG=None, ROW_MAX=None, Q_POS_START=None,
    T_Q = 0, NVB: tl.constexpr = 0, NVH: tl.constexpr = 0,
    QPB: tl.constexpr = 0, QPH: tl.constexpr = 0,
    SHARED_LOG: tl.constexpr = False,
):
    pid_k = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    if pid_bh >= BH:
        return

    b = pid_bh // HQ
    h = pid_bh % HQ

    if SHARED_LOG and T_K != 1:
        if h % G != 0:
            return
        live = tl.load(N_VALID+b*NVB+(h//G)*NVH)
        if live == 1:
            if pid_k == 0:
                shared_key = tl.load(KEY_IDX+b*KIB+(h//G)*KIH).to(tl.int64)
                shared_accumulated = tl.full((),0.,tl.float32)
                shared_accumulated_error = tl.full((),0.,tl.float32)
                if GRAD_LOG is not None:
                    for gh in tl.static_range(G):
                        shared_pos = tl.load(Q_POS_START+b*QPB+(h+gh)*QPH).to(tl.int64)
                        shared_total = tl.full((),0.,tl.float32)
                        shared_error = tl.full((),0.,tl.float32)
                        for shared_start in range(tl.cdiv(T_Q,BLOCK)):
                            shared_q=shared_start*BLOCK+tl.arange(0,BLOCK).to(tl.int64)
                            shared_offset=(b*T_Q+shared_q)*HQ+h+gh
                            shared_maximum=tl.load(ROW_MAX+shared_offset,shared_q<T_Q,-float('inf'))
                            shared_value=tl.load(GRAD_LOG+shared_offset,shared_q<T_Q,0.)
                            shared_value=tl.where((shared_q+shared_pos>shared_key)&(shared_maximum>-float('inf')),shared_value,0.)
                            shared_part,shared_residual=tl.reduce((shared_value,tl.full((BLOCK,),0.,tl.float32)),0,compensated_add)
                            shared_total,shared_error=compensated_add(shared_total,shared_error,shared_part,shared_residual)
                        shared_accumulated, shared_accumulated_error = compensated_add(shared_accumulated,shared_accumulated_error,shared_total,shared_error)
                tl.store(D_LOG_CUM+b*stride_dlcb+shared_key*stride_dlct+(h//G)*stride_dlch,-(shared_accumulated+shared_accumulated_error),(shared_key>=0)&(shared_key<T_LOGF))
            return
        group_j=pid_k*BLOCK+tl.arange(0,BLOCK).to(tl.int64)
        group_gh=tl.arange(0,triton.next_power_of_2(G))
        group_key=tl.load(KEY_IDX+b*KIB+(h//G)*KIH+group_j*KIT,group_j<T_K,-1).to(tl.int64)
        group_parts=tl.load(SUM_DP_K+(b*HQ+h+group_gh[:,None])*T_K+group_j[None,:],(group_gh[:,None]<G)&(group_j[None,:]<T_K),0.)
        group_total=tl.sum(group_parts,0)
        tl.atomic_add(D_LOG_CUM+b*stride_dlcb+group_key*stride_dlct+(h//G)*stride_dlch,-group_total,(group_j<T_K)&(group_key>=0)&(group_key<T_LOGF),sem="relaxed")
        return

    if T_K != 1:
        live = tl.load(N_VALID + b * NVB + (h // G) * NVH)
        if live == 1:
            if pid_k == 0:
                key = tl.load(KEY_IDX + b * KIB + (h // G) * KIH).to(tl.int64)
                pos = tl.load(Q_POS_START + b * QPB + h * QPH).to(tl.int64)
                total = tl.full((), 0.0, tl.float32)
                residual = tl.full((), 0.0, tl.float32)
                if GRAD_LOG is not None:
                    # A live singleton has no normalized-output score gradient.
                    # Reduce its log cotangent here, outside the MMA loop.
                    for start in range(tl.cdiv(T_Q, BLOCK)):
                        q = start * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
                        offset = (b * T_Q + q) * HQ + h
                        row_max = tl.load(ROW_MAX + offset, q < T_Q, -float("inf"))
                        value = tl.load(GRAD_LOG + offset, q < T_Q, 0.0)
                        value = tl.where((q + pos >= key) & (row_max > -float("inf")), value, 0.0)
                        part, error = tl.reduce((value, tl.full((BLOCK,), 0.0, tl.float32)), 0, compensated_add)
                        total, residual = compensated_add(total, residual, part, error)
                ptr = D_LOG_CUM + b * stride_dlcb + key * stride_dlct + h * stride_dlch
                tl.atomic_add(ptr, -(total + residual), (key >= 0) & (key < T_LOGF))
            return

    j = pid_k * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = j < T_K

    base_s = KEY_IDX + b * KIB + (h // G) * KIH
    base_dp = SUM_DP_K  + pid_bh * T_K

    s  = tl.load(base_s + j * KIT,  mask=mask, other=-1).to(tl.int64)
    dp = tl.load(base_dp + j, mask=mask, other=0.0).to(tl.float32)

    valid = mask & (s >= 0) & (s < T_LOGF)
    dlog_ptrs = D_LOG_CUM + b * stride_dlcb + s * stride_dlct + h * stride_dlch
    if T_K == 1:
        # Unique key destination per query head; the diagonal query/key
        # contributions were canceled before reduction.
        error = tl.load(SUM_DP_K + BH * T_K + pid_bh * T_K + j, mask=mask, other=0.0)
        tl.store(dlog_ptrs, -(dp + error), mask=valid)
    else:
        tl.atomic_add(dlog_ptrs, -dp, mask=valid)


# ===========================================================================
# Production kernels. Independent mathematical-reference tests cover
# outputs and gradients. Changes from the original
# path:
#  - loop-break dead-iteration elimination in fwd/dq (bitwise-safe:
#    skipped blocks contributed exactly zero),
#  - dkdv: one program per (k-block, b, h_kv) with in-kernel GQA group
#    accumulation and an analytic first-q-block bound (fp32 addition
#    order changes for dK/dV => allclose-gated).
# ===========================================================================

@triton.jit(do_not_specialize=["TQ", "TK", "TL", "KIB", "LB"])
def _packed_prefill_prepare_metadata(
    KEY_IDX,
    QPOS,
    NV,
    END,
    TQ,
    HQ: tl.constexpr,
    G: tl.constexpr,
    HL: tl.constexpr,
    KIB,
    KIT: tl.constexpr,
    KIH: tl.constexpr,
    QB: tl.constexpr,
    QH: tl.constexpr,
    NB: tl.constexpr,
    NH: tl.constexpr,
    BLOCK: tl.constexpr,
    LOG,
    PACKED,
    TK,
    TL,
    LB,
    LT: tl.constexpr,
    LH: tl.constexpr,
    HAS_LOGF: tl.constexpr,
    COUNT_HEADS: tl.constexpr,
    PREPARE_COUNTS: tl.constexpr = True,
):
    if PREPARE_COUNTS and tl.program_id(0).to(tl.int64) * BLOCK < TQ and (COUNT_HEADS == HQ or tl.program_id(1).to(tl.int64) % G == 0):
        bh = tl.program_id(1).to(tl.int64)
        b = bh // HQ
        h = bh % HQ
        hk = h // G
        q = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        absolute = q + tl.load(QPOS + b * QB + h * QH)
        n = tl.load(NV + b * NB + hk * NH)
        lo = tl.full((BLOCK,), 0, tl.int32)
        hi = tl.full((BLOCK,), 0, tl.int32) + n
        while tl.sum((lo < hi).to(tl.int32), 0) > 0:
            mid = (lo + hi) // 2
            key = tl.load(
                KEY_IDX + b.to(tl.int64) * KIB + mid.to(tl.int64) * KIT + hk * KIH,
                (q < TQ) & (lo < hi),
                other=2147483647,
            )
            right = (lo < hi) & (key <= absolute)
            hi = tl.where((lo < hi) & ~right, mid, hi)
            lo = tl.where(right, mid + 1, lo)
            hi = tl.where(q < TQ, hi, lo)
        tl.store(END + (b.to(tl.int64) * TQ + q) * COUNT_HEADS + (h if COUNT_HEADS == HQ else hk), lo, q < TQ)
    if HAS_LOGF:
        bh = tl.program_id(1).to(tl.int64)
        b = bh // HQ
        h = bh % HQ
        hk = h // G
        if HL == HQ or h % G == 0:
            lh = h if HL == HQ else hk
            k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
            n = tl.load(NV + b * NB + hk * NH)
            pos = tl.load(
                KEY_IDX + b.to(tl.int64) * KIB + k.to(tl.int64) * KIT + hk * KIH,
                k < n,
                other=-1,
            )
            val = tl.load(
                LOG + b.to(tl.int64) * LB + tl.maximum(pos, 0).to(tl.int64) * LT + lh * LH,
                (k < n) & (pos >= 0) & (pos < TL),
                other=0.0,
            )
            tl.store(PACKED + (b.to(tl.int64) * TK + k) * HL + lh, val, k < TK)


@triton.jit(do_not_specialize=["TQ"])
def _packed_single_tile_forward_kernel(
    Q, K, V, N_VALID, ROW_END, OUT, LOG_NORM, TQ, SCALING,
    QB, KB, VB, OB,
    QT: tl.constexpr, QH: tl.constexpr,
    KT: tl.constexpr, KH: tl.constexpr, KD: tl.constexpr,
    VT: tl.constexpr, VH: tl.constexpr, VD: tl.constexpr,
    OT: tl.constexpr, OH: tl.constexpr,
    NB: tl.constexpr, NH: tl.constexpr,
    HEADS: tl.constexpr, GROUP: tl.constexpr, COUNT_HEADS: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr = 64, BLOCK_Q: tl.constexpr = 64,
    Q_POS=None, QUERY_DECAY=None, KEY_DECAY=None,
    TLOG=0, HL: tl.constexpr = 1,
    DQB=0, DQT=0, DQH=0, DKB=0, DKT=0, DKH=0, PB=0, PH=0,
    QUERY_TILES: tl.constexpr = 1,
    KEY_IDX=None, IB=0, IT=0, IH=0,
    ADAPTIVE_WIDTH: tl.constexpr = False,
    ROW_MAX=None, INV_SUM=None,
):
    if ADAPTIVE_WIDTH:
        bh = tl.program_id(0).to(tl.int64)
        batch, head = bh // HEADS, bh % HEADS
        last_row = tl.minimum((tl.program_id(1).to(tl.int64) + 1) * BLOCK_Q, TQ) - 1
        count_head = head // (HEADS // COUNT_HEADS)
        visible = tl.load(ROW_END + (batch * TQ + last_row) * COUNT_HEADS + count_head)
        if visible <= 64:
            _packed_single_tile_forward_tile(
                Q, K, V, N_VALID, ROW_END, OUT, LOG_NORM, TQ, SCALING,
                QB, KB, VB, OB, QT, QH, KT, KH, KD, VT, VH, VD, OT, OH, NB, NH,
                HEADS, GROUP, COUNT_HEADS, 64, BLOCK_D, BLOCK_Q,
                Q_POS, QUERY_DECAY, KEY_DECAY, TLOG, HL, DQB, DQT, DQH, DKB, DKT, DKH, PB, PH,
                QUERY_TILES, KEY_IDX, IB, IT, IH, ROW_MAX, INV_SUM,
            )
            return
    _packed_single_tile_forward_tile(
        Q, K, V, N_VALID, ROW_END, OUT, LOG_NORM, TQ, SCALING,
        QB, KB, VB, OB, QT, QH, KT, KH, KD, VT, VH, VD, OT, OH, NB, NH,
        HEADS, GROUP, COUNT_HEADS, BLOCK_K, BLOCK_D, BLOCK_Q,
        Q_POS, QUERY_DECAY, KEY_DECAY, TLOG, HL, DQB, DQT, DQH, DKB, DKT, DKH, PB, PH,
        QUERY_TILES, KEY_IDX, IB, IT, IH, ROW_MAX, INV_SUM,
    )


@triton.jit
def _packed_single_tile_forward_tile(
    Q, K, V, N_VALID, ROW_END, OUT, LOG_NORM, TQ, SCALING,
    QB, KB, VB, OB,
    QT: tl.constexpr, QH: tl.constexpr,
    KT: tl.constexpr, KH: tl.constexpr, KD: tl.constexpr,
    VT: tl.constexpr, VH: tl.constexpr, VD: tl.constexpr,
    OT: tl.constexpr, OH: tl.constexpr,
    NB: tl.constexpr, NH: tl.constexpr,
    HEADS: tl.constexpr, GROUP: tl.constexpr, COUNT_HEADS: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr = 64, BLOCK_Q: tl.constexpr = 64,
    Q_POS=None, QUERY_DECAY=None, KEY_DECAY=None,
    TLOG=0, HL: tl.constexpr = 1,
    DQB=0, DQT=0, DQH=0, DKB=0, DKT=0, DKH=0, PB=0, PH=0,
    QUERY_TILES: tl.constexpr = 1,
    KEY_IDX=None, IB=0, IT=0, IH=0,
    ROW_MAX=None, INV_SUM=None,
):
    bh = tl.program_id(0).to(tl.int64)
    batch = bh // HEADS
    head = bh % HEADS
    kv_head = head // GROUP
    keys = tl.arange(0, BLOCK_K)
    features = tl.arange(0, BLOCK_D)
    count = tl.load(N_VALID + batch * NB + kv_head * NH)
    k_ptr = K + batch * KB + kv_head * KH + keys[:, None] * KT + features[None, :] * KD
    v_base = V + batch * VB + kv_head * VH
    v_ptr = v_base + keys[:, None] * VT + features[None, :] * VD
    k = tl.load(k_ptr, (keys < count)[:, None], 0)
    v = tl.load(v_ptr, (keys < count)[:, None], 0)
    first_value = tl.load(v_base + features * VD, count > 0, 0).to(tl.float32)
    if QUERY_DECAY is not None:
        decay_head = kv_head if HL == HEADS // GROUP else head
        position = tl.load(Q_POS + batch * PB + head * PH).to(tl.int64)
        if KEY_IDX is None:
            k_decay = tl.load(KEY_DECAY + batch * DKB + keys * DKT + decay_head * DKH, keys < count, 0.)
        else:
            index_ptr = KEY_IDX + batch * IB + kv_head * IH
            key_positions = tl.load(index_ptr + keys * IT, keys < count, -1)
            first_position = tl.load(index_ptr, count > 0, 0)
            second_position = tl.load(index_ptr + IT, count > 1, 0)
            k_decay = tl.load(
                QUERY_DECAY + batch * DQB + tl.maximum(key_positions, 0).to(tl.int64) * DQT + decay_head * DQH,
                (keys < count) & (key_positions >= 0) & (key_positions < TLOG), 0.,
            )
    for tile in range(QUERY_TILES):
        query_tile = tl.program_id(1).to(tl.int64) * QUERY_TILES + tile
        rows = query_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
        live = rows < TQ
        if KEY_IDX is None:
            end_ptr = ROW_END + (batch * TQ + rows) * COUNT_HEADS + head // (HEADS // COUNT_HEADS)
            end = tl.load(end_ptr, live, 0)
            visible = keys[None, :] < end[:, None]
            singleton = end == 1
        else:
            query_positions = rows + position
            if KEY_IDX.dtype.element_ty == tl.int32:
                # Saturating above INT32_MAX preserves ordering for every int32 key.
                # Queries below INT32_MIN cannot see an int32 key.
                comparison = tl.minimum(query_positions, 2147483647).to(tl.int32)
                in_range = query_positions >= -2147483648
            else:
                comparison = query_positions
                in_range = tl.full((BLOCK_Q,), True, tl.int1)
            visible = (keys[None, :] < count) & (key_positions[None, :] <= comparison[:, None]) & in_range[:, None]
            singleton = (count > 0) & (first_position <= comparison) & ((count == 1) | (second_position > comparison)) & in_range
        q_ptr = Q + batch * QB + head * QH + rows[:, None] * QT + features[None, :]
        q = tl.load(q_ptr, live[:, None], 0)
        neg_inf = tl.full((), -float("inf"), tl.float32)
        logits = dot_n((q,), (tl.trans(k),), n=1) * SCALING.to(tl.float32)
        if QUERY_DECAY is not None:
            query_positions = rows + position
            q_decay = tl.load(QUERY_DECAY + batch * DQB + query_positions * DQT + decay_head * DQH,
                              live & (query_positions < TLOG), 0.)
            logits = logits + (q_decay[:, None] - k_decay[None, :])
        logits = tl.where(live[:, None] & visible, logits, neg_inf)
        largest = tl.max(logits, 1)
        safe_max = tl.where(largest > neg_inf, largest, 0.)
        prob = exp2((logits - safe_max[:, None]) * 1.4426950216)
        weighted = dot_n((prob.to(v.dtype),), (v,), n=1)
        total = tl.sum(prob, 1)
        has_mass = (largest > neg_inf) & (total > 0)
        inverse = tl.div_rn(1.0, tl.maximum(total, 1.e-12))
        output = tl.where(has_mass[:, None], weighted * inverse[:, None], 0.)
        output = tl.where(singleton[:, None], first_value[None, :], output)
        log_norm = tl.where(has_mass, largest + log2(total) * 0.69314718056, neg_inf)
        invalid = (largest != largest) | (total != total) | (largest == float("inf"))
        output = tl.where(invalid[:, None], float("nan"), output)
        log_norm = tl.where(invalid, float("nan"), log_norm)

        out_ptr = OUT + batch * OB + head * OH + rows[:, None] * OT + features[None, :]
        tl.store(out_ptr, output, live[:, None])
        stats = (batch * TQ + rows) * HEADS + head
        tl.store(LOG_NORM + stats, log_norm, live)
        if ROW_MAX is not None:
            tl.store(ROW_MAX + stats, tl.where(has_mass, largest, neg_inf), live)
            tl.store(INV_SUM + stats, tl.where(has_mass, inverse, 0.), live)


@triton.jit(do_not_specialize=[
    "T_Q", "T_LOGF", "PLB", "stride_qb", "stride_kb", "stride_vb", "stride_lcb", "stride_ob", "stride_lnb",
])
def _packed_attention_fwd_tile(
    query_block,
    ROW_MAX, INV_SUM, SAVED_MEAN,
    Q, K, V, Q_POS_START, LOG_CUM,
    OUT, LOG_NORM,
    N_VALID,
    BH, HQ, G, HL: tl.constexpr, T_Q, D, D_V,
    stride_qb, stride_qt, stride_qh, stride_qd,
    stride_kb, stride_kt, stride_kh, stride_kd,
    stride_vb, stride_vt, stride_vh, stride_vd,
    stride_qps_b, stride_qps_h,
    stride_lcb, stride_lct, stride_lch,
    stride_ob, stride_ot, stride_oh, stride_od,
    stride_lnb, stride_lnt, stride_lnh,
    stride_nvb, stride_nvh,
    SCALING,
    T_LOGF,
    HAS_LOGF: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    ROW_END,
    COUNT_HEADS: tl.constexpr,
    PACKED_LOG,
    PLB, PLT: tl.constexpr, PLH: tl.constexpr,
    BATCH_STRIDE_SCALE: tl.constexpr,
    CENTER_DO=None, CENTER_MASKED=None, CENTER_DELTA=None,
    CENTER_DQ=None, CENTER_DQLEN=0, CENTER_DQB: tl.constexpr = 0,
    CENTER_DQT: tl.constexpr = 0, CENTER_DQH: tl.constexpr = 0, CENTER_DQD: tl.constexpr = 0,
    SINGLE_TILE: tl.constexpr = False,
    USE_INT32_OFFSETS: tl.constexpr = False,
    OUT_DESC=None,
    PRODUCER_MIN_KEYS: tl.constexpr = 0,
    REVERSE_QUERY_CTAS: tl.constexpr = False,
    COMPACT_DECAY_TILE: tl.constexpr = False,
    FULL_FEATURES: tl.constexpr = False,
    FULL_QUERIES: tl.constexpr = False,
):
    offset_type: tl.constexpr = tl.int32 if USE_INT32_OFFSETS else tl.int64
    stride_qb = stride_qb.to(offset_type) * BATCH_STRIDE_SCALE
    stride_kb = stride_kb.to(offset_type) * BATCH_STRIDE_SCALE
    stride_vb = stride_vb.to(offset_type) * BATCH_STRIDE_SCALE
    stride_ob = stride_ob.to(offset_type) * BATCH_STRIDE_SCALE
    # Widen before stride products: valid strided tensors can exceed 2**31 offsets.
    pid_q = query_block.to(offset_type)
    pid_bh = tl.program_id(1).to(offset_type)

    if pid_bh >= BH:
        return

    b  = pid_bh // HQ
    hq = pid_bh % HQ
    hk = hq // G
    lh = hq if HL == HQ else hk

    # Query block setup
    start_q = pid_q * BLOCK_Q
    q_offs = start_q + tl.arange(0, BLOCK_Q).to(offset_type)
    q_mask = tl.full((BLOCK_Q,), True, tl.int1) if FULL_QUERIES else q_offs < T_Q

    # Load q_pos_start (per-(B,H) scalar offset)
    q_pos_start = tl.load(Q_POS_START + b * stride_qps_b + hq * stride_qps_h).to(tl.int32)
    n_valid_bh  = tl.load(N_VALID     + b * stride_nvb  + hk * stride_nvh ).to(tl.int32)
    if PRODUCER_MIN_KEYS > 0 and n_valid_bh >= PRODUCER_MIN_KEYS:
        return
    q_abs = q_offs.to(tl.int64) + q_pos_start

    # Compute maximum query absolute index in this program (for early exit optimization)
    # key_idx is always sorted, so we can use early exit optimization

    # Dimension offsets
    d_offs = tl.arange(0, BLOCK_D).to(offset_type)
    d_mask = tl.full((BLOCK_D,), True, tl.int1) if FULL_FEATURES else d_offs < D
    dv_offs = tl.arange(0, BLOCK_DV).to(offset_type)
    dv_mask = tl.full((BLOCK_DV,), True, tl.int1) if FULL_FEATURES else dv_offs < D_V

    # Constants for base-2 conversion
    # 2026-07-18 (follow-up): materialize host scalars in FP32 so eager and
    # compiler-owned binaries use identical arithmetic.
    scaling_f32 = SCALING.to(tl.float32)
    rcp_ln2_f32 = tl.full((), 1.4426950216, dtype=tl.float32)
    ln2_f32 = tl.full((), 0.69314718056, dtype=tl.float32)
    zero_f32 = tl.full((), 0.0, dtype=tl.float32)
    neg_inf_f32 = tl.full((), float("-inf"), dtype=tl.float32)

    # Load Q: [BLOCK_Q, D]
    q_ptrs = Q + b * stride_qb + q_offs[:, None] * stride_qt + hq * stride_qh + d_offs[None, :] * stride_qd
    q_block = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)

    # Accumulators for online softmax
    m_i = tl.full((BLOCK_Q,), -float('inf'), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_Q, BLOCK_DV), dtype=tl.float32)
    l_low = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    # Load log_cum_t for forgetting term if needed
    if HAS_LOGF:
        # Use q_abs for log_cum_t indexing
        log_cum_t_ptr = LOG_CUM + b * stride_lcb + q_abs * stride_lct + lh * stride_lch
        log_cum_t = tl.load(log_cum_t_ptr, mask=q_mask & (q_abs < T_LOGF), other=0.0)

    if USE_INT32_OFFSETS:
        # Keep the FP32 anchor used by the ordinary 128-query schedule.
        anchor_start = (start_q // 128) * 128 if COMPACT_DECAY_TILE else start_q
        anchor_pos = anchor_start.to(tl.int64) + q_pos_start
        anchor_ptr = LOG_CUM + b * stride_lcb + anchor_pos * stride_lct + lh * stride_lch
        anchor = tl.load(anchor_ptr, (start_q < T_Q) & (anchor_pos < T_LOGF), 0.)
        anchor = tl.where(tl.abs(anchor) < float("inf"), anchor, 0.)
        score_scale = scaling_f32 * rcp_ln2_f32
        exp_scale = tl.full((), 1., tl.float32)
    else:
        score_scale = scaling_f32
        exp_scale = rcp_ln2_f32

    # Each query row reads its exact count of causal packed keys. This count
    # and the packed decay values are prepared once before attention.
    row_count = ROW_END + b * T_Q * COUNT_HEADS + hq // (HQ // COUNT_HEADS)
    if USE_INT32_OFFSETS:
        # Counts increase monotonically with query position. Only the causal
        # boundary needs individual counts. A partial Q tile stays masked.
        if FULL_QUERIES:
            least = tl.load(row_count + start_q * COUNT_HEADS)
            greatest = tl.load(row_count + (start_q + BLOCK_Q - 1) * COUNT_HEADS)
        else:
            least = tl.load(row_count + start_q * COUNT_HEADS, start_q + BLOCK_Q <= T_Q, 0)
            last_q = tl.minimum(start_q + BLOCK_Q - 1, T_Q - 1)
            greatest = tl.load(row_count + last_q * COUNT_HEADS, start_q < T_Q, 0)
    else:
        row_end = tl.load(row_count + q_offs * COUNT_HEADS, q_mask, other=0)
        least, greatest = tl.min(row_end, 0), tl.max(row_end, 0)
    tiles = tl.cdiv(greatest, BLOCK_K)
    full_end = (least // BLOCK_K) * BLOCK_K
    for phase in tl.static_range(1 if SINGLE_TILE else 2):
        if USE_INT32_OFFSETS and (SINGLE_TILE or phase == 1):
            row_end = tl.load(row_count + q_offs * COUNT_HEADS, q_mask, other=0)
        if SINGLE_TILE:
            lo, hi = 0, BLOCK_K
        elif phase == 0:
            lo, hi = 0, full_end
        else:
            lo, hi = full_end, tiles * BLOCK_K
        for start_k in range(lo, hi, BLOCK_K):
            k_offs = start_k + tl.arange(0, BLOCK_K).to(offset_type)
            if USE_INT32_OFFSETS and not SINGLE_TILE and phase == 0:
                k_mask = tl.full((BLOCK_K,), True, tl.int1)
            else:
                k_mask = k_offs < n_valid_bh
            if SINGLE_TILE or phase == 1:
                allowed = (k_offs[None, :] < row_end[:, None]) & q_mask[:, None]

            # Load K: [BLOCK_K, D]
            k_ptrs = K + b * stride_kb + k_offs[:, None] * stride_kt + hk * stride_kh + d_offs[None, :] * stride_kd
            k_block = tl.load(k_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0)

            # Compute QK^T: [BLOCK_Q, BLOCK_K]
            k_block_t = tl.trans(k_block)
            if k_block_t.dtype == tl.float32:
                logits = dot_fp32_fp32(q_block, k_block_t) * score_scale
            else:
                logits = tl.dot(
                    q_block.to(k_block_t.dtype),
                    k_block_t,
                    input_precision="tf32x3",
                ) * score_scale

            # Apply forgetting
            if HAS_LOGF:
                log_cum_s = tl.load(
                    PACKED_LOG + b * PLB + k_offs * PLT + lh * PLH,
                    mask=k_mask, other=0.0,
                )

                if USE_INT32_OFFSETS:
                    logits += ((anchor - log_cum_s) * rcp_ln2_f32)[None, :]
                else:
                    logits += log_cum_t[:, None] - log_cum_s[None, :]

            # Safe masking to prevent NaNs
            if SINGLE_TILE or phase == 1:
                logits = tl.where(allowed, logits, neg_inf_f32)

            # Subtract the natural-log maximum before base-two conversion;
            # scaling a large absolute logit first discards probability bits.

            # --- Online Softmax Update ---
            m_curr = tl.max(logits, 1).to(tl.float32)

            m_new = tl.maximum(m_i, m_curr).to(tl.float32)

            # alpha = exp2((m_i - m_new) * rcp_ln2_f32)
            alpha = tl.where(m_i > neg_inf_f32, exp2((m_i - m_new) * exp_scale), zero_f32)

            # beta = exp2((m_curr - m_new) * rcp_ln2_f32); guard rows where m_curr = -inf
            # to avoid -inf - (-inf) = NaN when m_new is also -inf
            if USE_INT32_OFFSETS:
                prob_max = m_new
            else:
                beta = tl.where(m_curr > neg_inf_f32, exp2((m_curr - m_new) * exp_scale), zero_f32)
                prob_max = m_curr

            # Masked rows yield exp2(-inf - 0) exactly.
            safe_max = tl.where(prob_max > neg_inf_f32, prob_max, zero_f32)
            p_unnorm = exp2((logits - safe_max[:, None]) * exp_scale)
            # Masked logits are already -inf; their exponentials are exactly zero.

            # Load V
            v_ptrs = V + b * stride_vb + k_offs[:, None] * stride_vt + hk * stride_vh + dv_offs[None, :] * stride_vd
            v_block = tl.load(v_ptrs, mask=k_mask[:, None] & dv_mask[None, :], other=0.0)

            if USE_INT32_OFFSETS:
                acc = tl.dot(
                    p_unnorm.to(v_block.dtype), v_block, acc * alpha[:, None],
                    input_precision="tf32x3",
                )
            elif v_block.dtype == tl.float32:
                wv = dot_fp32_fp32(p_unnorm, v_block)
            else:
                wv = tl.dot(
                    p_unnorm.to(v_block.dtype),
                    v_block,
                    input_precision="tf32x3",
                )
            l_curr = tl.sum(p_unnorm, 1)

            # Update state (alpha/beta masking ensures rows with no valid keys contribute zeros)
            if USE_INT32_OFFSETS:
                l_i = l_i * alpha + l_curr
            elif v_block.dtype == tl.float32:
                l_curr, lc_low = tl.reduce((p_unnorm, tl.full(p_unnorm.shape, 0., tl.float32)), 1, compensated_add)
                sum_lh = l_i * alpha
                sum_ll = tl.fma(l_i, alpha, -sum_lh) + l_low * alpha
                sum_rh = l_curr * beta
                sum_rl = tl.fma(l_curr, beta, -sum_rh) + lc_low * beta
                l_i, l_low = compensated_add(sum_lh, sum_ll, sum_rh, sum_rl)
                acc = acc * alpha[:, None] + wv * beta[:, None]
            else:
                l_i = l_i * alpha + l_curr * beta
                acc = acc * alpha[:, None] + wv * beta[:, None]
            m_i = m_new

    # Final normalization
    absolute_max = m_i
    if USE_INT32_OFFSETS:
        absolute_max = tl.fma(m_i, ln2_f32, log_cum_t - anchor)
    has_mass = (absolute_max > neg_inf_f32) & (l_i > 0)

    eps = 1e-12
    inv_l = tl.div_rn(1.0, tl.maximum(l_i, eps))
    out = acc * inv_l[:, None]
    if V.dtype.element_ty == tl.float32:
        denominator = tl.maximum(l_i, eps)
        inv_low = tl.div_rn(tl.fma(-inv_l, denominator, 1.) - inv_l * l_low, denominator)
        out += tl.fma(acc, inv_l[:, None], -out) + acc * inv_low[:, None]
        inv_l += inv_low
    # For rows with no mass, force output to 0 (matches reference)
    out = tl.where(has_mass[:, None], out, 0.0)
    # With one causal key the normalized mean is exactly its value. Avoid
    # introducing multiplication rounding for this identity (also for rows
    # at the beginning of a longer packed sequence).
    load_first_value = n_valid_bh > 0
    if USE_INT32_OFFSETS:
        load_first_value &= (least <= 1) & (greatest >= 1)
    first_value = tl.load(
        V + b * stride_vb + hk * stride_vh + dv_offs * stride_vd,
        load_first_value & dv_mask, other=0.0,
    ).to(tl.float32)
    out = tl.where((row_end == 1)[:, None], first_value[None, :], out)

    log_l = log2(l_i)

    # The maximum is already in natural-log units: log_norm = m_i + log(l_i).
    # 2026-07-18 (follow-up): use the explicitly typed FP32 constant.
    log_norm = absolute_max + log_l * ln2_f32
    # Match PyTorch reference: rows with no attention mass have log_norm = -inf
    log_norm = tl.where(has_mass, log_norm, neg_inf_f32)
    # Nonfinite active logits are malformed metadata, not an empty row.
    # Preserve their poison through normalization and the single-key identity.
    invalid = (m_i != m_i) | (l_i != l_i) | (m_i == float('inf'))
    if USE_INT32_OFFSETS:
        invalid |= (row_end > 0) & ((absolute_max != absolute_max) | (absolute_max == float("inf")))
    out = tl.where(invalid[:, None], float('nan'), out)
    log_norm = tl.where(invalid, float('nan'), log_norm)

    if CENTER_DO is not None:
        row = (b.to(tl.int64) * T_Q + q_offs) * HQ + hq
        offsets = row[:, None] * D_V + dv_offs[None, :]
        live = q_mask[:, None] & dv_mask[None, :]
        d_out = tl.load(CENTER_DO + offsets, live, 0.)
        d_out = tl.where(has_mass[:, None], d_out, 0.)
        tl.store(CENTER_MASKED + offsets, d_out, live)
        dy = d_out.to(tl.float32)
        product = out * dy
        error = tl.fma(out, dy, -product)
        high, low = tl.reduce((product, error), 1, compensated_add)
        tl.store(CENTER_DELTA + row, high + low, q_mask)
        if CENTER_DQ is not None:
            dq_ptr = CENTER_DQ + b.to(tl.int64) * CENTER_DQB + hq * CENTER_DQH
            dq_offsets = q_offs[:, None] * CENTER_DQT + dv_offs[None, :] * CENTER_DQD
            tl.store(dq_ptr + dq_offsets, 0., (q_offs[:, None] < CENTER_DQLEN) & dv_mask[None, :])
            # The Hopper gradient buffer rounds up by 128 queries. The
            # final 64-query replay CTA owns any remaining padding.
            if start_q + BLOCK_Q >= T_Q and start_q + BLOCK_Q < CENTER_DQLEN:
                tl.store(dq_ptr + dq_offsets + BLOCK_Q * CENTER_DQT, 0.,
                         (q_offs[:, None] + BLOCK_Q < CENTER_DQLEN) & dv_mask[None, :])
    else:
        # Store Output
        out_ptrs = OUT + b * stride_ob + q_offs[:, None] * stride_ot + hq * stride_oh + dv_offs[None, :] * stride_od
        if OUT_DESC is not None and (FULL_QUERIES or start_q + BLOCK_Q <= T_Q):
            OUT_DESC.store([b, start_q, hq * BLOCK_DV], out.to(tl.bfloat16).reshape((1, BLOCK_Q, BLOCK_DV)))
        else:
            tl.store(out_ptrs, out, mask=q_mask[:, None] & dv_mask[None, :])

        # Store Log Norm
        log_norm_ptrs = LOG_NORM + b * stride_lnb + q_offs * stride_lnt + hq * stride_lnh
        tl.store(log_norm_ptrs, log_norm, mask=q_mask)

        # Keep the natural-log row maximum and reciprocal normalization sum
        # separate for backward; large decay can erase log(sum) in a rounded LSE.
        if ROW_MAX is not None:
            row = (b.to(tl.int64) * T_Q + q_offs) * HQ + hq
            tl.store(ROW_MAX + row, tl.where(has_mass, absolute_max, neg_inf_f32), q_mask)
            tl.store(INV_SUM + row, tl.where(has_mass, inv_l, 0.0), q_mask)
            if SAVED_MEAN is not None:
                # Center the score VJP with the working mean before output rounding.
                mean_ptrs = SAVED_MEAN + row[:, None] * D_V + dv_offs[None, :]
                tl.store(mean_ptrs, out, mask=q_mask[:, None] & dv_mask[None, :])




@triton.jit(do_not_specialize=[
    "T_Q", "T_LOGF", "PLB", "stride_qb", "stride_kb", "stride_vb", "stride_lcb", "stride_ob", "stride_lnb",
])
def _packed_attention_fwd_kernel(
    ROW_MAX, INV_SUM, SAVED_MEAN,
    Q, K, V, Q_POS_START, LOG_CUM,
    OUT, LOG_NORM,
    N_VALID,
    BH, HQ, G, HL: tl.constexpr, T_Q, D, D_V,
    stride_qb, stride_qt, stride_qh, stride_qd,
    stride_kb, stride_kt, stride_kh, stride_kd,
    stride_vb, stride_vt, stride_vh, stride_vd,
    stride_qps_b, stride_qps_h,
    stride_lcb, stride_lct, stride_lch,
    stride_ob, stride_ot, stride_oh, stride_od,
    stride_lnb, stride_lnt, stride_lnh,
    stride_nvb, stride_nvh,
    SCALING,
    T_LOGF,
    HAS_LOGF: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    ROW_END,
    COUNT_HEADS: tl.constexpr,
    PACKED_LOG,
    PLB, PLT: tl.constexpr, PLH: tl.constexpr,
    BATCH_STRIDE_SCALE: tl.constexpr,
    CENTER_DO=None, CENTER_MASKED=None, CENTER_DELTA=None,
    CENTER_DQ=None, CENTER_DQLEN=0, CENTER_DQB: tl.constexpr = 0,
    CENTER_DQT: tl.constexpr = 0, CENTER_DQH: tl.constexpr = 0, CENTER_DQD: tl.constexpr = 0,
    SINGLE_TILE: tl.constexpr = False,
    USE_INT32_OFFSETS: tl.constexpr = False,
    OUT_DESC=None,
    PRODUCER_MIN_KEYS: tl.constexpr = 0,
    REVERSE_QUERY_CTAS: tl.constexpr = False,
    COMPACT_DECAY_TILE: tl.constexpr = False,
    FULL_FEATURES: tl.constexpr = False,
    FULL_QUERIES: tl.constexpr = False,
    INLINE_QUERY_TAIL: tl.constexpr = False,
):
    query_block = tl.program_id(0)
    if REVERSE_QUERY_CTAS:
        query_block = tl.num_programs(0) - 1 - query_block
    if INLINE_QUERY_TAIL:
        if query_block + 1 < tl.num_programs(0):
            _packed_attention_fwd_tile(
                query_block, ROW_MAX, INV_SUM, SAVED_MEAN, Q, K, V, Q_POS_START,
                LOG_CUM, OUT, LOG_NORM, N_VALID, BH, HQ, G, HL,
                T_Q, D, D_V, stride_qb, stride_qt, stride_qh, stride_qd, stride_kb,
                stride_kt, stride_kh, stride_kd, stride_vb, stride_vt, stride_vh, stride_vd, stride_qps_b,
                stride_qps_h, stride_lcb, stride_lct, stride_lch, stride_ob, stride_ot, stride_oh, stride_od,
                stride_lnb, stride_lnt, stride_lnh, stride_nvb, stride_nvh, SCALING, T_LOGF, HAS_LOGF,
                BLOCK_Q, BLOCK_K, BLOCK_D, BLOCK_DV, ROW_END, COUNT_HEADS, PACKED_LOG, PLB,
                PLT, PLH, BATCH_STRIDE_SCALE, CENTER_DO, CENTER_MASKED, CENTER_DELTA,
                CENTER_DQ, CENTER_DQLEN, CENTER_DQB, CENTER_DQT, CENTER_DQH, CENTER_DQD, SINGLE_TILE, USE_INT32_OFFSETS,
                OUT_DESC, PRODUCER_MIN_KEYS, REVERSE_QUERY_CTAS, COMPACT_DECAY_TILE, True, True,
            )
        else:
            _packed_attention_fwd_tile(
                query_block, ROW_MAX, INV_SUM, SAVED_MEAN, Q, K, V, Q_POS_START,
                LOG_CUM, OUT, LOG_NORM, N_VALID, BH, HQ, G, HL,
                T_Q, D, D_V, stride_qb, stride_qt, stride_qh, stride_qd, stride_kb,
                stride_kt, stride_kh, stride_kd, stride_vb, stride_vt, stride_vh, stride_vd, stride_qps_b,
                stride_qps_h, stride_lcb, stride_lct, stride_lch, stride_ob, stride_ot, stride_oh, stride_od,
                stride_lnb, stride_lnt, stride_lnh, stride_nvb, stride_nvh, SCALING, T_LOGF, HAS_LOGF,
                BLOCK_Q, BLOCK_K, BLOCK_D, BLOCK_DV, ROW_END, COUNT_HEADS, PACKED_LOG, PLB,
                PLT, PLH, BATCH_STRIDE_SCALE, CENTER_DO, CENTER_MASKED, CENTER_DELTA,
                CENTER_DQ, CENTER_DQLEN, CENTER_DQB, CENTER_DQT, CENTER_DQH, CENTER_DQD, SINGLE_TILE, USE_INT32_OFFSETS,
                OUT_DESC, PRODUCER_MIN_KEYS, REVERSE_QUERY_CTAS, COMPACT_DECAY_TILE, False, False,
            )
    else:
        _packed_attention_fwd_tile(
            query_block, ROW_MAX, INV_SUM, SAVED_MEAN, Q, K, V, Q_POS_START,
            LOG_CUM, OUT, LOG_NORM, N_VALID, BH, HQ, G, HL,
            T_Q, D, D_V, stride_qb, stride_qt, stride_qh, stride_qd, stride_kb,
            stride_kt, stride_kh, stride_kd, stride_vb, stride_vt, stride_vh, stride_vd, stride_qps_b,
            stride_qps_h, stride_lcb, stride_lct, stride_lch, stride_ob, stride_ot, stride_oh, stride_od,
            stride_lnb, stride_lnt, stride_lnh, stride_nvb, stride_nvh, SCALING, T_LOGF, HAS_LOGF,
            BLOCK_Q, BLOCK_K, BLOCK_D, BLOCK_DV, ROW_END, COUNT_HEADS, PACKED_LOG, PLB,
            PLT, PLH, BATCH_STRIDE_SCALE, CENTER_DO, CENTER_MASKED, CENTER_DELTA,
            CENTER_DQ, CENTER_DQLEN, CENTER_DQB, CENTER_DQT, CENTER_DQH, CENTER_DQD, SINGLE_TILE, USE_INT32_OFFSETS,
            OUT_DESC, PRODUCER_MIN_KEYS, REVERSE_QUERY_CTAS, COMPACT_DECAY_TILE, FULL_FEATURES, FULL_QUERIES,
        )


@triton.jit
def _score_cotangent(a, b, bias=None):
    if a.dtype == b.dtype and b.dtype != tl.float32:
        result = dot_n((a,), (b,), n=1)
        if bias is not None:
            result += bias
        return result
    elif b.dtype != tl.float32:
        high = a.to(b.dtype)
        low = (a.to(tl.float32) - high.to(tl.float32)).to(b.dtype)
        result = dot_n((high, low), (b, b), n=2)
        if bias is not None:
            result += bias
        return result
    else:
        M:tl.constexpr=a.shape[0]
        K:tl.constexpr=a.shape[1]
        N:tl.constexpr=b.shape[1]
        BK:tl.constexpr=min(K,32)
        total = tl.full((M, N), 0., tl.float32)
        if bias is not None:
            total += bias
        for start in tl.static_range(0, K, BK):
            indices = start + tl.arange(0, BK)
            aa = tl.gather(a, tl.broadcast_to(indices[None, :], (M, BK)), 1)
            bb = tl.gather(b, tl.broadcast_to(indices[:, None], (BK, N)), 0)
            total += dot_fp32_fp32(aa, bb)
        return total







@triton.jit(do_not_specialize=["N", "T", "KIB"])
def _shared_decay_sum(
    X, Y, KEY_IDX, SUM_DP_K, N, T, HK: tl.constexpr,
    B: tl.constexpr, G: tl.constexpr, BG: tl.constexpr, BT: tl.constexpr,
    KIB, KIH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    g = tl.arange(0, BG)
    hk = row % HK
    t = row // HK % T
    b = row // (HK * T)
    key = tl.load(KEY_IDX + b * KIB + hk * KIH, row < N, -1)
    mask = (row[:, None] < N) & (g[None, :] < G)
    x = tl.load(X + row[:, None] * G + g[None, :], mask, 0)
    # Keep the query-reduction residual until the final shared-head sum.
    at_key = mask & (t[:, None] == key[:, None])
    offset = (b[:, None] * HK + hk[:, None]) * G + g[None, :]
    high = tl.load(SUM_DP_K + offset, at_key, 0)
    low = tl.load(SUM_DP_K + B * HK * G + offset, at_key, 0)
    x = tl.where(at_key, -high, x)
    hi, lo = tl.reduce((x, -low), 1, compensated_add)
    tl.store(Y + row, hi + lo, row < N)


@triton.jit
def _key_partition_bounds(count, part, PARTS: tl.constexpr, BK: tl.constexpr,
                          SINGLE_TILE: tl.constexpr, WIDE: tl.constexpr):
    # Share ownership arithmetic between producer and merge. Widen before
    # ceil-division: count + PARTS * BK - 1 can exceed signed int32.
    index_type = tl.int64 if WIDE else tl.int32
    count = count.to(index_type)
    part = part.to(index_type)
    span = BK if SINGLE_TILE else tl.cdiv(count, PARTS * BK) * BK
    first = part * span
    return first, tl.minimum(count, first + span)


@triton.jit(do_not_specialize=[
    "T_Q", "T_K", "T_LOGF", "stride_kib", "stride_lcb", "stride_lb", "stride_db", "PART_STRIDE_BLOCKS",
])
def _ark_bwd_dq_dk_dv(
    INV_SUM,
    GRAD_LOG,
    Q,
    K,
    V,
    KEY_IDX,
    Q_POS_START,
    LOG_CUM,
    DO,
    DK,
    DV,
    SUM_DP_K,
    L,
    DELTA,
    N_VALID,
    BHK,
    HQ: tl.constexpr,
    T_Q,
    T_K,
    D: tl.constexpr,
    D_V: tl.constexpr,
    stride_qb,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kb,
    stride_kt: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb,
    stride_vt: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_kib,
    stride_kit: tl.constexpr,
    stride_kih: tl.constexpr,
    stride_qps_b: tl.constexpr,
    stride_qps_h: tl.constexpr,
    stride_lcb,
    stride_lct: tl.constexpr,
    stride_lch: tl.constexpr,
    stride_dob,
    stride_dot: tl.constexpr,
    stride_doh: tl.constexpr,
    stride_dod: tl.constexpr,
    stride_dkt: tl.constexpr,
    stride_dkh: tl.constexpr,
    stride_dkd: tl.constexpr,
    stride_dvt: tl.constexpr,
    stride_dvh: tl.constexpr,
    stride_dvd: tl.constexpr,
    stride_lb,
    stride_lt: tl.constexpr,
    stride_lh: tl.constexpr,
    stride_db,
    stride_dt: tl.constexpr,
    stride_dh: tl.constexpr,
    stride_nvb: tl.constexpr,
    stride_nvh: tl.constexpr,
    SCALING,
    T_LOGF,
    HK: tl.constexpr,
    G: tl.constexpr,
    HAS_LOGF: tl.constexpr,
    KV_DECAY: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    QUERY_SPLITS: tl.constexpr,
    KV_PARTS: tl.constexpr,
    DECAY_PARTS: tl.constexpr,
    PART_STRIDE_BLOCKS,
    DQ_PART = None,
    KEY_PARTS: tl.constexpr = 8,
    WIDE_INDEX: tl.constexpr = True,
    KEY_SINGLE_TILE: tl.constexpr = False,
    QUERY_FAST: tl.constexpr = False,
):
    """Fused head-parallel sparse backward.

    Each program owns a key partition and query partition within one query
    head. Static dimensions let the compiler fold indexing and loop bounds
    without changing this dataflow; BHK remains runtime to avoid excess
    specialization across batches. dQ uses FP32 atomic accumulation. KV_PARTS
    selects how many FP32 dK/dV buffers producers share; sharing requires initialization and atomics.
    Finalization uses compensated sums for the remaining partials.
    """
    # A single key can only use one producer partition.
    single_key = T_K == 1 if KEY_PARTS == 1 else False
    index_type = tl.int64 if WIDE_INDEX else tl.int32
    pid_k = (tl.program_id(2) if QUERY_FAST else tl.program_id(0)).to(index_type)
    pid_bhk = tl.program_id(1).to(index_type)
    if pid_bhk >= BHK:
        return
    raw_split = (tl.program_id(0) if QUERY_FAST else tl.program_id(2)).to(index_type)
    kv_part = raw_split // (QUERY_SPLITS // KV_PARTS)
    part_stride = tl.cast(PART_STRIDE_BLOCKS, index_type) * 16
    DK += kv_part * part_stride
    DV += kv_part * part_stride
    SUM_DP_K += (raw_split // (QUERY_SPLITS // DECAY_PARTS)) * part_stride
    head_group = raw_split % G
    query_part = raw_split // G
    query_span = tl.cdiv(tl.cdiv(T_Q, BLOCK_Q), QUERY_SPLITS // G) * BLOCK_Q
    query_begin = query_part * query_span
    query_end = tl.minimum(T_Q, query_begin + query_span)
    b = pid_bhk // HK
    hk = pid_bhk % HK

    n_valid_bh = tl.load(N_VALID + b * tl.full((), stride_nvb, tl.int64 if stride_nvb >= 2**31 else index_type) + hk * tl.full((), stride_nvh, tl.int64 if stride_nvh >= 2**31 else index_type)).to(tl.int32)

    # Consecutive tiles keep each partition's causal support compact.
    key_begin, key_end = _key_partition_bounds(
        n_valid_bh, pid_k, KEY_PARTS, BLOCK_K, KEY_SINGLE_TILE, WIDE_INDEX,
    )
    for start_k in range(key_begin, key_end, BLOCK_K):
        k_offs = start_k + tl.arange(0, BLOCK_K).to(index_type)
        k_mask = k_offs < n_valid_bh

        d_offs = tl.arange(0, BLOCK_D).to(index_type)
        d_mask = d_offs < D
        dv_offs = tl.arange(0, BLOCK_DV).to(index_type)
        dv_mask = dv_offs < D_V

        scaling_f32 = SCALING.to(tl.float32)
        rcp_ln2_f32 = tl.full((), 1.4426950216, dtype=tl.float32)
        zero_f32 = tl.full((), 0.0, dtype=tl.float32)
        neg_inf_f32 = tl.full((), float("-inf"), dtype=tl.float32)

        k_ptrs = K + b * tl.cast(stride_kb, index_type) + k_offs[:, None] * tl.full((), stride_kt, tl.int64 if stride_kt >= 2**31 else index_type) + hk * tl.full((), stride_kh, tl.int64 if stride_kh >= 2**31 else index_type) + d_offs[None, :] * tl.full((), stride_kd, tl.int64 if stride_kd >= 2**31 else index_type)
        k_block = tl.load(k_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0)
        v_ptrs = V + b * tl.cast(stride_vb, index_type) + k_offs[:, None] * tl.full((), stride_vt, tl.int64 if stride_vt >= 2**31 else index_type) + hk * tl.full((), stride_vh, tl.int64 if stride_vh >= 2**31 else index_type) + dv_offs[None, :] * tl.full((), stride_vd, tl.int64 if stride_vd >= 2**31 else index_type)
        v_block = tl.load(v_ptrs, mask=k_mask[:, None] & dv_mask[None, :], other=0.0)

        dk_acc = tl.zeros((BLOCK_K, BLOCK_D), dtype=tl.float32)
        dv_acc = tl.zeros((BLOCK_K, BLOCK_DV), dtype=tl.float32)

        key_idx_block = tl.load(
            KEY_IDX + b * tl.cast(stride_kib, index_type) + k_offs * tl.full((), stride_kit, tl.int64 if stride_kit >= 2**31 else index_type) + hk * tl.full((), stride_kih, tl.int64 if stride_kih >= 2**31 else index_type), mask=k_mask, other=-1
        )
        valid_keys = key_idx_block >= 0
        INF_I32 = 2147483647
        k_min = tl.min(tl.where(valid_keys, key_idx_block.to(tl.int32), INF_I32), axis=0)

        k_block_t = tl.trans(k_block)
        v_block_t = tl.trans(v_block)

        heads = hk*G + head_group + tl.arange(0,1)
        positions = tl.load(Q_POS_START+b*stride_qps_b+heads*stride_qps_h,heads<hk*G+G,other=-2147483647).to(tl.int32)
        max_position=tl.max(positions,0)
        DECAY_HEADS: tl.constexpr = 1
        sum_dp_k_acc = tl.zeros((DECAY_HEADS, BLOCK_K), dtype=tl.float32)
        # FP32 compensation survives query tiles and shared-head reduction.
        sum_dp_k_error = tl.zeros((DECAY_HEADS, BLOCK_K), dtype=tl.float32)

        if HAS_LOGF:
            s_clamped = tl.maximum(key_idx_block, 0).to(index_type)
            decay_head = hk if KV_DECAY else hk * G + head_group
            key_decay = tl.load(
                LOG_CUM + b * tl.cast(stride_lcb, index_type)
                + s_clamped * tl.full((), stride_lct, tl.int64 if stride_lct >= 2**31 else index_type)
                + decay_head * tl.full((), stride_lch, tl.int64 if stride_lch >= 2**31 else index_type),
                valid_keys & (s_clamped < T_LOGF), other=0.0,
            )

        # First q-block whose last absolute position can reach k_min (sorted
        # key_idx + causal). Earlier q-blocks contributed exactly zero.
        s0 = ((k_min - max_position) // BLOCK_Q) * BLOCK_Q
        s0 = tl.maximum(s0, 0)
        start_q = tl.maximum(s0, query_begin)
        # Multi-stage pipelining can corrupt dV when the runtime singleton
        # branch switches between a reduction and BF16 dot products.
        for start_q in tl.range(
            start_q, query_end, BLOCK_Q,
            num_stages=1 if KEY_PARTS == 1 and DO.dtype.element_ty == tl.bfloat16 else None,
        ):
            flat_q = start_q + tl.arange(0, BLOCK_Q).to(index_type)
            q_offs = flat_q
            hq = hk*G + head_group + tl.zeros((BLOCK_Q,),tl.int32)
            # This program owns one query head; its position is already loaded.
            q_pos_start = max_position
            q_mask = q_offs < T_Q
            q_abs = q_offs + q_pos_start

            q_ptrs = Q + b * tl.cast(stride_qb, index_type) + q_offs[:, None] * tl.full((), stride_qt, tl.int64 if stride_qt >= 2**31 else index_type) + hq[:,None] * tl.full((), stride_qh, tl.int64 if stride_qh >= 2**31 else index_type) + d_offs[None, :] * tl.full((), stride_qd, tl.int64 if stride_qd >= 2**31 else index_type)
            q_block = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)
            do_ptrs = DO + b * tl.cast(stride_dob, index_type) + q_offs[:, None] * tl.full((), stride_dot, tl.int64 if stride_dot >= 2**31 else index_type) + hq[:,None] * tl.full((), stride_doh, tl.int64 if stride_doh >= 2**31 else index_type) + dv_offs[None, :] * tl.full((), stride_dod, tl.int64 if stride_dod >= 2**31 else index_type)
            do_block = tl.load(do_ptrs, mask=q_mask[:, None] & dv_mask[None, :], other=0.0)

            l_ptrs = L + b * tl.cast(stride_lb, index_type) + q_offs * tl.full((), stride_lt, tl.int64 if stride_lt >= 2**31 else index_type) + hq * tl.full((), stride_lh, tl.int64 if stride_lh >= 2**31 else index_type)
            l_block = tl.load(l_ptrs, mask=q_mask, other=neg_inf_f32)
            row_mask = l_block > neg_inf_f32
            l_block_safe = tl.where(row_mask, l_block, zero_f32)
            inv_sum = tl.load(INV_SUM + (b.to(index_type) * T_Q + q_offs) * HQ + hq, q_mask, 0.0)

            delta_ptrs = DELTA + b * tl.cast(stride_db, index_type) + q_offs * tl.full((), stride_dt, tl.int64 if stride_dt >= 2**31 else index_type) + hq * tl.full((), stride_dh, tl.int64 if stride_dh >= 2**31 else index_type)
            delta_block = tl.load(delta_ptrs, mask=q_mask, other=0.0)

            if k_block_t.dtype == tl.float32:
                logits = dot_fp32_fp32(q_block, k_block_t) * scaling_f32
            else:
                logits = tl.dot(
                    q_block.to(k_block_t.dtype),
                    k_block_t,
                    input_precision="tf32x3",
                ) * scaling_f32

            causal = key_idx_block[None, :] <= q_abs[:, None]
            allowed = valid_keys[None, :] & causal & k_mask[None, :] & q_mask[:, None] & row_mask[:, None]

            if HAS_LOGF:
                log_head = hk if KV_DECAY else hq
                log_cum_t_ptr = LOG_CUM + b * tl.cast(stride_lcb, index_type) + q_abs * tl.full((), stride_lct, tl.int64 if stride_lct >= 2**31 else index_type) + log_head * tl.full((), stride_lch, tl.int64 if stride_lch >= 2**31 else index_type)
                log_cum_t = tl.load(log_cum_t_ptr, mask=q_mask & (q_abs < T_LOGF), other=0.0)
                logits += log_cum_t[:, None] - key_decay[None, :]



            logits = tl.where(allowed, logits, neg_inf_f32)
            p_log2 = (logits - l_block_safe[:, None]) * rcp_ln2_f32
            p = exp2(p_log2).to(tl.float32) * inv_sum[:, None]
            p = tl.where(allowed, tl.where(n_valid_bh == 1, 1.0, p), zero_f32)

            ds = _score_cotangent(do_block, v_block_t, -delta_block[:, None])
            ds = tl.where(n_valid_bh == 1, 0.0, ds)
            if GRAD_LOG is not None:
                grad_log = tl.load(GRAD_LOG + (b.to(index_type) * T_Q + q_offs) * HQ + hq, q_mask, 0.0)
                ds += grad_log[:, None]
            ds = tl.where(allowed, ds, zero_f32)
            dp = p * ds

            dp_t = tl.trans(dp)
            if HAS_LOGF:
                decay_heads = tl.arange(0, DECAY_HEADS)
                for gh in tl.static_range(DECAY_HEADS):
                    head_mask = tl.full((BLOCK_Q,), True, tl.int1) if DECAY_HEADS == 1 else hq % G == gh
                    decay_dp = tl.where(head_mask[None, :], dp_t, 0.)
                    if single_key:
                        decay_dp = tl.where(q_abs[None, :] != key_idx_block[:, None], decay_dp, 0.)
                    if single_key or v_block.dtype == tl.float32:
                        part, error = tl.reduce(
                            (decay_dp, tl.full(decay_dp.shape, 0., tl.float32)), 1, compensated_add,
                        )
                        add = tl.where((decay_heads == gh)[:, None], part[None, :], 0.)
                        residual = tl.where((decay_heads == gh)[:, None], error[None, :], 0.)
                        sum_dp_k_acc, sum_dp_k_error = compensated_add(sum_dp_k_acc, sum_dp_k_error, add, residual)
                    else:
                        part = tl.sum(decay_dp, 1)
                        sum_dp_k_acc += tl.where((decay_heads == gh)[:, None], part[None, :], 0.)

            dq_index = (((b*T_Q+q_offs[:,None])*HQ+hq[:,None])*D+d_offs[None,:]).to(index_type)
            dq_ptr = DQ_PART + dq_index
            if single_key:
                # A single key gives vector reductions for both dK and dV.
                # Keep the products in FP32 through the query reduction.
                key0 = tl.sum(tl.where((k_offs == 0)[:, None], k_block.to(tl.float32), 0.), 0)
                row_grad = tl.sum(dp, 1)
                dq_part = row_grad[:, None] * key0[None, :]
                total_dk = tl.sum(row_grad[:, None] * q_block.to(tl.float32), 0)
                dk_acc += tl.where((k_offs == 0)[:, None], total_dk[None, :], 0.)
                total_do = tl.sum(tl.where((q_mask & row_mask)[:, None], do_block.to(tl.float32), 0.0), 0)
                dv_acc += tl.where((k_offs == 0)[:, None], total_do[None, :], 0.0)
            else:
                if q_block.dtype == tl.float32:
                    dk_acc += _score_cotangent(dp_t, q_block)
                else:
                    dp_hi = dp_t.to(q_block.dtype)
                    dk_acc = tl.dot(dp_hi, q_block, dk_acc, input_precision="tf32x3")
                p_t = tl.trans(p)
                if v_block.dtype != tl.float32:
                    dv_acc = dot_residual(p_t, do_block.to(v_block.dtype), n=2, acc=dv_acc)
                else:
                    dv_acc = dot_n((p_t,), (do_block,), n=1, acc=dv_acc)
                if q_block.dtype == k_block.dtype and q_block.dtype != tl.float32:
                    dq_part = dot_n((dp_hi,), (k_block,), n=1, transpose_lhs=True)
                else:
                    dq_part = _score_cotangent(dp,k_block)
            # Key partitions contribute to the same dQ rows via FP32 atomics.
            tl.atomic_add(dq_ptr, dq_part, q_mask[:,None]&d_mask[None,:], sem="relaxed")


        if HAS_LOGF:
            gh = tl.arange(0, triton.next_power_of_2(G))
            base_k = (b*HQ+hk*G+gh)*T_K
            values = tl.where((gh == head_group)[:, None], tl.where(single_key, sum_dp_k_acc, sum_dp_k_acc + sum_dp_k_error), 0.)
            tl.store(SUM_DP_K+base_k[:,None]+k_offs[None,:], values, ((gh<G) if DECAY_PARTS == QUERY_SPLITS else (gh==head_group))[:,None]&k_mask[None,:])
            if single_key:
                tl.store(SUM_DP_K+BHK*G*T_K+base_k[:,None]+k_offs[None,:],tl.where((gh == head_group)[:,None],sum_dp_k_error,0.),((gh<G) if DECAY_PARTS == QUERY_SPLITS else (gh==head_group))[:,None]&k_mask[None,:])
        # Each partial output uses dense batch and key rows.
        dk_acc = dk_acc * scaling_f32
        dk_ptrs = DK + (b * tl.cast(T_K, index_type) + k_offs[:, None]) * tl.full((), stride_dkt, tl.int64 if stride_dkt >= 2**31 else index_type) + hk * tl.full((), stride_dkh, tl.int64 if stride_dkh >= 2**31 else index_type) + d_offs[None, :] * tl.full((), stride_dkd, tl.int64 if stride_dkd >= 2**31 else index_type)
        if KV_PARTS < QUERY_SPLITS:
            tl.atomic_add(dk_ptrs, dk_acc, mask=k_mask[:, None] & d_mask[None, :], sem="relaxed")
        else:
            tl.store(dk_ptrs, dk_acc, mask=k_mask[:, None] & d_mask[None, :])
        dv_ptrs = DV + (b * tl.cast(T_K, index_type) + k_offs[:, None]) * tl.full((), stride_dvt, tl.int64 if stride_dvt >= 2**31 else index_type) + hk * tl.full((), stride_dvh, tl.int64 if stride_dvh >= 2**31 else index_type) + dv_offs[None, :] * tl.full((), stride_dvd, tl.int64 if stride_dvd >= 2**31 else index_type)
        if KV_PARTS < QUERY_SPLITS:
            tl.atomic_add(dv_ptrs, dv_acc, mask=k_mask[:, None] & dv_mask[None, :], sem="relaxed")
        else:
            tl.store(dv_ptrs, dv_acc, mask=k_mask[:, None] & dv_mask[None, :])




@triton.jit
def _initialize_shared_decay(DLOG,GL,L,QPOS,B:tl.constexpr,TQ,TLOG,HQ:tl.constexpr,HK:tl.constexpr,SQ0:tl.constexpr,SQ1:tl.constexpr,OFFSET,BLOCK:tl.constexpr):
    i=(tl.program_id(0).to(tl.int64)-OFFSET)*BLOCK+tl.arange(0,BLOCK)
    valid = i < (B * HK) * tl.cast(TLOG, tl.int64)
    total=tl.full((BLOCK,),0.,tl.float32)
    if GL is not None:
        gh=tl.arange(0,triton.next_power_of_2(HQ//HK))
        b = i // (tl.cast(TLOG, tl.int64) * HK)
        t=i//HK%TLOG
        h=(i%HK)[:,None]*(HQ//HK)+gh[None,:]
        mask=valid[:,None]&(gh[None,:]<HQ//HK)
        pos=tl.load(QPOS+b[:,None]*SQ0+h*SQ1,mask,0).to(tl.int64)
        q=t[:,None]-pos
        mask=mask&(q>=0)&(q<TQ)
        off=(b[:,None]*TQ+q)*HQ+h
        maximum=tl.load(L+off,mask,-float('inf'))
        value=tl.load(GL+off,mask&(maximum>-float('inf')),0.)
        total = tl.sum(value, 1)
    tl.store(DLOG+i,total,valid)

@triton.jit
def _merge_fused_dq(
    PART,
    DQ,
    DLOG,
    GRAD_LOG,
    L,
    QPOS,
    N,
    TQ,
    HQ: tl.constexpr,
    D: tl.constexpr,
    TLOG,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_LOG: tl.constexpr,
    BLOCK: tl.constexpr,
    TK,
    SHARED_LOG: tl.constexpr = False,
    HEAD_DQ: tl.constexpr = False,
    TAIL_DQ: tl.constexpr = False,
    DQ_TILE: tl.constexpr = 128,
):
    BD:tl.constexpr=triton.next_power_of_2(D)
    BR:tl.constexpr=max(1,BLOCK//BD)
    row=tl.program_id(0).to(tl.int64)*BR+tl.arange(0,BR)
    d=tl.arange(0,BD)
    h=row%HQ
    q=row//HQ%TQ
    b=row//(HQ*TQ)
    live=row<N//D
    pos=tl.load(QPOS+b*SQ0+h*SQ1,live,0).to(tl.int64)
    off=row[:,None]*D+d[None,:]
    if HEAD_DQ:
        stride_t = tl.cdiv(TQ, DQ_TILE) * DQ_TILE if TAIL_DQ else TQ
        part_offset = ((b * HQ + h) * stride_t + q)[:, None] * D + d[None, :]
    else:
        part_offset = off
    value = tl.load(PART + part_offset, live[:, None] & (d[None, :] < D), 0.)
    tl.store(DQ+off,value*SCALE,live[:,None]&(d[None,:]<D))
    if HAS_LOG and (not SHARED_LOG or TK == 1):
        absolute=pos+q
        maximum=tl.load(L+row,live,float('-inf'))
        grad=tl.full((BR,),0.,tl.float32)
        if GRAD_LOG is not None:
            grad=tl.load(GRAD_LOG+row,live&(maximum>float('-inf')),0.)
        tl.store(DLOG+(b*TLOG+absolute)*HQ+h,grad,live&(absolute<TLOG))


@triton.jit
def _divide_unsigned_tile(value, divisor, WIDE: tl.constexpr, reciprocal=None):
    # Both divisors are positive and uniform within the program. The high
    # product underestimates the exact quotient by at most one.
    if WIDE:
        return value // divisor
    value, divisor = value.to(tl.uint32), divisor.to(tl.uint32)
    if reciprocal is None:
        reciprocal = tl.full((), 0xFFFFFFFF, tl.uint32) // divisor
    else:
        reciprocal = reciprocal.to(tl.uint32)
    quotient = tl.umulhi(value, reciprocal)
    return (quotient + (value - quotient * divisor >= divisor).to(tl.uint32)).to(tl.int64)


@triton.jit(do_not_specialize=["NK", "NV", "NP", "TK", "PROGRAM_OFFSET", "TQ", "SK0", "PART_STRIDE", "KEY_RECIPROCAL", "QUERY_RECIPROCAL"])
def _reduce_query_parts(
    PARTS,
    DK,
    DV,
    DP,
    NK,
    NV,
    NP,
    BLOCK: tl.constexpr,
    PART_COUNT: tl.constexpr = 2,
    KV_PARTS: tl.constexpr = 0,
    DECAY_PARTS: tl.constexpr = 0,
    N_VALID = None,
    TK = 1,
    HK: tl.constexpr = 1,
    HQ: tl.constexpr = 1,
    D: tl.constexpr = 1,
    DV_DIM: tl.constexpr = 1,
    BHK: tl.constexpr = 1,
    SNV0: tl.constexpr = 1,
    SNV1: tl.constexpr = 1,
    HAS_LOGF: tl.constexpr = False,
    G: tl.constexpr = 1,
    PROGRAM_OFFSET = 0,
    FETCH:tl.constexpr=1,
    KEY_IDX=None, QPOS=None, TQ=1, BQ:tl.constexpr=32, SQ0:tl.constexpr=1, SQ1:tl.constexpr=0, SK0=1, SK1:tl.constexpr=1, SK2:tl.constexpr=1,
    WIDE_TIME: tl.constexpr = True,
    PART_STRIDE=None, KEY_RECIPROCAL=None, QUERY_RECIPROCAL=None,
):
    i=(tl.program_id(0).to(tl.int64)-PROGRAM_OFFSET)*BLOCK+tl.arange(0,BLOCK)
    total=NK+NV+NP
    part_stride = total if PART_STRIDE is None else tl.cast(PART_STRIDE, tl.int64)
    kv_count:tl.constexpr=KV_PARTS if KV_PARTS else PART_COUNT
    decay_count:tl.constexpr=DECAY_PARTS if DECAY_PARTS else PART_COUNT
    live=i<total
    if N_VALID is not None:
        is_key = i < NK
        is_value = (i >= NK) & (i < NK + NV)
        local = tl.where(is_key, i, tl.where(is_value, i - NK, i - NK - NV))
        # The three segments share the same time divisor. Select the segment
        # first, then recover its batch/head and key from one quotient.
        flat_time = tl.where(is_key, local // (HK * D),
                             tl.where(is_value, local // (HK * DV_DIM), local))
        time_group = _divide_unsigned_tile(flat_time, TK, WIDE_TIME, KEY_RECIPROCAL)
        key = flat_time - time_group * TK
        b = tl.where(is_key | is_value, time_group, (time_group // HQ) % (BHK // HK))
        h = tl.where(is_key, (local // D) % HK,
                     tl.where(is_value, (local // DV_DIM) % HK, (time_group % HQ) // (HQ // HK)))
        live=live&((i<NK+NV)|HAS_LOGF)
        nv=tl.load(N_VALID+b*SNV0+h*SNV1,live,0)
        live=live&(key<nv)
    value=tl.full((BLOCK,),0.,tl.float32)
    error=tl.full((BLOCK,),0.,tl.float32)
    if HAS_LOGF and TK == 1:
        live=live&(i<NK+NV+NP//2)
    if tl.sum(live.to(tl.int32),0)>0:
        # Only omit whole leading groups whose query intervals cannot reach
        # any live key. All remaining compensated additions keep their order.
        first_group=0
        if KEY_IDX is not None and PART_COUNT > FETCH and PART_COUNT > G:
            query_span = tl.cdiv(tl.cdiv(tl.cast(TQ, tl.int64), BQ), PART_COUNT // G) * BQ
            key_pos=tl.load(KEY_IDX+b*SK0+key*SK1+h*SK2,live,-1).to(tl.int64)
            pos=tl.load(QPOS+b*SQ0+h*G*SQ1,live,0).to(tl.int64)
            if SQ1 != 0:
                for gh in tl.static_range(1,G):
                    pos=tl.maximum(pos,tl.load(QPOS+b*SQ0+(h*G+gh)*SQ1,live,0).to(tl.int64))
            # Once all producer intervals precede a key, this block has no
            # partials to load. Bound the integer numerator at that endpoint.
            end = query_span.to(tl.int64) * (PART_COUNT // G)
            elapsed = tl.minimum(tl.maximum(key_pos - pos, 0), end)
            first = _divide_unsigned_tile(elapsed, query_span, WIDE_TIME, QUERY_RECIPROCAL).to(tl.int32)
            first_query = tl.min(tl.where(live, first, 2147483647), 0)
            kv_first=first_query*G//(PART_COUNT//kv_count)
            decay_first=first_query*G//(PART_COUNT//decay_count)
            if kv_count == decay_count:
                first_group=kv_first//FETCH*FETCH
            else:
                first_group=tl.minimum(
                    tl.where(tl.min(i,0)<NK+NV,kv_first,2147483647),
                    tl.where(tl.max(i,0)>=NK+NV,decay_first,2147483647),
                )//FETCH*FETCH
        # Prefetch a small group, then preserve the serial compensated sum order.
        # The launch uses depth one for small workloads to limit register pressure.
        for start in range(first_group,max(kv_count,decay_count),FETCH):
            xs=()
            es=()
            for j in tl.static_range(FETCH):
                if kv_count == decay_count and kv_count % FETCH == 0:
                    owner=tl.full((BLOCK,),True,tl.int1)
                else:
                    owner=start+j<tl.where(i<NK+NV,kv_count,decay_count)
                x=tl.load(PARTS+(start+j)*part_stride+i,live&owner,0.)
                xe=tl.full((BLOCK,),0.,tl.float32)
                if HAS_LOGF and TK == 1:
                    xe=tl.load(PARTS+(start+j)*part_stride+i+NP//2,live&owner&(i>=NK+NV),0.)
                xs+=(x,)
                es+=(xe,)
            for j in tl.static_range(FETCH):
                if PART_COUNT % FETCH == 0:
                    value,error=compensated_add(value,error,xs[j],es[j])
                elif start+j<PART_COUNT:
                    value,error=compensated_add(value,error,xs[j],es[j])
    if HAS_LOGF and TK == 1:
        tl.store(DP+i-NK-NV+NP//2,error,(i>=NK+NV)&(i<NK+NV+NP//2))
        value=tl.where(i<NK+NV,value+error,value)
    else:
        value+=error
    tl.store(DK+i,value,i<NK)
    tl.store(DV+i-NK,value,(i>=NK)&(i<NK+NV))
    tl.store(DP+i-NK-NV,value,(i>=NK+NV)&(i<(NK+NV+NP//2 if HAS_LOGF and TK==1 else total)))



@triton.jit(do_not_specialize=["TQ", "TK", "TLOG", "SK0", "PART_STRIDE", "KEY_RECIPROCAL", "QUERY_RECIPROCAL"])
def _finalize_fused_backward(
    PART,
    DQ,
    DLOG,
    GL,
    L,
    QPOS,
    KI,
    NVALID,
    ARENA,
    DK,
    DV,
    DP,
    B: tl.constexpr,
    TQ,
    TK,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    DV_DIM: tl.constexpr,
    TLOG,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SK0,
    SK1: tl.constexpr,
    SK2: tl.constexpr,
    SN0: tl.constexpr,
    SN1: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_LOG: tl.constexpr,
    BQ: tl.constexpr,
    QS: tl.constexpr,
    QBLOCK: tl.constexpr,
    PART_STRIDE,
    KEY_RECIPROCAL,
    QUERY_RECIPROCAL,
    RBLOCK: tl.constexpr=256,
    FETCH:tl.constexpr=1,
    KV_PARTS:tl.constexpr=1,
    DECAY_PARTS:tl.constexpr=1,
    SHARED_LOG:tl.constexpr=False,
    WIDE_TIME: tl.constexpr = True,
    HEAD_DQ: tl.constexpr = False,
    SKIP_DQ: tl.constexpr = False,
    TAIL_DQ: tl.constexpr = False,
):
    Q_BLOCKS = 0 if SKIP_DQ else tl.cdiv(tl.cast(TQ, tl.int64) * (B * HQ), max(1, QBLOCK // triton.next_power_of_2(D)))
    NK = tl.cast(TK, tl.int64) * (B * HK * D)
    NV = tl.cast(TK, tl.int64) * (B * HK * DV_DIM)
    NP = tl.cast(TK, tl.int64) * (B * HQ) * tl.where(TK == 1, 2, 1) if HAS_LOG else 1
    R_BLOCKS = tl.cdiv(NK + NV + NP, RBLOCK) if QS > 1 else 0
    if SHARED_LOG and TK != 1 and tl.program_id(0)>=Q_BLOCKS+R_BLOCKS:
        _initialize_shared_decay(DLOG,GL,L,QPOS,B,TQ,TLOG,HQ,HK,SQ0,SQ1,Q_BLOCKS+R_BLOCKS,256)
    elif tl.program_id(0)<Q_BLOCKS:
        if not SKIP_DQ:
            _merge_fused_dq(
                PART, DQ, DLOG, GL, L, QPOS, tl.cast(TQ, tl.int64) * (B * HQ * D),
                TQ, HQ, D, TLOG, SQ0, SQ1, SCALE, HAS_LOG, QBLOCK, TK,
                SHARED_LOG, HEAD_DQ, TAIL_DQ, BQ,
            )
    else:
        _reduce_query_parts(ARENA,DK,DV,DP,NK,NV,NP,RBLOCK,PART_COUNT=QS,KV_PARTS=KV_PARTS,DECAY_PARTS=DECAY_PARTS,N_VALID=NVALID,TK=TK,HK=HK,HQ=HQ,D=D,DV_DIM=DV_DIM,BHK=B*HK,SNV0=SN0,SNV1=SN1,HAS_LOGF=HAS_LOG,G=HQ//HK,PROGRAM_OFFSET=Q_BLOCKS,FETCH=FETCH,KEY_IDX=KI,QPOS=QPOS,TQ=TQ,BQ=BQ,SQ0=SQ0,SQ1=SQ1,SK0=SK0,SK1=SK1,SK2=SK2,WIDE_TIME=WIDE_TIME,PART_STRIDE=PART_STRIDE,KEY_RECIPROCAL=KEY_RECIPROCAL,QUERY_RECIPROCAL=QUERY_RECIPROCAL)





def _launch_packed_attention_forward(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    key_idx: torch.Tensor,
    q_pos_start: torch.Tensor | None,
    scaling: float,
    *,
    n_valid: torch.Tensor | None = None,
    logf_cumsum: torch.Tensor | None = None,
    causal_counts: torch.Tensor | None = None,
    packed_log_cum: torch.Tensor | None = None,
    save_normalization: bool = False,
    remat_mean: bool = False,
    center=None,
    center_dq=None,
):
    _validate_packed_attention_qkv_dtypes(Q, K, V)

    # Public layout: (B, T, H, D)
    B, T_q, H, D = Q.shape
    _, T_k, H_k, _ = K.shape
    _, T_v, H_v, D_v = V.shape
    assert H_k == H_v, f"K/V head dims must match: H_k={H_k}, H_v={H_v}"
    assert H % H_k == 0, f"Q heads ({H}) must be divisible by KV heads ({H_k})"
    G = H // H_k

    BH = B * H
    device = Q.device
    has_logf = logf_cumsum is not None

    fn_fwd = "packed_causal_attn_forward_triton"
    assert_finite(fn_fwd, "Q", Q, kind="output")
    assert_finite(fn_fwd, "K", K, kind="output")
    assert_finite(fn_fwd, "V", V, kind="output")
    assert_finite(fn_fwd, "key_idx", key_idx, kind="output")
    assert_finite(fn_fwd, "q_pos_start", q_pos_start, kind="output")

    output_dtype = _packed_attention_output_dtype(V.dtype)
    if T_k == 0:
        out = torch.zeros(B, T_q, H, D_v, device=device, dtype=output_dtype)
        log_norm = torch.full((B, T_q, H), float('-inf'), device=device, dtype=torch.float32)
        if save_normalization:
            mean = out.float() if output_dtype == torch.bfloat16 else out.new_empty((0,))
            return out, log_norm, log_norm.clone(), torch.zeros_like(log_norm), mean
        return out, log_norm

    if n_valid is None:
        n_valid = torch.full((B, H_k), T_k, device=device, dtype=torch.int32)
    else:
        n_valid = n_valid.to(torch.int32)
    _assert_packed_key_idx(fn_fwd, key_idx, n_valid)

    if q_pos_start is None:
        q_pos_start = torch.zeros(B, device=device, dtype=torch.int32)
    else:
        q_pos_start = q_pos_start.to(torch.int32)

    if has_logf:
        assert logf_cumsum.ndim == 3 and logf_cumsum.shape[0] == B and logf_cumsum.shape[2] in (H, H_k), \
            f"logf_cumsum must be (B, T_logf, Hq/Hkv)=({B}, *, {H}/{H_k}), got {tuple(logf_cumsum.shape)}"
        T_logf = logf_cumsum.shape[1]
        log_cum = logf_cumsum.to(torch.float32)
        log_heads = log_cum.shape[2]
    else:
        T_logf = 1
        log_cum = torch.empty((1, 1, 1), device=device, dtype=torch.float32)
        log_heads = 1

    BLOCK_D = max(16, host_next_power_of_2(D))
    BLOCK_DV = max(16, host_next_power_of_2(D_v))
    if center is None:
        center_do = center_masked = center_delta = None
        out = torch.empty(B, T_q, H, D_v, device=device, dtype=output_dtype)
        log_norm = torch.empty(B, T_q, H, device=device, dtype=torch.float32)
    else:
        center_do, center_masked, center_delta = center
        out, log_norm = center_masked, center_delta
    save_stats = save_normalization and center is None
    saved_max = torch.empty_like(log_norm) if save_stats else None
    inv_sum = torch.empty_like(log_norm) if save_stats else None
    saved_mean = (torch.empty_like(out, dtype=torch.float32)
                  if save_stats and not remat_mean and output_dtype == torch.bfloat16 else None)
    meta = _packed_attention_fwd_launch_meta(
        query_length=T_q, batch_heads=BH, device=device,
        block_d=BLOCK_D, block_dv=BLOCK_DV, dtype=Q.dtype,
    )
    # The bounded loop is software-pipelined. Two stages avoid the measured
    # D128 regression on Hopper; D64 retains three stages and the same math.
    if (
        Q.dtype == torch.bfloat16 and BLOCK_D == BLOCK_DV == 128
        and _packed_attention_device_profile(device) == "H100"
    ):
        meta["num_stages"] = 2
    if (save_normalization and not has_logf and T_q >= 8192 and T_k <= 128
            and Q.dtype == torch.bfloat16 and D == D_v == 64
            and _packed_attention_device_profile(device) == "H100"):
        meta.update(BLOCK_Q=64, BLOCK_K=32)
    compact_decay_tile = (
        D == D_v == 64 and has_logf
        and Q.dtype == K.dtype == V.dtype == torch.bfloat16
        and 129 <= T_k <= 320 and T_q >= 8192
        and _packed_attention_device_profile(device) == "H100"
    )
    compact_training = compact_decay_tile and (saved_mean is not None or remat_mean or center is not None)
    compact_inference = compact_decay_tile and center is None and not save_normalization
    if compact_training or compact_inference:
        max_registers = 96
        if compact_inference:
            if B == 1 and T_q % 64 != 0:
                max_registers = 128
            elif B >= 4:
                max_registers = 80
        meta.update(BLOCK_Q=64, BLOCK_K=32, num_stages=2, maxnreg=max_registers)
    single_tile = (remat_mean or center is not None) and not compact_training
    if single_tile:
        meta.update(BLOCK_Q=64, BLOCK_K=host_next_power_of_2(T_k), num_warps=4)
    grid = (host_cdiv(T_q, meta["BLOCK_Q"]), BH)

    d64_resident = (
        D == D_v == 64 and 16 <= T_k <= 128 and T_q >= 8192
        and has_logf and not save_normalization and center is None
        and not USE_TRITON_INTERPRET and not torch.compiler.is_compiling()
        and Q.dtype == K.dtype == V.dtype == torch.bfloat16
        and _packed_attention_device_profile(device) == "H100"
        and all(t.is_contiguous() for t in (Q, K, V))
    )
    inline_d64_metadata = d64_resident and T_k <= 32 and causal_counts is None and packed_log_cum is None
    row_end = packed_log = None

    # Reuse packing counts when supplied. If packed decay is absent, gather it
    # without rebuilding counts; generic callers still prepare both here.
    # Every scratch element read by attention is written in this invocation.
    if causal_counts is not None:
        if causal_counts.shape not in ((B,T_q,H_k), (B,T_q,H)) or causal_counts.dtype != torch.int32 or causal_counts.device != device or not causal_counts.is_contiguous():
            raise ValueError("causal_counts must be contiguous int32 [B,Tq,Hkv] or [B,Tq,Hq] on the query device")
        if has_logf and packed_log_cum is not None and (packed_log_cum.shape != (B,T_k,log_heads) or packed_log_cum.dtype != torch.float32 or packed_log_cum.device != device):
            raise ValueError("packed_log_cum must be FP32 [B,Tk,Hlog] on the query device")
        if debug_enabled():
            # Optional precomputation must have exactly the same semantics as
            # the generic search path. A mismatch invalidates forward and VJP.
            positions = key_idx.transpose(1, 2).to(torch.int64)
            slots = torch.arange(T_k, device=device)[None, None, :]
            positions = torch.where(slots < n_valid[:, :, None], positions, torch.iinfo(torch.int64).max)
            heads = torch.arange(H, device=device) // G
            positions = positions[:, heads].contiguous()
            starts = q_pos_start.reshape(B, -1).expand(B, H)
            queries = (starts[:, :, None].to(torch.int64) + torch.arange(T_q, device=device)).contiguous()
            expected = torch.searchsorted(positions, queries, right=True).transpose(1, 2)
            supplied = causal_counts if causal_counts.shape[-1] == H else causal_counts.repeat_interleave(G, -1)
            if not torch.equal(expected, supplied):
                raise ValueError("causal_counts disagree with key_idx and query positions")
        row_end = causal_counts
        packed_log = packed_log_cum if has_logf else log_cum
    if not inline_d64_metadata and (causal_counts is None or (has_logf and packed_log_cum is None)):
        count_heads = H_k if q_pos_start.ndim == 1 or q_pos_start.shape[1] == 1 or q_pos_start.stride(1) == 0 else H
        if causal_counts is None:
            row_end = torch.empty((B, T_q, count_heads), device=device, dtype=torch.int32)
        else:
            count_heads = causal_counts.shape[-1]
        prepare_log = has_logf and packed_log_cum is None
        packed_log = (
            torch.empty((B, T_k, log_heads), device=device, dtype=torch.float32)
            if prepare_log else (packed_log_cum if has_logf else log_cum)
        )
        prepare_heads = max(count_heads, log_heads if has_logf else H_k)
        _packed_prefill_prepare_metadata[(host_cdiv(max(T_q, T_k if has_logf else 0), 128), B * prepare_heads)](
            key_idx, q_pos_start, n_valid, row_end, T_q, prepare_heads, prepare_heads // H_k, log_heads,
            *key_idx.stride(), q_pos_start.stride(0), q_pos_start.stride(1) if q_pos_start.ndim == 2 and q_pos_start.shape[1] != 1 else 0, *n_valid.stride(),
            128, log_cum, packed_log, T_k, T_logf, *log_cum.stride(), prepare_log, COUNT_HEADS=count_heads, PREPARE_COUNTS=causal_counts is None,
            num_warps=4,
        )

    if (
        D == D_v == 128 and 16 <= T_k <= 128 and T_q >= 8192
        and has_logf and not save_normalization and center is None
        and not USE_TRITON_INTERPRET and not torch.compiler.is_compiling()
        and Q.dtype == K.dtype == V.dtype == torch.bfloat16
        and _packed_attention_device_profile(device) == "H100"
        and version.parse(triton.__version__) >= version.parse("3.8.0")
        and all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (Q, K, V))
    ):
        from .packed_small_decay_hopper import launch

        launch(
            Q, K, V, row_end, n_valid, out, log_norm, log_cum, packed_log, q_pos_start,
            float(scaling), 64, host_next_power_of_2(T_k),
        )
        assert_finite(fn_fwd, "out", out, kind="output")
        assert_finite(fn_fwd, "log_norm", log_norm, allow_neg_inf=True, kind="output")
        return out, log_norm

    if d64_resident:
        qs, ks, vs, os = Q.stride(), K.stride(), V.stride(), out.stride()
        dqb, dqt, dqh = log_cum.stride()
        dkb, dkt, dkh = packed_log.stride() if packed_log is not None else (0, 0, 0)
        position_stride = q_pos_start.stride(1) if q_pos_start.ndim == 2 and q_pos_start.shape[1] > 1 else 0
        block_k = host_next_power_of_2(T_k)
        if block_k == 128:
            query_tiles = 2 if B == 1 else 1
        else:
            query_tiles = 4 if block_k <= 32 else 8
        index_strides = key_idx.stride() if inline_d64_metadata else (0, 0, 0)
        _packed_single_tile_forward_kernel[(BH, host_cdiv(T_q, 64 * query_tiles))](
            Q, K, V, n_valid, row_end, out, log_norm, T_q, float(scaling),
            qs[0], ks[0], vs[0], os[0],
            qs[1], qs[2], ks[1], ks[2], ks[3], vs[1], vs[2], vs[3], os[1], os[2],
            *n_valid.stride(), H, G, row_end.shape[2] if row_end is not None else H_k, block_k,
            Q_POS=q_pos_start, QUERY_DECAY=log_cum, KEY_DECAY=packed_log,
            TLOG=T_logf, HL=log_heads, DQB=dqb, DQT=dqt, DQH=dqh,
            DKB=dkb, DKT=dkt, DKH=dkh, PB=q_pos_start.stride(0), PH=position_stride,
            KEY_IDX=key_idx if inline_d64_metadata else None, IB=index_strides[0], IT=index_strides[1], IH=index_strides[2],
            QUERY_TILES=query_tiles, ADAPTIVE_WIDTH=B >= 4 and block_k == 128, num_warps=4,
        )
        assert_finite(fn_fwd, "out", out, kind="output")
        assert_finite(fn_fwd, "log_norm", log_norm, allow_neg_inf=True, kind="output")
        return out, log_norm

    producer_min_keys = 0
    if (
        has_logf and not save_normalization and center is None
        and not USE_TRITON_INTERPRET and not torch.compiler.is_compiling()
        and D == D_v == 64 and T_q >= 32768 and T_k >= host_cdiv(T_q, 4)
        and 0.03125 <= float(scaling) <= 1.0
        and Q.dtype == K.dtype == V.dtype == torch.bfloat16
        and _packed_attention_device_profile(device) == "H100"
        and version.parse(triton.__version__) >= version.parse("3.8.0")
        and all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (Q, K, V))
    ):
        from .packed_decay_hopper import launch

        producer_min_keys = host_cdiv(T_q, 4)
        launch(
            Q, K, V, row_end, n_valid, out, log_norm, log_cum, packed_log,
            q_pos_start, float(scaling), 128, 128, 8, min_live_keys=producer_min_keys,
        )

    if (
        has_logf and (not save_normalization or saved_mean is not None) and center is None
        and not USE_TRITON_INTERPRET and not torch.compiler.is_compiling()
        and D == D_v == 128
        and ((save_normalization and T_q >= 8192 and T_k >= 512)
             or (not save_normalization and T_q >= 4096 and T_k >= 256))
        and Q.dtype == K.dtype == V.dtype == torch.bfloat16
        and _packed_attention_device_profile(device) == "H100"
        and version.parse(triton.__version__) >= version.parse("3.8.0")
        and all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (Q, K, V))
    ):
        from .packed_decay_hopper import launch

        if save_normalization:
            key_block = 128 if T_k >= 10 * 128 else meta["BLOCK_K"]
        else:
            key_block = 64 if T_q < 8192 or T_k < 512 else 128
        launch(
            Q, K, V, row_end, n_valid, out, log_norm, log_cum, packed_log,
            q_pos_start, float(scaling), 128, key_block, 8,
            row_max=saved_max, inv_sum=inv_sum, mean=saved_mean,
        )
        assert_finite(fn_fwd, "out", out, kind="output")
        assert_finite(fn_fwd, "log_norm", log_norm, allow_neg_inf=True, kind="output")
        if save_normalization:
            return out, log_norm, saved_max, inv_sum, saved_mean
        return out, log_norm

    # Dense batches with aligned token rows retain alignment at every length.
    qs, ks, vs, os = Q.stride(), K.stride(), V.stride(), out.stride()
    batch_scale = 16 if all(
        s[1] % 16 == 0 and s[0] == length * s[1]
        for s, length in ((qs, T_q), (ks, T_k), (vs, T_v), (os, T_q))
    ) else 1
    if remat_mean and not compact_training:
        # Adjacent CTAs visit the heads of one query tile in memory order.
        _packed_single_tile_forward_kernel[(BH, grid[0])](
            Q, K, V, n_valid, row_end, out, log_norm, T_q, float(scaling),
            qs[0], ks[0], vs[0], os[0],
            qs[1], qs[2], ks[1], ks[2], ks[3], vs[1], vs[2], vs[3], os[1], os[2],
            *n_valid.stride(), H, G, row_end.shape[2], meta["BLOCK_K"],
            ROW_MAX=saved_max, INV_SUM=inv_sum, num_warps=4,
        )
    else:
        use_int32_offsets = (
            D == D_v == 64 and has_logf and (center is None or compact_training)
            and (compact_training or not save_normalization
                 or (saved_mean is not None and T_q >= 8192 and T_k >= 128))
            and Q.dtype == K.dtype == V.dtype == torch.bfloat16
            and _packed_attention_device_profile(device) == "H100"
            and all(t.is_contiguous() and t.numel() <= 2**30
                    for t in (Q, K, V, out, log_norm, row_end, packed_log, n_valid, q_pos_start))
        )
        out_desc = None
        if (center is None and use_int32_offsets and not (compact_training and not remat_mean)
                and not USE_TRITON_INTERPRET and not torch.compiler.is_compiling()):
            from triton.tools.tensor_descriptor import TensorDescriptor

            out_desc = TensorDescriptor.from_tensor(out.view(B, T_q, H * D_v), [1, meta["BLOCK_Q"], D_v])
        center_dq_length = 0 if center_dq is None else center_dq.shape[1]
        center_dq_strides = (0, 0, 0, 0) if center_dq is None else center_dq.stride()
        _packed_attention_fwd_kernel[grid](
            saved_max, inv_sum, saved_mean,
            Q, K, V, q_pos_start, log_cum,
            out, log_norm,
            n_valid,
            BH, H, G, log_heads, T_q, D, D_v,
            qs[0] // batch_scale, *qs[1:],
            ks[0] // batch_scale, *ks[1:],
            vs[0] // batch_scale, *vs[1:],
            q_pos_start.stride(0), q_pos_start.stride(1) if q_pos_start.ndim == 2 and q_pos_start.shape[1] != 1 else 0,
            *log_cum.stride(),
            os[0] // batch_scale, *os[1:],
            *log_norm.stride(),
            *n_valid.stride(),
            float(scaling),
            T_logf,
            HAS_LOGF=has_logf,
            ROW_END=row_end,
            COUNT_HEADS=row_end.shape[2],
            PACKED_LOG=packed_log,
            PLB=packed_log.stride(0), PLT=packed_log.stride(1), PLH=packed_log.stride(2),
            BATCH_STRIDE_SCALE=batch_scale,
            CENTER_DO=center_do, CENTER_MASKED=center_masked, CENTER_DELTA=center_delta,
            CENTER_DQ=center_dq, CENTER_DQLEN=center_dq_length,
            CENTER_DQB=center_dq_strides[0], CENTER_DQT=center_dq_strides[1],
            CENTER_DQH=center_dq_strides[2], CENTER_DQD=center_dq_strides[3],
            SINGLE_TILE=single_tile,
            USE_INT32_OFFSETS=use_int32_offsets, OUT_DESC=out_desc,
            PRODUCER_MIN_KEYS=producer_min_keys,
            COMPACT_DECAY_TILE=compact_training or compact_inference,
            FULL_FEATURES=compact_inference and T_q % meta["BLOCK_Q"] == 0,
            FULL_QUERIES=compact_inference and T_q % meta["BLOCK_Q"] == 0,
            INLINE_QUERY_TAIL=compact_inference and T_q % meta["BLOCK_Q"] != 0,
            REVERSE_QUERY_CTAS=B == 1 and use_int32_offsets and not save_normalization
            and not single_tile and T_k >= 256 and T_q >= 8192,
            **meta,
        )

    if center is not None:
        return None
    fn_fwd_k = "packed_causal_attn_fwd_kernel"
    assert_finite(fn_fwd_k, "out", out, kind="output")
    assert_finite(fn_fwd_k, "log_norm", log_norm, allow_neg_inf=True, kind="output")

    # The kernel stores true -inf for no-mass rows (tl.where(has_mass, ...,
    # neg_inf)); the historical sentinel rewrite was a no-op costing 2 kernels.
    if save_normalization:
        mean = out.new_empty((0,), dtype=torch.float32) if saved_mean is None else saved_mean
        return out, log_norm, saved_max, inv_sum, mean
    return out, log_norm


class BackwardState(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    key_indices: torch.Tensor
    position: torch.Tensor
    log_cum: torch.Tensor | None
    valid: torch.Tensor | None
    output: torch.Tensor
    log_mass: torch.Tensor
    row_max: torch.Tensor
    inv_sum: torch.Tensor

    @classmethod
    def from_tensors(cls, tensors):
        return cls(*(next(tensors) for _ in cls._fields))

    def prepare(self):
        q, k, v = self.q, self.k, self.v
        queries, features = q.shape[1], q.shape[-1]
        query_tile = 32 if features == 128 else 128
        tail_tile = None
        if (
            queries >= 8192 and queries % query_tile != 0 and k.shape[1] >= 512
            and features in (64, 128) and features == k.shape[-1] == v.shape[-1]
            and self.log_cum is not None and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.is_contiguous() and not USE_TRITON_INTERPRET
            and _packed_attention_device_profile(q.device) == "H100"
        ):
            tail_tile = query_tile
        return PackedBackwardPreparation.allocate(q, self.output, self.row_max, tail_tile=tail_tile)


class GradientNeeds(NamedTuple):
    q: bool
    k: bool
    v: bool
    log_cum: bool


class Gradients(NamedTuple):
    q: torch.Tensor | None
    k: torch.Tensor | None
    v: torch.Tensor | None
    log_cum: torch.Tensor | None


def backward(state, grad_output, grad_log_mass, *, scale, prepared=None):
    """Packed attention VJP, sharing row preparation with a preceding blend."""
    return Gradients(*_launch_packed_attention_backward(
        state.q, state.k, state.v, state.key_indices, state.position,
        state.output, state.row_max, grad_output, grad_log_mass, scale,
        n_valid=state.valid, logf_cumsum=state.log_cum, inv_sum=state.inv_sum,
        output_dtypes=(state.q.dtype, state.k.dtype, state.v.dtype), prepared=prepared,
    ))


def backward_fake(state, needs: GradientNeeds):
    return Gradients(*(torch.empty_like(
        x, dtype=torch.float32 if name == "log_cum" else x.dtype,
        memory_format=torch.contiguous_format,
    ) if needed and x is not None else None
        for name in Gradients._fields
        for needed, x in ((getattr(needs, name), getattr(state, name)),)))


class PackedBackwardPreparation(NamedTuple):
    # Owned by a single backward invocation; never allocated or mutated in forward.
    output: torch.Tensor
    row_max: torch.Tensor
    masked: torch.Tensor
    delta: torch.Tensor
    dq: torch.Tensor

    @classmethod
    def allocate(cls, q, output, row_max, *, tail_tile=None):
        if tail_tile is None:
            dq = torch.empty_like(q, dtype=torch.float32)
        else:
            b, t, h, d = q.shape
            dq = torch.empty((b, host_cdiv(t, tail_tile) * tail_tile, h, d), device=q.device, dtype=torch.float32)
            # Recurrent row preparation clears the original linear extent.
            dq.flatten()[q.numel():].zero_()
        return cls(
            output, row_max, torch.empty_like(output, dtype=_packed_attention_output_dtype(q.dtype)),
            torch.empty_like(row_max), dq,
        )


@triton.jit
def _prepare_backward_rows_tile(
    ROW_MAX, MASKED, DELTA, out, grad, row, valid, offset, mask,
    STREAMING: tl.constexpr = False,
):
    present = tl.load(ROW_MAX + row, valid, -float("inf")) > -float("inf")
    grad = tl.where(present[:, None], grad, 0.).to(MASKED.dtype.element_ty)
    tl.store(MASKED + offset, grad, mask, eviction_policy="evict_last" if STREAMING else "")
    grad = grad.to(tl.float32)
    product = out * grad
    error = tl.fma(out, grad, -product)
    high, low = tl.reduce((product, error), 1, compensated_add)
    tl.store(DELTA + row, high + low, valid)


@triton.jit(do_not_specialize=["N", "DQ_ROWS"])
def _prepare_backward_rows(
    OUT, GRAD_OUT, ROW_MAX, MASKED, DELTA,
    N, D: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
    DQINIT=None, DQDIM: tl.constexpr = 1, STREAMING: tl.constexpr = False, DQ_ROWS=None,
):
    row = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    d = tl.arange(0, BD)
    mask = (row[:, None] < N) & (d[None, :] < D)
    offset = row[:, None] * D + d[None, :]
    # Stream saved inputs once and preferentially retain the masked gradient
    # when the working set is large.
    out = tl.load(OUT + offset, mask, 0.0, eviction_policy="evict_first" if STREAMING else "").to(tl.float32)
    grad = tl.load(GRAD_OUT + offset, mask, 0.0, eviction_policy="evict_first" if STREAMING else "")
    _prepare_backward_rows_tile(ROW_MAX, MASKED, DELTA, out, grad, row, row < N, offset, mask, STREAMING)
    if DQINIT is not None:
        dq_d=tl.arange(0,triton.next_power_of_2(DQDIM))
        dq_rows = N if DQ_ROWS is None else DQ_ROWS
        tl.store(DQINIT+row[:,None]*DQDIM+dq_d[None,:],0.,(row[:,None]<dq_rows)&(dq_d[None,:]<DQDIM))



@triton.jit(do_not_specialize=["BH", "TQ", "TLOG"])
def _backward_screening_heads(
    DECAY, IDX, VALID, POS, SCREEN, BH, TQ, TLOG, ls, ids, ns, ps,
    H: tl.constexpr, G: tl.constexpr, SHARED: tl.constexpr, BK: tl.constexpr, BLOCK: tl.constexpr,
):
    head = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    b, h = head // H, head % H
    kh = h // G
    live = head < BH
    n = tl.load(VALID + b * ns[0] + kh * ns[1], live, 0)
    first = tl.load(IDX + b * ids[0] + kh * ids[2], live & (n > 1), -1).to(tl.int64)
    start = tl.load(POS + b * ps[0] + h * ps[1], live, 0).to(tl.int64)
    last = start + TQ - 1
    decay_head = kh if SHARED else h
    base = DECAY + b * ls[0] + decay_head * ls[2]
    key = tl.load(base + first * ls[1], live & (first >= 0) & (first < TLOG), 0.)
    query = tl.load(base + last * ls[1], live & (last >= 0) & (last < TLOG), 0.)
    # This heuristic only avoids running screening. Actual tile omission
    # still requires the full bound, including when the decay has resets.
    # Sparse heads use the direct causal traversal, avoiding the norm passes
    # when their live range is too small to amortize them.
    enabled = (
        (n >= 2 * BK) & (tl.abs(key) <= MAX_ABS_LOG_SCORE)
        & (tl.abs(query) <= MAX_ABS_LOG_SCORE) & (key - query > BACKWARD_LOG_GAP)
    )
    tl.store(SCREEN + head, enabled, live)


@triton.jit(do_not_specialize=["TQ", "TLOG", "NQ", "NK"])
def _backward_query_bounds(
    Q, DO, MAX, INV, DELTA, DLOG, DECAY, POS, QB, KB, SCREEN, TQ, TLOG, NQ, NK,
    qs, ds, ms, ts, ls, ps, H: tl.constexpr, G: tl.constexpr,
    SHARED: tl.constexpr, BQ: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
):
    tile, head = tl.program_id(0), tl.program_id(1)
    if not tl.load(SCREEN + head):
        return
    b, h = head // H, head % H
    row = tile * BQ + tl.arange(0, BQ)
    col = tl.arange(0, D)
    pos = tl.load(POS + b*ps[0] + h*ps[1])
    absolute = row.to(tl.int64) + pos.to(tl.int64)
    decay_head = h // G if SHARED else h
    decay = tl.load(DECAY+b*ls[0]+absolute*ls[1]+decay_head*ls[2],
                    (row < TQ) & (absolute >= 0) & (absolute < TLOG), float("inf"))
    m = tl.load(MAX+b*ms[0]+row*ms[1]+h*ms[2], row < TQ, 0.)
    inv = tl.load(INV+(b*TQ+row)*H+h, row < TQ, 0.)
    delta = tl.load(DELTA+b*ts[0]+row*ts[1]+h*ts[2], row < TQ, 0.)
    if DLOG is None:
        dlog = tl.full((BQ,), 0., tl.float32)
    else:
        dlog = tl.load(DLOG+(b*TQ+row)*H+h, row < TQ, 0.)
    safe = (tl.abs(m) <= MAX_ABS_LOG_SCORE) & (tl.abs(decay) <= MAX_ABS_LOG_SCORE)
    safe &= (inv >= 0.) & (inv <= 2.) & (tl.abs(dlog) <= MAX_ABS_COTANGENT) & (tl.abs(delta) <= MAX_ABS_COTANGENT)
    # Dividing the effective normalizer by at most two adds at most ln(2)
    # to a normalized logit. Reserve one natural-log unit in those rows.
    max_relative_to_decay = (m - decay) - tl.where(inv > 1., 1., 0.)
    lower = tl.min(tl.where(row >= TQ, float("inf"),
                            tl.where(safe, max_relative_to_decay, -float("inf"))), 0)
    key_tiles = tl.arange(0, BT)
    max_key_lower = tl.max(tl.load(KB+2*(head*NK+key_tiles), key_tiles < NK, -float("inf")), 0)
    upper = 0.
    # A nonnegative QK upper bound can only make this gap smaller.
    if lower + max_key_lower > BACKWARD_LOG_GAP:
        q = tl.load(Q+b*qs[0]+row[:,None]*qs[1]+h*qs[2]+col[None,:]*qs[3],
                    row[:,None] < TQ, 0.).to(tl.float32)
        do = tl.load(DO+b*ds[0]+row[:,None]*ds[1]+h*ds[2]+col[None,:]*ds[3],
                     row[:,None] < TQ, 0.).to(tl.float32)
        norm2 = tl.sum(tl.where((tl.abs(q) <= MAX_ABS_COMPONENT) & (tl.abs(do) <= MAX_ABS_COMPONENT),
                                q*q, float("inf")), 1)
        upper = tl.sqrt(tl.max(norm2, 0))
    else:
        lower = -float("inf")
    offset = 2*(head*NQ+tile)
    tl.store(QB+offset, lower)
    tl.store(QB+offset+1, upper)



@triton.jit(do_not_specialize=["TK", "TLOG", "NK"])
def _backward_key_bounds(
    K, V, IDX, VALID, DECAY, KB, SCREEN, TK, TLOG, NK, ks, vs, ids, ns, ls,
    H: tl.constexpr, G: tl.constexpr, SHARED: tl.constexpr, BK: tl.constexpr, D: tl.constexpr,
):
    tile, head = tl.program_id(0), tl.program_id(1)
    if not tl.load(SCREEN + head):
        return
    b, h = head // H, head % H
    kh = h // G
    row = tile * BK + tl.arange(0, BK)
    col = tl.arange(0, D)
    n = tl.load(VALID+b*ns[0]+kh*ns[1])
    live = row < n
    idx = tl.load(IDX+b*ids[0]+row*ids[1]+kh*ids[2], live, -1)
    decay_head = kh if SHARED else h
    decay = tl.load(DECAY+b*ls[0]+idx*ls[1]+decay_head*ls[2],
                    live & (idx >= 0) & (idx < TLOG), float("inf"))
    k = tl.load(K+b*ks[0]+row[:,None]*ks[1]+kh*ks[2]+col[None,:]*ks[3],
                live[:,None], 0.).to(tl.float32)
    v = tl.load(V+b*vs[0]+row[:,None]*vs[1]+kh*vs[2]+col[None,:]*vs[3],
                live[:,None], 0.).to(tl.float32)
    norm2 = tl.sum(tl.where((tl.abs(k) <= MAX_ABS_COMPONENT) & (tl.abs(v) <= MAX_ABS_COMPONENT),
                            k*k, float("inf")), 1)
    safe = (tl.abs(decay) <= MAX_ABS_LOG_SCORE) & (norm2 < float("inf"))
    lower = tl.min(tl.where(~live, float("inf"),
                            tl.where(safe & (n > 1), decay, -float("inf"))), 0)
    offset = 2*(head*NK+tile)
    tl.store(KB+offset, tl.where(tile*BK < n, lower, -float("inf")))
    tl.store(KB+offset+1, tl.sqrt(tl.max(norm2, 0)))


@triton.jit(do_not_specialize=["NQ", "NK", "SPAN", "TQ", "TK", "PART_STRIDE"])
def _backward_query_stops(
    QB, KB, STOP, SCREEN, DP, IDX, VALID, POS, NQ, NK, SPAN, TQ, TK, PART_STRIDE, scale,
    ids, ns, ps, H: tl.constexpr, G: tl.constexpr,
    BQ: tl.constexpr, BK: tl.constexpr, SPANS: tl.constexpr, BT: tl.constexpr, KEYS: tl.constexpr,
):
    head, span = tl.program_id(1), tl.program_id(2)
    k = tl.program_id(0) * KEYS + tl.arange(0, KEYS)
    k_live = k < NK
    span_begin = span * SPAN * BQ
    span_end = tl.minimum((span + 1) * SPAN * BQ, TQ)
    stop = tl.full((KEYS,), 0, tl.int32) + span_end
    if tl.load(SCREEN + head):
        t = span * SPAN + tl.arange(0, BT)
        q_live = (t < NQ) & (t < (span + 1) * SPAN)
        q_lower = tl.load(QB + 2 * (head * NQ + t), q_live, -float("inf"))
        q_upper = tl.load(QB + 2 * (head * NQ + t) + 1, q_live, float("inf"))
        k_lower = tl.load(KB + 2 * (head * NK + k), k_live, -float("inf"))
        k_upper = tl.load(KB + 2 * (head * NK + k) + 1, k_live, float("inf"))
        zero = (
            q_lower[None, :] + k_lower[:, None]
            - BACKWARD_SCORE_FACTOR * tl.abs(scale) * q_upper[None, :] * k_upper[:, None]
        ) > BACKWARD_LOG_GAP
        last = tl.max(tl.where(q_live[None, :] & ~zero, (t + 1)[None, :], span * SPAN), 1)
        stop = tl.minimum(last * BQ, TQ)

    batch, h = head // H, head % H
    kh = h // G
    n = tl.load(VALID + batch * ns[0] + kh * ns[1])
    pos = tl.load(POS + batch * ps[0] + h * ps[1]).to(tl.int64)
    first_key = k * BK
    valid_tile = k_live & (first_key < n)
    idx = tl.load(IDX + batch * ids[0] + first_key * ids[1] + kh * ids[2], valid_tile, 0).to(tl.int64)
    relative = tl.maximum(tl.minimum(idx, pos + TQ) - pos, 0)
    first = tl.maximum(relative // BQ * BQ, span_begin)
    active = valid_tile & (first < stop)
    inactive = valid_tile & ~active
    if tl.sum(inactive.to(tl.int32), 0) > 0:
        keys = first_key[:, None] + tl.arange(0, BK)[None, :]
        partial = DP + span.to(tl.int64) * PART_STRIDE + head.to(tl.int64) * TK
        tl.store(partial + keys, 0., inactive[:, None] & (keys < n))
    tl.store(STOP + (head * SPANS + span) * NK + k, tl.where(active, stop, -1), k_live)


@triton.jit(do_not_specialize=["TK", "STRIDE", "GRID"])
def _initialize_partial_gradients(
    K, V, NVALID,
    HK: tl.constexpr, TK,
    D: tl.constexpr, DV: tl.constexpr, STRIDE,
    SN0: tl.constexpr, SN1: tl.constexpr, GRID,
    BLOCK: tl.constexpr, BD: tl.constexpr, BV: tl.constexpr,
):
    # Only live packed keys are accumulated into. Finalization writes zeros
    # for unused capacity without reading its uninitialized scratch.
    bh = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1).to(tl.int64)
    b = bh // HK
    h = bh % HK
    nv = tl.load(NVALID + b * SN0 + h * SN1)
    d = tl.arange(0, BD)
    v = tl.arange(0, BV)
    for start in range(tl.program_id(2) * BLOCK, nv, GRID * BLOCK):
        k = start + tl.arange(0, BLOCK)
        key = (b * TK + k[:, None]) * HK + h
        tl.store(K + part * STRIDE + key * D + d[None, :],
                 0., (k[:, None] < nv) & (d[None, :] < D))
        tl.store(V + part * STRIDE + key * DV + v[None, :],
                 0., (k[:, None] < nv) & (v[None, :] < DV))


def _launch_packed_attention_backward(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    key_idx: torch.Tensor,
    q_pos_start: torch.Tensor,
    out: torch.Tensor,
    saved_max: torch.Tensor,
    grad_out: torch.Tensor,
    grad_log_norm: torch.Tensor | None,
    scaling: float,
    *,
    n_valid: torch.Tensor | None = None,
    logf_cumsum: torch.Tensor | None = None,
    inv_sum: torch.Tensor,
    output_dtypes=None,
    prepared: PackedBackwardPreparation | None = None,
):
    _validate_packed_attention_qkv_dtypes(Q, K, V)

    # Public layout: (B, T, H, D)
    B, T_q, H, D = Q.shape
    _, T_k, H_k, _ = K.shape
    _, _, H_v, D_v = V.shape
    assert H_k == H_v, f"K/V head dims must match: H_k={H_k}, H_v={H_v}"
    assert H % H_k == 0, f"Q heads ({H}) must be divisible by KV heads ({H_k})"
    G = H // H_k

    BH = B * H
    device = Q.device

    fn_bwd = "packed_causal_attn_backward_triton"
    assert_finite(fn_bwd, "Q", Q, kind="input")
    assert_finite(fn_bwd, "K", K, kind="input")
    assert_finite(fn_bwd, "V", V, kind="input")
    assert_finite(fn_bwd, "key_idx", key_idx, kind="input")

    if q_pos_start is None:
        q_pos_start = torch.zeros(B, device=device, dtype=torch.int32)
    else:
        q_pos_start = q_pos_start.to(torch.int32)

    has_logf = logf_cumsum is not None
    if has_logf:
        assert logf_cumsum.ndim == 3 and logf_cumsum.shape[0] == B and logf_cumsum.shape[2] in (H, H_k), \
            f"logf_cumsum must be (B, T_logf, H)=({B}, *, {H}), got {tuple(logf_cumsum.shape)}"
        T_logf = logf_cumsum.shape[1]
        log_cum = logf_cumsum.to(torch.float32)
    else:
        T_logf = 1
        log_cum = torch.empty((1, 1, 1), device=device, dtype=torch.float32)

    if debug_enabled():
        t_max = q_pos_start.to(torch.int64) + (T_q - 1)
        if t_max.ndim == 1:
            t_max = t_max[:, None]  # Shared request position.
        key_idx_i64 = key_idx.to(torch.int64)                               # [B,T_k,H_k]
        valid_keys = key_idx_i64 >= 0

        # t_max is [B,H], key_idx is [B,T_k,H_k]; reduce t_max to [B,H_k] for comparison
        t_max_kv = t_max if t_max.shape[1] == 1 else t_max.view(B, H_k, G).max(dim=2).values                  # [B,H_k]
        assert not (valid_keys & (key_idx_i64 > t_max_kv[:, None, :])).any(), \
            "Found future keys: key_idx > (q_pos_start + T_q - 1)"

        if has_logf:
            assert not (t_max >= T_logf).any(), \
                f"logf/logf_cumsum too short: need T_logf > max(q_pos_start+T_q-1), got T_logf={T_logf}"
            assert not (valid_keys & (key_idx_i64 >= T_logf)).any(), \
                f"key_idx out of bounds for logf/logf_cumsum: need key_idx < T_LOGF={T_logf}"

        assert D % 16 == 0, "MMA requires D (reduction dim) multiple of 16"
        assert D_v % 16 == 0, "MMA prefers D_v multiple of 16"

    assert_finite(fn_bwd, "out (saved)", out, kind="input")
    assert_finite(fn_bwd, "saved_max (saved)", saved_max, allow_neg_inf=True, kind="input")

    out = out.contiguous()
    if prepared is None:
        grad_out = grad_out.contiguous()
    if grad_log_norm is not None:
        grad_log_norm = grad_log_norm.contiguous()
    hopper = None
    wide_hopper = (
        D == D_v == 128 and T_k >= 512 and (has_logf or T_q % 32 == 0)
        and (not has_logf or K.dtype == V.dtype == torch.bfloat16)
    )
    prepared_query_block = 32 if wide_hopper else 128
    prepared_hopper = (
        prepared is not None and has_logf and T_k >= 512 and K.dtype == V.dtype == torch.bfloat16
        and prepared.dq.is_contiguous()
        and prepared.dq.numel() == B * host_cdiv(T_q, prepared_query_block) * prepared_query_block * H * D
        and prepared.masked.is_contiguous() and prepared.masked.data_ptr() % 16 == 0
    )
    if (
        (prepared is None or prepared_hopper) and not USE_TRITON_INTERPRET
        and Q.dtype == torch.bfloat16 and (D == D_v == 64 or wide_hopper)
        and T_q >= 8192 and T_k >= 32
        and Q.is_contiguous() and Q.data_ptr() % 16 == 0
        and _packed_attention_device_profile(device) == "H100"
        and B * host_cdiv(T_q, 128) * 128 * H * D < 2**31
        and K.numel() + V.numel() + B * H * T_k + 15 < 2**31
        and all(t is None or t.untyped_storage().nbytes() < 2**31
                for t in (K, V, key_idx, q_pos_start, log_cum, grad_log_norm, saved_max, inv_sum))
    ):
        hopper = _hopper_backward()
    direct_dq = hopper is not None and T_k <= hopper.BLOCK_K and not has_logf
    tail_q = hopper is not None and T_q % prepared_query_block != 0
    dq_length = host_cdiv(T_q, prepared_query_block) * prepared_query_block if tail_q and not direct_dq else T_q
    if prepared is None:
        dq_shape = (B, H, dq_length, D) if hopper else (B, T_q, H, D)
        dq_parts = None if direct_dq else torch.empty(dq_shape, device=device, dtype=torch.float32)
        delta = torch.empty_like(saved_max)
        masked_grad = torch.empty_like(grad_out, dtype=_packed_attention_output_dtype(V.dtype))
        # Partial feature vectors need a single-row layout: the multi-row
        # reduction layout otherwise races in shared-memory staging.
        prepare_width = host_next_power_of_2(D_v)
        prepare_rows = 1 if D_v % 16 else max(1, 1024 // prepare_width)
        prepare_warps = 1 if D_v % 16 else 4
        if out.ndim == 1:
            center_dq = None
            if has_logf and dq_parts is not None:
                center_dq = dq_parts.transpose(1, 2) if hopper is not None else dq_parts
            _launch_packed_attention_forward(
                Q, K, V, key_idx, q_pos_start, scaling, n_valid=n_valid,
                logf_cumsum=logf_cumsum, save_normalization=True,
                center=(grad_out, masked_grad, delta), center_dq=center_dq,
            )
            if dq_parts is not None and center_dq is None:
                dq_parts.zero_()
        else:
            _prepare_backward_rows[(host_cdiv(B * dq_length * H, prepare_rows),)](
                out, grad_out, saved_max, masked_grad, delta,
                B * T_q * H, D_v, prepare_width, prepare_rows,
                num_warps=prepare_warps, DQINIT=dq_parts, DQDIM=D,
                DQ_ROWS=B * dq_length * H if tail_q else None,
                STREAMING=B * T_q * H * (3 * D_v + D) * 4 >= 32 * 1024 * 1024,
            )
    else:
        dq_parts, delta = prepared.dq, prepared.delta
        masked_grad = prepared.masked
    grad_out = masked_grad
    assert_finite(fn_bwd, "grad_out", grad_out, kind="input")
    assert_finite(fn_bwd, "delta", delta, kind="output")

    if n_valid is None:
        n_valid = torch.full((B, H_k), T_k, device=device, dtype=torch.int32)
    else:
        n_valid = n_valid.to(torch.int32)
    _assert_packed_key_idx(fn_bwd, key_idx, n_valid)

    BLOCK_D = max(16, host_next_power_of_2(D))
    BLOCK_DV = max(16, host_next_power_of_2(D_v))

    short = T_q <= 64 and T_k <= 64
    tile_config = (32,32,4,1) if short else (32,64,4,2)
    if T_q > 4096 and D >= 128:
        tile_config = (32,128,8,1)
    if Q.dtype == torch.float32 or K.dtype == torch.float32 or V.dtype == torch.float32:
        tile_config = (32,32,4,1)
    if short:
        tile_config = (64,16,4,1)
    if D >= 128 and T_q > 4096:
        # Two stages improve operand overlap for BF16 without changing products.
        stages = 2 if Q.dtype == K.dtype == V.dtype == torch.bfloat16 else 1
        tile_config = (32,64,4,stages)
    if (BLOCK_D > 128 or BLOCK_DV > 128) and (
        Q.dtype == torch.float32 or K.dtype == torch.float32 or V.dtype == torch.float32
    ):
        # Wide FP32 contractions exceed shared memory with the D128 key tile.
        tile_config = (32, 32, 4, 1)
    tuned_bf16 = Q.dtype == K.dtype == V.dtype == torch.bfloat16 and BLOCK_D <= 128 and BLOCK_DV <= 128
    if tuned_bf16:
        if T_q <= 64:
            tile_config = (64, 16, 4, 2)
        elif T_q <= 256:
            tile_config = (64 if D <= 64 else 32, 16, 4, 1)
        elif T_q <= 1024:
            tile_config = (64, 16, 4, 2) if D <= 64 else (32, 32, 4, 2)
        else:
            tile_config = (32, 64, 4, 3 if D <= 64 else 2)
    long_h100_d64 = (
        tuned_bf16 and D == D_v == 64 and T_q >= 8192 and T_k >= 512
        and _packed_attention_device_profile(device) == "H100"
    )
    if long_h100_d64:
        tile_config = (64, 64, 4, 1)
    if hopper:
        key_block = 64 if direct_dq and T_k <= 64 else hopper.BLOCK_K
        query_block = 32 if wide_hopper else hopper.BLOCK_Q
        tile_config = (query_block, key_block, 8, 1)
    # Each split owns one query head; tune partitions per head without changing
    # the fused computation. Fewer long-query partitions reduce finalizer traffic.
    query_splits = G * (1 if short else (min(8, 4 + host_cdiv(T_q, 2048)) if D >= 128 and T_q >= 4096 else 4))
    # Query/head producer parallelism is unchanged. Long sequences share one
    # FP32 KV accumulation partition; small workloads retain separate owners
    # so that no initialization/atomic stage is needed.
    # D64 at intermediate lengths does not amortize atomic initialization.
    # This tunes ownership partition counts, not the fused computation.
    if tuned_bf16 and D >= 128 and B > 1 and T_q >= 4096:
        query_splits = G * 5
    if tuned_bf16 and T_q > 4096:
        query_splits = G * 12
    if hopper:
        query_splits = G * hopper.QUERY_PARTS
    share_kv_parts = T_q >= 4096 and (D >= 128 or T_q >= 8192)
    kv_parts = 1 if share_kv_parts else query_splits
    decay_parts = query_splits // G if share_kv_parts else query_splits
    partial_count = max(kv_parts, decay_parts)
    allocate_partial_output = torch.empty if query_splits > 1 else torch.zeros
    # Finalization writes every dQ row. Direct dK/dV stores leave unused
    # packed capacity untouched, so those buffers start at zero.
    dQ = torch.empty(B, T_q, H, D, device=device, dtype=torch.float32 if output_dtypes is None else output_dtypes[0])
    dK = allocate_partial_output(B, T_k, H_k, D, device=device, dtype=torch.float32 if output_dtypes is None else output_dtypes[1])
    dV = allocate_partial_output(B, T_k, H_k, D_v, device=device, dtype=torch.float32 if output_dtypes is None else output_dtypes[2])

    shared_log = has_logf and log_cum.shape[-1] == H_k and G != 1
    merge_shared_log = shared_log and T_k > 1
    if has_logf:
        d_log_cum = (torch.empty if merge_shared_log else torch.zeros)(B, T_logf, H_k if merge_shared_log else H, device=device, dtype=torch.float32)
        sum_dp_k_buf = allocate_partial_output(BH, T_k * (2 if T_k == 1 else 1), device=device, dtype=torch.float32)
        d_log_cum, sum_dp_k_buf = _ensure_contiguous(d_log_cum, sum_dp_k_buf)
    else:
        d_log_cum = torch.empty((1, 1, 1), device=device, dtype=torch.float32)
        sum_dp_k_buf = torch.empty(1, device=device, dtype=torch.float32)

    key_tiles = host_cdiv(T_k, tile_config[1])
    key_parts = key_tiles if short else 8
    if T_q > 4096:
        key_parts = 16
    if tuned_bf16 and short:
        key_parts = 1
    if (tuned_bf16 and D == D_v == 128 and share_kv_parts and query_splits == G * 5
            and _packed_attention_device_profile(device) == "H100"):
        # Keep key slices short when five query partitions share dK and dV.
        key_parts = 36
    if long_h100_d64:
        # Keep one compiled partition count and trim the launch grid for
        # compact KV buffers. Larger buffers distribute live tiles at runtime.
        key_parts = 32
    else:
        key_parts = min(key_parts, host_next_power_of_2(max(1, key_tiles)))

    if hopper:
        key_parts = hopper.KEY_PARTS

    part_size = part_stride = 0
    target_k, target_v, target_p = dK, dV, sum_dp_k_buf
    if query_splits > 1:
        nk, nv, np = dK.numel(), dV.numel(), sum_dp_k_buf.numel()
        part_size = nk + nv + np
        # All arena rows use 16-element alignment, independent of key length.
        part_stride = host_cdiv(part_size, 16) * 16
        arena = torch.empty((partial_count, part_stride), device=device, dtype=torch.float32)
        target_k = arena[:, :nk].view(partial_count, *dK.shape)
        target_v = arena[:, nk:nk+nv].view(partial_count, *dV.shape)
        target_p = arena[:, nk+nv:part_size].view(partial_count, *sum_dp_k_buf.shape)
    if kv_parts < query_splits:
        init_grid = min(32, host_cdiv(T_k, 32))
        _initialize_partial_gradients[(B*H_k,kv_parts,init_grid)](
            target_k,target_v,n_valid,H_k,T_k,D,D_v,part_stride,
            *n_valid.stride(),init_grid,BLOCK=32,
            BD=host_next_power_of_2(D),
            BV=host_next_power_of_2(D_v),
            num_warps=4,
        )
    selected_meta = dict(BLOCK_D=BLOCK_D, BLOCK_DV=BLOCK_DV, KEY_SINGLE_TILE=T_k <= key_parts * tile_config[1])
    selected_meta.update(BLOCK_Q=tile_config[0], BLOCK_K=tile_config[1], num_warps=tile_config[2], num_stages=tile_config[3])
    # Put key partitions for the same query split adjacent to reuse Q and dO.
    query_fast = tuned_bf16 and D <= 64 and T_q >= 4096 and not long_h100_d64 and hopper is None
    selected_meta["QUERY_FAST"] = query_fast
    grid_key_parts = min(key_parts, key_tiles) if long_h100_d64 or hopper else key_parts
    grid_dk_dv = (query_splits, B * H_k, grid_key_parts) if query_fast else (grid_key_parts, B * H_k, query_splits)
    key_strides, valid_strides = key_idx.stride(), n_valid.stride()
    position_strides = q_pos_start.stride()
    pos_batch = position_strides[0]
    pos_head = position_strides[1] if len(position_strides) == 2 and q_pos_start.shape[1] != 1 else 0
    if hopper:
        q_desc, do_desc, dq_dst = hopper.descriptors(
            Q, grad_out, dQ if direct_dq else dq_parts, tail_q=tail_q, direct=direct_dq, block_q=query_block,
        )
        query_stops = None
        if has_logf and (wide_hopper or D == D_v == 64 and T_k >= 512) and abs(float(scaling)) <= 1.:
            nq, nk = host_cdiv(T_q, query_block), key_tiles
            spans = query_splits // G
            span = host_cdiv(nq, spans)
            q_bounds = torch.empty((BH, nq, 2), device=device, dtype=torch.float32)
            k_bounds = torch.empty((BH, nk, 2), device=device, dtype=torch.float32)
            query_stops = torch.empty((BH, spans, nk), device=device, dtype=torch.int32)
            shared_decay = log_cum.shape[-1] == H_k
            screen_heads = torch.empty(BH, device=device, dtype=torch.bool)
            _backward_screening_heads[(host_cdiv(BH, 64),)](
                log_cum, key_idx, n_valid, q_pos_start, screen_heads, BH, T_q, T_logf,
                log_cum.stride(), key_strides, valid_strides, (pos_batch, pos_head),
                H, G, shared_decay, key_block, 64, num_warps=2,
            )
            _backward_key_bounds[(nk, BH)](
                K, V, key_idx, n_valid, log_cum, k_bounds, screen_heads, T_k, T_logf, nk,
                K.stride(), V.stride(), key_strides, valid_strides, log_cum.stride(),
                H, G, shared_decay, key_block, D, num_warps=8,
            )
            _backward_query_bounds[(nq, BH)](
                Q, grad_out, saved_max, inv_sum, delta, grad_log_norm, log_cum, q_pos_start,
                q_bounds, k_bounds, screen_heads, T_q, T_logf, nq, nk, Q.stride(), grad_out.stride(), saved_max.stride(),
                delta.stride(), log_cum.stride(), (pos_batch, pos_head), H, G, shared_decay,
                query_block, D, host_next_power_of_2(nk), num_warps=4,
            )
            stop_key_tiles = 8
            _backward_query_stops[(host_cdiv(nk, stop_key_tiles), BH, spans)](
                q_bounds, k_bounds, query_stops, screen_heads, target_p, key_idx, n_valid, q_pos_start,
                nq, nk, span, T_q, T_k, part_stride, float(scaling),
                key_strides, valid_strides, (pos_batch, pos_head), H, G,
                query_block, key_block, spans, host_next_power_of_2(span), stop_key_tiles, num_warps=4,
            )
        hopper.packed_backward[grid_dk_dv](
            inv_sum, grad_log_norm, K, V, key_idx, q_pos_start, log_cum,
            target_k, target_v, target_p, saved_max, delta, n_valid,
            q_desc, do_desc, dq_dst, T_q, T_k, T_logf, float(scaling), part_stride,
            query_stops, key_tiles,
            K.stride(), V.stride(), key_strides, (pos_batch, pos_head), log_cum.stride(),
            dK.stride()[1:], dV.stride()[1:], saved_max.stride(), delta.stride(), valid_strides,
            HQ=H, HK=H_k, G=G, HAS_DECAY=has_logf,
            KV_DECAY=has_logf and log_cum.shape[-1] == H_k,
            SINGLE_KEY_TILE=selected_meta["KEY_SINGLE_TILE"], TAIL_Q=tail_q, DIRECT=direct_dq,
            BK=key_block, BQ=query_block, FEATURES=D, QUERY_SPANS=query_splits // G, KEY_SPANS=key_parts,
            num_warps=8, maxnreg=168,
        )
    else:
        _ark_bwd_dq_dk_dv[grid_dk_dv](
            inv_sum, grad_log_norm,
            Q, K, V, key_idx, q_pos_start, log_cum,
            grad_out, target_k, target_v,
            target_p,
            saved_max, delta,
            n_valid,
            B * H_k, H, T_q, T_k, D, D_v,
            *Q.stride(),
            *K.stride(),
            *V.stride(),
            *key_strides,
            pos_batch, pos_head,
            *log_cum.stride(),
            *grad_out.stride(),
            *dK.stride()[1:],
            *dV.stride()[1:],
            *saved_max.stride(),
            *delta.stride(),
            *valid_strides,
            float(scaling),
            T_logf,
            QUERY_SPLITS=query_splits,
            KV_PARTS=kv_parts,
            DECAY_PARTS=decay_parts,
            PART_STRIDE_BLOCKS=part_stride // 16,
            HK=H_k,
            G=G,
            HAS_LOGF=has_logf,
            KV_DECAY=has_logf and log_cum.shape[-1] == H_k,
            DQ_PART=dq_parts, KEY_PARTS=key_parts,
            WIDE_INDEX=any(t is not None and t.untyped_storage().nbytes() >= 2**31 for t in (Q,K,V,key_idx,q_pos_start,log_cum,grad_out,target_k,target_v,target_p,saved_max,delta,dq_parts)),
            **selected_meta,
        )
    # Small feature workloads retain enough blocks for copy bandwidth. Large
    # reductions prefetch one head group, preserving compensated sum order.
    small_features = D < 128 and T_q < 4096
    qblock = 1024 if small_features else 8192
    rblock = 256 if small_features else 1024
    merge_warps = 4 if small_features else 8
    fetch = (1 if T_q <= 64 else query_splits) if small_features else G
    if D >= 128 and 64 < T_q < 1024:
        qblock, rblock, merge_warps, fetch = 2048, 256, 4, query_splits
    if kv_parts < query_splits:
        qblock, rblock, merge_warps, fetch = 8192, 2048, 4, 1
    q_rows = max(1, qblock // host_next_power_of_2(D))
    q_blocks = 0 if direct_dq else host_cdiv(B * T_q * H, q_rows)
    finalize_blocks = (q_blocks + (host_cdiv(part_size, rblock) if part_size else 0)
                       + (host_cdiv(B * T_logf * H_k, 256) if merge_shared_log else 0))
    query_span = host_cdiv(host_cdiv(T_q, tile_config[0]), query_splits // G) * tile_config[0]
    # Keep the reciprocal's ABI signed i32 across the singleton boundary.
    key_reciprocal = -1 if T_k <= 1 else 0xFFFFFFFF // T_k
    query_reciprocal = -1 if query_span <= 1 else 0xFFFFFFFF // query_span
    _finalize_fused_backward[(finalize_blocks,)](
        dq_parts,dQ,d_log_cum,grad_log_norm,saved_max,q_pos_start,key_idx,n_valid,arena if part_stride else dq_parts,dK,dV,sum_dp_k_buf,
        B,T_q,T_k,H,H_k,D,D_v,T_logf,
        pos_batch,pos_head,
        *key_strides,*valid_strides,float(scaling),has_logf,tile_config[0],query_splits,qblock,part_stride,
        key_reciprocal, query_reciprocal, rblock,fetch,KV_PARTS=kv_parts, DECAY_PARTS=decay_parts, SHARED_LOG=shared_log,
        WIDE_TIME=max(B * H * T_k + rblock, T_q + tile_config[0] * query_splits) >= 2**32,
        num_warps=merge_warps, HEAD_DQ=hopper is not None, TAIL_DQ=tail_q, SKIP_DQ=direct_dq,
    )
    assert_finite("bwd_kernel_dk_dv", "dK", dK, kind="output")
    assert_finite("bwd_kernel_dk_dv", "dV", dV, kind="output")
    # GQA heads are accumulated inside the kernel; dK/dV remain KV-head wide.

    if has_logf:
        BLOCK = 256
        grid_scatter = (host_cdiv(T_k, BLOCK), BH)
        _bwd_forget_gate_scatter_atomic[grid_scatter](
            d_log_cum, key_idx, sum_dp_k_buf,
            BH, H, T_logf, T_k,
            d_log_cum.stride(0), d_log_cum.stride(1), d_log_cum.stride(2),
            BLOCK=BLOCK, G=G,
            KIB=key_strides[0], KIT=key_strides[1], KIH=key_strides[2],
            SHARED_LOG=shared_log,
            N_VALID=n_valid, GRAD_LOG=grad_log_norm, ROW_MAX=saved_max, Q_POS_START=q_pos_start,
            T_Q=T_q, NVB=valid_strides[0], NVH=valid_strides[1],
            QPB=pos_batch, QPH=pos_head,
        )
        assert_finite("bwd_forget_gate_scatter_atomic", "d_log_cum", d_log_cum, kind="output")
        # Preserve the singleton query-reduction residual through the final
        # shared-head reduction; other rows use the existing accumulation.
        if merge_shared_log:
            d_log_cum_out = d_log_cum
        elif log_cum.shape[-1] == H_k and G != 1:
            if T_k == 1:
                d_log_cum_out = torch.empty((B, T_logf, H_k), device=device, dtype=torch.float32)
                _shared_decay_sum[(host_cdiv(B * T_logf * H_k, 64),)](
                    d_log_cum, d_log_cum_out, key_idx, sum_dp_k_buf,
                    B * T_logf * H_k, T_logf, H_k, B, G, host_next_power_of_2(G), 64,
                    key_idx.stride(0), key_idx.stride(2),
                )
            else:
                d_log_cum_out = d_log_cum.view(B, T_logf, H_k, G).sum(-1)
        else:
            d_log_cum_out = d_log_cum
    else:
        d_log_cum_out = None

    return dQ, dK, dV, d_log_cum_out





def _shape_check(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    key_idx: torch.Tensor | None = None,
    q_pos_start: torch.Tensor | None = None,
    logf: torch.Tensor | None = None,
    c: torch.Tensor | None = None,
    logf_cumsum: torch.Tensor | None = None,
) -> None:
    """
    Validate tensor shapes for packed_causal_attention.

    Args:
        Q: (B, T_q, H, D) query tensor
        K: (B, T_k, H_kv, D) key tensor
        V: (B, T_k, H_kv, D_v) value tensor, aligned with K
        key_idx: (B, T_k, H_kv) absolute time indices for keys, or None
        q_pos_start: (B,) shared position, or (B, H) per-head positions, or None
        logf: (B, T_logf, H) optional log forgetting factors, or None
        c: (B, T_k, H_kv) optional multiplicative factors per key, or None
        logf_cumsum: (B, T_logf, H) or (B, T_logf, H_kv) cumulative log decay, or None
    """
    # Basic tensor rank checks
    assert Q.ndim == 4, f"Q must be 4D, got {Q.ndim}D"
    assert K.ndim == 4, f"K must be 4D, got {K.ndim}D"
    assert V.ndim == 4, f"V must be 4D, got {V.ndim}D"

    B_q, _, H_q, D_q = Q.shape
    B_k, T_k, H_k, D_k = K.shape
    B_v, _, H_v, _ = V.shape

    # Batch size consistency
    assert B_q == B_k == B_v, f"Batch sizes must match: Q={B_q}, K={B_k}, V={B_v}"

    # Head dimension consistency
    assert H_k == H_v, f"K/V head dims must match: H_k={H_k}, H_v={H_v}"
    assert H_q % H_k == 0, f"Q heads ({H_q}) must be divisible by KV heads ({H_k})"

    # Query/key feature dimension consistency
    assert D_q == D_k, f"Q and K feature dims must match: D_q={D_q}, D_k={D_k}"

    # key_idx shape check
    if key_idx is not None:
        assert key_idx.ndim == 3, f"key_idx must be 3D, got {key_idx.ndim}D"
        B_idx, T_idx, H_idx = key_idx.shape
        assert B_idx == B_q, f"key_idx batch size must match Q: {B_idx} != {B_q}"
        assert T_idx == T_k, f"key_idx sequence length must match K: {T_idx} != {T_k}"
        assert H_idx == H_k, f"key_idx head dim must match KV heads: {H_idx} != {H_k}"

    # q_pos_start shape check
    if q_pos_start is not None:
        assert q_pos_start.ndim in (1, 2), "q_pos_start must be [B] or [B,Hq]"
        B_pos = q_pos_start.shape[0]
        H_pos = H_q if q_pos_start.ndim == 1 else q_pos_start.shape[1]
        assert B_pos == B_q, f"q_pos_start batch size must match Q: {B_pos} != {B_q}"
        assert H_pos in (1, H_q), f"q_pos_start head dim must match Q: {H_pos} != {H_q}"

    # logf shape check (note: T_logf may differ from T_k)
    if logf is not None:
        assert logf.ndim == 3, f"logf must be 3D, got {logf.ndim}D"
        B_logf, T_logf, H_logf = logf.shape
        assert B_logf == B_q, f"logf batch size must match Q: {B_logf} != {B_q}"
        assert H_logf == H_q, f"logf head dim must match Q: {H_logf} != {H_q}"
        # T_logf must exceed the last query index q_pos_start + T_q - 1.

    # c shape check
    if c is not None:
        assert c.ndim == 3, f"c must be 3D, got {c.ndim}D"
        B_c, T_c, H_c = c.shape
        assert B_c == B_q, f"c batch size must match Q: {B_c} != {B_q}"
        assert T_c == T_k, f"c sequence length must match K: {T_c} != {T_k}"
        assert H_c == H_k, f"c head dim must match KV heads: {H_c} != {H_k}"

    # logf_cumsum shape check (must match logf shape if logf is provided)
    if logf_cumsum is not None:
        assert logf_cumsum.ndim == 3, f"logf_cumsum must be 3D, got {logf_cumsum.ndim}D"
        B_cum, T_cum, H_cum = logf_cumsum.shape
        assert B_cum == B_q, f"logf_cumsum batch size must match Q: {B_cum} != {B_q}"
        assert H_cum in (H_q, H_k), f"logf_cumsum head dim must match Q or KV: {H_cum} not in ({H_q}, {H_k})"
        if logf is not None:
            assert T_cum == T_logf, f"logf_cumsum sequence length must match logf: {T_cum} != {T_logf}"


def packed_causal_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    key_idx: torch.Tensor | None = None,
    q_pos_start: torch.Tensor | None = None,
    logf: torch.Tensor | None = None,
    c: torch.Tensor | None = None,
    scaling: float = 1.0,
    *,
    n_valid: torch.Tensor | None = None,
    logf_cumsum: torch.Tensor | None = None,
    causal_counts: torch.Tensor | None = None,
    packed_log_cum: torch.Tensor | None = None,
):
    """
    Attend from dense queries to packed, causally indexed keys and values.

    Optional forgetting decay follows the keys' original absolute positions.
    Query and retained-key lengths may differ; no tall-matrix shape is required.

    Backward accumulates dQ with FP32 atomics, so its last bits may vary
    between calls. Numerical accuracy is preserved, but bitwise repeatability
    of dQ is not guaranteed. dK/dV and decay use deterministic reductions.

    Args:
        Q: (B, T_q, H, D) queries.
        K: (B, T_k, H_k, D) keys (H_k can be H or KV-heads).
        V: (B, T_k, H_k, D_v) values.
            Q, K, and V must share a dtype. BF16 and FP16 use their native
            tensor-core input precision; FP32 uses TF32x3 dot products.
        key_idx: (B, T_k, H_k) absolute time indices for keys, or -1 for padding.
            Without indices or compression input, keys use positions 0 through T_k - 1.
        q_pos_start: (B,) or (B, 1) shared, or (B, H) independent absolute index of query position 0.
        logf: (B, T_logf, H) log forgetting factors over absolute timeline (optional).
        c: (B, T_k, H_k) multiplicative factors per key (used for compression when key_idx is None).
        scaling: attention scaling factor.
        causal_counts: Optional precomputed causal key counts [B,Tq,Hkv] or [B,Tq,Hq].
            Must correspond exactly to key_idx and q_pos_start.
        packed_log_cum: Optional gather of logf_cumsum at key_idx [B,Tk,Hlog].
            If omitted, it is gathered even when causal_counts are supplied.
            Derived metadata only: its gradients are attributed to logf_cumsum.
        n_valid: (B, H_k) or (B, H) count of valid keys per head.
    Returns:
        out: (B, T_q, H, D_v) attention output, BF16 for BF16 inputs and FP32 otherwise.
        log_norm: (B, T_q, H) log normalizers.

    Assumptions:
        - max(key_idx_valid) <= q_pos_start + T_q - 1 (no future keys relative to last query)
        - T_logf > q_pos_start + T_q - 1 (logf must cover all query times)
        - key_idx < T_logf when logf is provided
        - key_idx[:, :n_valid] is a packed, sorted valid prefix per KV head; padding is only allowed after n_valid.
    """
    B_k, T_k, H_k, _ = K.shape

    _validate_packed_attention_qkv_dtypes(Q, K, V)
    _shape_check(Q, K, V, key_idx, q_pos_start, logf, c, logf_cumsum)

    # Check that at least one of logf or logf_cumsum is None
    assert (logf is None) or (logf_cumsum is None), \
        "Cannot provide both logf and logf_cumsum; at least one must be None"

    if key_idx is None and c is not None:
        K, V, key_idx, n_valid = compress_kv(K, V, c < 0.0)
    elif key_idx is None:
        key_idx = torch.arange(T_k, device=K.device, dtype=torch.int32).view(1, T_k, 1).expand(B_k, T_k, H_k)

    # Keep public layout B,T,H,* end-to-end.
    if logf is not None:
        logf_cumsum = sequence_cumsum(logf)
    elif logf_cumsum is not None:
        logf_cumsum = logf_cumsum.to(torch.float32)
    else:
        logf_cumsum = None

    # Dispatch through torch.library custom ops, which remain opaque to Dynamo.
    return _apply_packed_causal_attention(
        Q, K, V, q_pos_start, logf_cumsum, scaling, key_idx, n_valid=n_valid,
        causal_counts=causal_counts, packed_log_cum=packed_log_cum
    )
