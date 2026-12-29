"""Compensated matrix backward for the matrix prefill forward."""

from __future__ import annotations

import math

import torch
import triton
from triton.tools.tensor_descriptor import TensorDescriptor

from fla.utils import host_cdiv

from . import chunk_bwd_kernels as kernels
from .prefill_types import BackwardWorkspaces, GradientNeeds, PrefillWorkspaces


_PRECISE_VALUE_PIPE = 2
_VALUE_GRAD_TILE = (128, 8)
_SCORE_GRAD_TILE = (64, 32, 4)
_BOUNDARY_GRAD_TILE = (8, 2)
_BWD_PIPE_STAGES = 3
_SUMMARY_PIPE_STAGES = 2
_SUMMARY_MEAN_TILE = (64, 64, 4)
_LOCAL_SCORE_DEPTH = 128
_GRADIENT_STORE_TILE = (16, 1024, 4)
_SUMMARY_GRAD_TILE = (64, 32, 4)


def prepare_matrix_backward(q, k, value, route, aux: PrefillWorkspaces, gate, blend=None) -> BackwardWorkspaces:
    """Recompute FP32 derivative operands; never called by forward.

    BF16 numerator rounding in the frozen forward is suitable for its output,
    but must not become a cancellation error in normalized-weight gradients.
    Reconstruct the mathematical mean for the VJP in FP32, as attention
    backward commonly recomputes probabilities instead of differentiating
    rounded storage values. No FP64 arithmetic or forward mutation is used.
    """
    bm = aux.boundary_mean
    bl = aux.boundary_log_mass
    lm = aux.local_mean
    ll = aux.local_log_mass
    p = aux.decay_prefix
    e = aux.decay_epoch
    cd = aux.chunk_decay
    B, T, HQ, D = q.shape
    HS, DV = k.shape[2], value.shape[-1]
    n = T // 64
    scores = aux.log_scores
    prob = q.new_empty(0)
    if T > 64:
        prefix_low = torch.empty_like(p, dtype=torch.float32)
        kernels._prefix_residual[(n, B * HS)](p, prefix_low, gate, T, HS, num_warps=1)
        prob, ll = kernels.chunk_log_state_bwd_summary_probability(
            k, route, p, e, prefix_low
        )
        # Reconstruct centered state means only for backward. The forward states
        # and their cache ownership are never modified.
        from .chunk_fwd import vector_state_scan_kernel

        lm = torch.empty((B, T // 64, HS, D, DV), device=q.device, dtype=torch.float32)
        bm = torch.empty_like(lm)
        reconstructed_log = torch.empty((B, T // 64, HS, D), device=q.device, dtype=torch.float32)
        f_tile, value_tile, sum_warps = _SUMMARY_MEAN_TILE
        f_tile = min(max(16,triton.next_power_of_2(D)), f_tile)
        value_tile = min(max(16,triton.next_power_of_2(DV)), value_tile)
        kernels._backward_summary_mean[(host_cdiv(D,f_tile)*host_cdiv(DV,value_tile),T//64,B*HS)](
            prob,value,lm,T,HS,D,DV,f_tile,value_tile,num_warps=sum_warps,PREC="tf32x3",
            ValueScale=blend.value_exponent if blend is not None and value.dtype == torch.bfloat16 else None,
        )
        vector_state_scan_kernel[(D, 1, B * HS)](
            lm,
            ll,
            cd,
            bm,
            reconstructed_log,
            None,
            None,
            None,
            T,
            H=HS,
            D=D,
            V=DV,
            BT=64,
            BD=1,
            BV=triton.next_power_of_2(DV),
            num_warps=kernels._STATE_SCAN_WARPS,
        )
        bl = reconstructed_log
    la, bw, shift, den, offset = kernels._recompute_readout_statistics(
        q, gate, scores, p, e, bl, blend,
    )
    return BackwardWorkspaces(
        PrefillWorkspaces(bm, bl, lm, ll, p, e, cd, scores),
        shift, den, prob, la, bw, offset,
    )


@torch.no_grad()
def chunk_log_state_gla_bwd(
    k_log: torch.Tensor,
    value: torch.Tensor,
    route: torch.Tensor,
    auxiliaries: BackwardWorkspaces,
    grad_mean: torch.Tensor,
    grad_log_mass: torch.Tensor | None = None,
    *,
    q_log: torch.Tensor,
    raw_gate: torch.Tensor,
    scale: float = 1.0,
    attention_mean=None,
    attention_log=None,
    attention_grad_log=None,
    attention_output_grad=None,
    original_value=None,
    value_exponent=None,
    linear_weight=None,
    fp32_values: bool = False,
    storage_dtypes=None,
    needs: GradientNeeds = GradientNeeds(),
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Run the matrix VJP using workspaces reconstructed for this forward."""
    q = q_log.contiguous()
    k = k_log.contiguous()
    value = value.contiguous()
    route = route.contiguous()
    gate = raw_gate.contiguous()
    aux = auxiliaries
    u = grad_mean.contiguous()
    grad_log = grad_log_mass.contiguous() if grad_log_mass is not None else None
    need_q, need_k = needs.q_log, needs.k_log
    need_v, need_gate = needs.value, needs.gate
    bm = aux.states.boundary_mean
    bl = aux.states.boundary_log_mass
    lm = aux.states.local_mean
    ll = aux.states.local_log_mass
    p = aux.states.decay_prefix
    e = aux.states.decay_epoch
    cd = aux.states.chunk_decay
    row_shift = aux.row_shift
    row_den = aux.row_denominator
    la = aux.readout_weights
    B, T, HQ, D = q.shape
    HS = k.shape[2]
    V = value.shape[-1]
    q_dtype, k_dtype, v_dtype = storage_dtypes if storage_dtypes is not None else (torch.float32,) * 3
    bf16_inputs = q_dtype == k_dtype == v_dtype == u.dtype == torch.bfloat16
    bf16_features = q_dtype == k_dtype == v_dtype == torch.bfloat16
    # The history operand is the difference between a running mean and
    # an anchor. Rounding that difference to BF16 corrupts small dQ terms.
    G = HQ // HS
    N = T // 64
    need_boundary = N > 1 and (need_k or need_v or need_gate)
    value_scale=value_exponent if value.dtype == torch.bfloat16 else None
    # H100 D128 schedules reduce live accumulator pressure without changing
    # contraction precision. Single-chunk launches keep the smaller block.
    hopper_d128 = D == 128 and torch.cuda.get_device_capability(q.device) == (9, 0)
    value_query_tile = 32 if hopper_d128 and V >= 64 else 64
    # These coupled workspace kernels retain their original outputs and fused
    # arithmetic. Dropping individual stores changes compiler contraction.
    need_scores = need_q or need_k or need_gate or need_boundary or attention_grad_log is not None
    dq = torch.empty_like(q, dtype=torch.float32) if need_scores else None
    dvpart = torch.empty((B, T, HS, V), device=q.device, dtype=torch.float32) if need_v else None
    pu = (
        torch.empty((B, N, HS, D, V), device=q.device, dtype=torch.float32)
        if need_boundary
        else None
    )
    pr = torch.empty((B, N, HQ, 64 // _BOUNDARY_GRAD_TILE[0], D), device=q.device, dtype=torch.float32) if need_scores else None
    s = torch.empty_like(la, dtype=torch.float32) if need_scores else None
    if need_v or need_boundary:
        raw_u = bf16_inputs and linear_weight is not None
        # The FP32 cotangent retains its original tensor-core tile and pipeline.
        value_tile, value_warps = _VALUE_GRAD_TILE if raw_u else (64, 4)
        value_tile = max(16, min(triton.next_power_of_2(V), value_tile))
        feature_tile = max(16, triton.next_power_of_2(D))
        value_stages = _BWD_PIPE_STAGES if raw_u else 0
        if feature_tile > 128:
            value_stages = min(value_stages, 2)
        compile_stages = _PRECISE_VALUE_PIPE if raw_u else 3
        tiles = host_cdiv(V, value_tile)
        value_grid = (tiles, N, B * HS) if raw_u else (N, B * HS, tiles)
        kernels.chunk_log_state_bwd_kernel_dv_boundary[value_grid](
            la, u, dvpart, pu, row_den, T, HQ, HS, D, V, feature_tile, value_tile,
            FP32_VALUES=fp32_values, WORK=aux.boundary_weights, PIPE=value_stages,
            RAW_U=raw_u, LW=linear_weight, Exp=value_exponent,
            num_warps=value_warps, num_stages=compile_stages,
        )
    boundary_q, boundary_warps = _BOUNDARY_GRAD_TILE
    boundary_parts = 64 // boundary_q
    dgpart = torch.empty((B, N, HQ, boundary_parts, 64), device=q.device, dtype=torch.float32) if need_scores else None
    if need_scores:
        if attention_mean is not None and attention_grad_log is None:
            attention_grad_log = torch.empty_like(row_shift)
        score_q, score_k, score_warps = _SCORE_GRAD_TILE
        uv = vv = hv = None
        score_tma = all(kernels._supports_tma(x) for x in (u,value,bm))
        if score_tma:
            uv = TensorDescriptor.from_tensor(u,[1,score_q,1,score_k])
            vv = TensorDescriptor.from_tensor(value,[1,64,1,score_k])
            hv = TensorDescriptor.from_tensor(bm,[1,1,1,max(16,triton.next_power_of_2(D)),score_k])
        local_bf16 = (
            linear_weight is not None
            and original_value is not None and original_value.dtype == u.dtype == torch.bfloat16
        )
        raw_depth=min(_LOCAL_SCORE_DEPTH,max(16,triton.next_power_of_2(V)))
        raw_tma = local_bf16 and kernels._supports_tma(original_value) and kernels._supports_tma(u)
        raw_vv=TensorDescriptor.from_tensor(original_value,[1,64,1,raw_depth]) if raw_tma else None
        raw_gg=TensorDescriptor.from_tensor(u,[1,score_q,1,raw_depth]) if raw_tma else None
        kernels._dA_contract[(N,B*HQ,64//score_q)](
            u,value,bm,s,dq,T,HQ,HS,D,V,score_q,max(16,triton.next_power_of_2(D)),score_k,
            USE_TMA=score_tma, PREC="tf32x3", UV=uv, VV=vv, HV=hv, PIPE=_BWD_PIPE_STAGES if bf16_inputs else 2, num_warps=score_warps, LW=linear_weight, Exp=value_exponent, RawValue=raw_vv, RawAnchor=original_value if local_bf16 else None,RawGrad=raw_gg,RawDepth=raw_depth,ValueScale=value_scale,DIRECT_ACC=bf16_inputs,
        )
        kernels.chunk_log_state_bwd_kernel_dA_boundary[(N, B * HQ, boundary_parts)](
            value,
            s,
            e,
            dq,
            pr,
            la,
            gate,
            dgpart,
            row_shift,
            row_den,
            grad_log,
            attention_mean,
            attention_log,
            attention_grad_log,
            math.log(scale),
            D,
            max(16, triton.next_power_of_2(D)),
            T,
            HQ,
            HS,
            V,
            max(16, triton.next_power_of_2(V)),
            boundary_q,
            num_warps=boundary_warps, WORK=aux.boundary_weights,
            Exponent=value_exponent, OutputGrad=attention_output_grad, ValueScale=value_scale,
        )
    dqout = torch.empty_like(dq, dtype=q_dtype) if need_q else None
    kp = torch.empty_like(q, dtype=torch.float32) if need_k else None
    if need_q or need_k:
        # Keep the same product rounding when only one gradient is requested.
        kernels._diagonal_dqk[(4, N, B * HQ)](
            q, k, aux.query_offset, aux.states.log_scores, s, dq if need_q else None, kp, T, HQ, HS, D, triton.next_power_of_2(D),
            attention_grad_log if attention_mean is not None else grad_log, attention_mean is not None,
            num_warps=min(8, max(1, triton.next_power_of_2(D) // 32)),
            enable_fp_fusion=False,
        )
        tiles = B * N * HS * 3
        rows = 2 + (17 if need_q else 0) + (16 if need_k else 0)
        factors = q.new_empty((tiles, rows, D), dtype=torch.float32)
        kernels._query_key_factors_kernel[(tiles,)](
            k, route, gate, e, factors, T, HS, D, rows, need_q, need_k,
            num_warps=min(8, max(1, D // 64)),
        )
        for is_query, dest in ((True, dq if need_q else None), (False, kp)):
            if dest is not None:
                # Adjacent chunks reuse the same head layout within each triangular tile.
                kernels._lower_dqk[(N, B * HQ, 3)](
                    q, k, aux.query_offset, factors, s, dest, T, HQ, HS, D, is_query, rows,
                    num_warps=min(8, max(1, D // 64)), num_stages=1,
                )
    dvs = None
    dg = None
    scalar = None
    dk = torch.empty_like(k,dtype=k_dtype) if need_k else None
    # A single chunk has no later output depending on its final state. The
    # public final state is nondifferentiable, so its adjoint is identically zero.
    if need_boundary:
        local_bar_mean, local_bar_center, transition_gate = (
            kernels.chunk_log_state_bwd_boundary(bm, bl, lm, ll, cd, pu, pr)
        )
        prob = aux.summary_probability
        if need_k or need_gate:
            scalar = torch.empty_like(prob, dtype=torch.float32)
            sum_f, sum_k, sum_w = _SUMMARY_GRAD_TILE
            uv = vv = None
            if kernels._supports_tma(local_bar_mean) and kernels._supports_tma(value):
                uv = TensorDescriptor.from_tensor(local_bar_mean,[1,1,1,sum_f,sum_k])
                vv = TensorDescriptor.from_tensor(value,[1,64,1,sum_k])
            kernels.chunk_log_state_bwd_kernel_summary_dk[(host_cdiv(D, sum_f) * B * N * HS,)](
                local_bar_mean,
                local_bar_center,
                value,
                prob,
                scalar,
                T,
                HS,
                D,
                V,
                sum_f,
                VK=sum_k, UV=uv, VV=vv, PIPE=_SUMMARY_PIPE_STAGES, PREC="tf32x3", num_warps=sum_w, ValueScale=value_scale,
            )

        if need_v:
            dvs = torch.empty_like(value, dtype=torch.float32)
            kernels.chunk_log_state_bwd_kernel_dv[(host_cdiv(V, 64) * host_cdiv(64, value_query_tile) * B * N * HS,)](
                prob,
                local_bar_mean,
                dvs,
                T,
                H=HS,
                D=D,
                V=V,
                BT=64,
                BQ=value_query_tile,
                BD=max(16, triton.next_power_of_2(D)),
                BV=64, PREC="bf16" if bf16_features else "ieee",
                num_warps=4,
            )
    if need_q or need_k:
        query_rows, key_elements, store_warps = _GRADIENT_STORE_TILE
        kernels.chunk_log_state_bwd_kernel_reduce_dqk[
            ((host_cdiv(B * T * HQ, query_rows) if need_q else 0) + (host_cdiv(B * T * HS * D, key_elements) if need_k else 0),)
        ](
            q,
            attention_grad_log if attention_mean is not None else grad_log,
            attention_mean is not None,
            kp,
            dq,
            scalar,
            dqout,
            dk,
            T,
            HQ,
            HS,
            D,
            B,
            key_elements,
            triton.next_power_of_2(D),
            query_rows,
            num_warps=store_warps,
            enable_fp_fusion=False,
        )
    dq = dqout
    dv = None
    if need_v:
        dv = torch.empty_like(value, dtype=v_dtype)
        kernels._finalize_value_gradient[(host_cdiv(dv.numel(),256),)](
            dvpart, dvs, value_exponent, dv, dv.numel(), T, HS, V, 256, num_warps=4,
        )
    if need_gate:
        # Preserve the existing single-chunk view layout; multi-chunk gradients
        # are contiguous, with every destination written directly by the kernel.
        strides = (T * HS, 1, 64) if N == 1 else (T * HS, HS, 1)
        dg = torch.empty_strided((B, T, HS), strides, device=q.device, dtype=torch.float32)
        kernels._finalize_gate_gradient[(N, B * HS)](
            dgpart, scalar if need_boundary else None,
            transition_gate if need_boundary else None, cd, dg,
            T, HS, G, D, max(16, triton.next_power_of_2(D)),
            strides[1], strides[2], boundary_parts, num_warps=4,
        )
    return dq, dk, dv, dg
