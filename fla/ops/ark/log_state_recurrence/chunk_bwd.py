"""Compensated matrix backward for the matrix prefill forward."""

from __future__ import annotations

import math

import torch
import triton
from triton.tools.tensor_descriptor import TensorDescriptor

from fla.utils import host_cdiv

from . import chunk_bwd_kernels as kernels
from .chunk_bwd_common import chunk_log_state_bwd_kernel_dv
from .prefill_types import BackwardWorkspaces, GradientNeeds, PrefillWorkspaces


_PRECISE_VALUE_PIPE = 2
_VALUE_GRAD_TILE = (128, 8)
_SCORE_GRAD_TILE = (64, 32, 4)
_BOUNDARY_GRAD_TILE = (16, 4)
_QK_GRAD_PRECISION = 'tf32'
_LOCAL_DV_PRECISION = 'tf32x3'
_PAIR_SCORE_PRECISION = 'bf16x6'
_SCORE_FEED = (True, 'tf32x3')
_BWD_PIPE_STAGES = (3, 3)
_VALUE_NORMALIZE_COTANGENT = True
_RAW_VALUE_ADJOINT = (True, 'bf16')
_REUSE_QUERY_PROBABILITY = True
_SUMMARY_COTANGENT_SCHEDULE = (True, 2, 'tf32', 'ieee')
_KEY_ADJOINT_SCHEDULE = (64, 128, 4, 0)
_SUMMARY_MEAN_TILE = (64, 64, 4)
_SUMMARY_MATMUL_PRECISION = 'tf32x3'
_BF16_DOT_PRECISIONS = ('bf16', 'bf16x3', 'bf16x3')
_BF16_STATE_ADJOINT_PRECISION = 'bf16'
_LOCAL_BF16_SCORE = True
_LOCAL_SCORE_DEPTH = 128
_VALUE_TILE_FIRST = True
_COMMON_DQ_ROWS = 64
_GRADIENT_STORE_TILE = (16, 1024, 4)
_SUMMARY_GRAD_TILE = (64, 32, 4)


def prepare_matrix_backward(q, k, value, route, aux: PrefillWorkspaces, gate, blend=None, forward_mass=None, *, bf16_inputs=False) -> BackwardWorkspaces:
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
    # Short jobs can run the existing dense task grid with a per-row exact
    # scale. This saves compaction and the second query-scale launch.
    pack_pairs = not (bf16_inputs and B * T <= 512)
    if not pack_pairs:
        forward_mass = None
    # Keep backward arithmetic FP32 even though forward saves FP64 prefixes.
    # Prefix loads round in-kernel, avoiding a converted full-size workspace.
    prefix_low = torch.empty_like(p, dtype=torch.float32)
    n = T // 64
    arena_stride=host_cdiv(n*(HQ*(384*D+160)+HS*129*D),64)*64
    arena=torch.empty((B,arena_stride),device=q.device,dtype=torch.float32)
    key_safe = torch.empty((B,n,HS),device=q.device,dtype=torch.int32)
    kernels._row_key_statistics[(n,B*HS)](k,route,p,prefix_low,e,key_safe,T,HS,D,max(16,triton.next_power_of_2(D)),num_warps=4,WORK=arena,HQ=HQ,G=gate,STORE_PREFIX=forward_mass is None)
    key_statistics = (arena, key_safe)
    prob = q.new_empty(0)
    if T > 64:
        prob, ll = kernels.chunk_log_state_bwd_summary_probability(
            k, route, p, e, prefix_low
        )
    # Reconstruct centered state means only for backward. The forward states
    # and their cache ownership are never modified.
    if T > 64:
        from .chunk_fwd import chunk_log_state_fwd_kernel_h

        lm = torch.empty((B, T // 64, HS, D, DV), device=q.device, dtype=torch.float32)
        bm = torch.empty_like(lm)
        reconstructed_log = torch.empty((B, T // 64, HS, D), device=q.device, dtype=torch.float32)
        f_tile, value_tile, sum_warps = _SUMMARY_MEAN_TILE
        f_tile = min(max(16,triton.next_power_of_2(D)), f_tile)
        value_tile = min(max(16,triton.next_power_of_2(DV)), value_tile)
        summary_precision = _BF16_DOT_PRECISIONS[2] if bf16_inputs else None
        kernels._backward_summary_mean[(host_cdiv(D,f_tile)*host_cdiv(DV,value_tile),T//64,B*HS)](
            prob,value,lm,T,HS,D,DV,f_tile,value_tile,num_warps=sum_warps,PREC=summary_precision or _SUMMARY_MATMUL_PRECISION,
            ValueScale=blend.value_exponent if blend is not None and value.dtype == torch.bfloat16 else None,
        )
        chunk_log_state_fwd_kernel_h[(D, 1, B * HS)](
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
            BV=triton.next_power_of_2(DV),
            num_warps=kernels._STATE_SCAN_WARPS[1],
        )
        bl = reconstructed_log
    la, shift, den, arena, flags, packed = kernels._recompute_readout_statistics(
        q, k, route, p, e, bl, prefix_low, key_statistics, blend,
        forward_mass, blend.log_scale if blend else 0.0,
        pair_precision=_PAIR_SCORE_PRECISION if bf16_inputs else "nine",
        pack_pairs=pack_pairs,
    )
    return BackwardWorkspaces(
        PrefillWorkspaces(bm, bl, lm, ll, p, e, cd),
        shift, den, prob, prefix_low, la, arena, flags, packed,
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
    linear_log: torch.Tensor,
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
    z = linear_log.contiguous()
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
    prefix_low = aux.prefix_low
    la = aux.readout_weights
    B, T, HQ, D = q.shape
    HS = k.shape[2]
    V = value.shape[-1]
    q_dtype, k_dtype, v_dtype = storage_dtypes if storage_dtypes is not None else (torch.float32,) * 3
    bf16_inputs = q_dtype == k_dtype == v_dtype == u.dtype == torch.bfloat16
    bf16_features = q_dtype == k_dtype == v_dtype == torch.bfloat16
    qk_precision = (_BF16_DOT_PRECISIONS[0] if bf16_features else None) or _QK_GRAD_PRECISION
    da_precision = (_BF16_DOT_PRECISIONS[1] if bf16_features else None) or _SCORE_FEED[1]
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
        raw_u, raw_value_precision = _RAW_VALUE_ADJOINT
        raw_u = raw_u and bf16_inputs and linear_weight is not None
        # The FP32 cotangent retains its original tensor-core tile and pipeline.
        value_tile, value_warps = _VALUE_GRAD_TILE if raw_u else (64, 4)
        value_tile = max(16, min(triton.next_power_of_2(V), value_tile))
        feature_tile = max(16, triton.next_power_of_2(D))
        value_stages = _BWD_PIPE_STAGES[0] if raw_u else 0
        if feature_tile > 128:
            value_stages = min(value_stages, 2)
        compile_stages = _PRECISE_VALUE_PIPE if raw_u else 3
        tiles = host_cdiv(V, value_tile)
        value_grid = (tiles,N,B*HS) if _VALUE_TILE_FIRST and raw_u else (N,B*HS,tiles)
        kernels.chunk_log_state_bwd_kernel_dv_boundary[value_grid](
            la,u,dvpart,pu,row_den,T,HQ,HS,D,V,
            feature_tile,value_tile,FP32_VALUES=fp32_values,num_warps=value_warps,
            WORK=aux.readout_arena,DV_PRECISION=raw_value_precision if raw_u else _LOCAL_DV_PRECISION,
            PIPE=value_stages, NORMALIZE_U=_VALUE_NORMALIZE_COTANGENT and not raw_u,RAW_U=raw_u,STATE_PREC=_BF16_STATE_ADJOINT_PRECISION if raw_u else 'tf32x3',
            num_stages=compile_stages,LW=linear_weight,Exp=value_exponent,TILE_FIRST=_VALUE_TILE_FIRST and raw_u,
        )
    boundary_q, boundary_warps = _BOUNDARY_GRAD_TILE
    boundary_parts = 64 // boundary_q
    dgpart = torch.empty((B, N, HQ, boundary_parts, 64), device=q.device, dtype=torch.float32) if need_scores else None
    if need_scores:
        if attention_mean is not None and attention_grad_log is None:
            attention_grad_log = torch.empty_like(z)
        score_q, score_k, score_warps = _SCORE_GRAD_TILE
        uv = vv = hv = None
        score_tma = _SCORE_FEED[0] and all(kernels._supports_tma(x) for x in (u,value,bm))
        if score_tma:
            uv = TensorDescriptor.from_tensor(u,[1,score_q,1,score_k])
            vv = TensorDescriptor.from_tensor(value,[1,64,1,score_k])
            hv = TensorDescriptor.from_tensor(bm,[1,1,1,max(16,triton.next_power_of_2(D)),score_k])
        local_bf16 = (
            _LOCAL_BF16_SCORE and linear_weight is not None
            and original_value is not None and original_value.dtype == u.dtype == torch.bfloat16
        )
        raw_depth=min(_LOCAL_SCORE_DEPTH,max(16,triton.next_power_of_2(V)))
        raw_tma = local_bf16 and _SCORE_FEED[0] and kernels._supports_tma(original_value) and kernels._supports_tma(u)
        raw_vv=TensorDescriptor.from_tensor(original_value,[1,64,1,raw_depth]) if raw_tma else None
        raw_gg=TensorDescriptor.from_tensor(u,[1,score_q,1,raw_depth]) if raw_tma else None
        kernels._dA_contract[(N,B*HQ,64//score_q)](
            u,value,bm,s,dq,T,HQ,HS,D,V,score_q,max(16,triton.next_power_of_2(D)),score_k,
            USE_TMA=score_tma, PREC=da_precision, UV=uv, VV=vv, HV=hv, PIPE=_BWD_PIPE_STAGES[1] if bf16_inputs else 2, num_warps=score_warps, LW=linear_weight, Exp=value_exponent, RawValue=raw_vv, RawAnchor=original_value if local_bf16 else None,RawGrad=raw_gg,RawDepth=raw_depth,ValueScale=value_scale,DIRECT_ACC=bf16_inputs,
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
            num_warps=boundary_warps, WORK=aux.readout_arena,
            Exponent=value_exponent, OutputGrad=attention_output_grad, ValueScale=value_scale,
        )
    dqout = torch.empty_like(dq, dtype=q_dtype) if need_q else None
    qp = torch.empty((B, N, HQ, 4, 4, 16, D), device=q.device, dtype=torch.float32) if need_q or need_k else None
    kp = torch.empty((B, N, HQ, 4, 4, 16, D), device=q.device, dtype=torch.float32) if need_q or need_k else None
    shared_key = None
    if need_q or need_k:
        if aux.packed_pair_exceptions is not None:
            ids,counts = aux.packed_pair_exceptions
            bd=max(16,triton.next_power_of_2(D))
            key_rows,key_features,key_warps,key_pipe=_KEY_ADJOINT_SCHEDULE
            rows=_COMMON_DQ_ROWS
            slots=64//rows
            if need_k:
                key_features=min(key_features,bd)
                shared_key=torch.empty_like(k,dtype=torch.float32)
                query_storage=aux.readout_arena[:,T*HQ*D:T*HQ*D+N*HQ*160*D]
                query_view=query_storage.as_strided(
                    (B,N,HQ,160,D),(query_storage.stride(0),HQ*160*D,160*D,D,1),
                )
                query_desc=score_desc=None
                if kernels._supports_tma(query_view) and kernels._supports_tma(s):
                    query_desc=TensorDescriptor.from_tensor(query_view,[1,1,1,64,key_features])
                    score_desc=TensorDescriptor.from_tensor(s,[1,1,1,64,key_rows])
                kernels._shared_key_adjoint[(N,B*HS,host_cdiv(64,key_rows)*host_cdiv(D,key_features))](
                    score_desc,query_desc,s,row_den,aux.readout_scale_flags,aux.readout_arena,
                    shared_key,T,HQ,HS,D,key_rows,key_features,qk_precision,key_pipe,num_warps=key_warps,
                )
            launches = ((1, (slots, N, B * HQ), 4),) if need_q else ()
            for schedule, grid, warps in (*launches, (2, (10, counts.numel()), 4)):
                kernels.chunk_log_state_bwd_kernel_dqk_inter[grid](
                    q,s,qp,kp,row_den,T,HQ,HS,D,bd,
                    WORK=aux.readout_arena,FLAGS=aux.readout_scale_flags,
                    GRAD_PRECISION=qk_precision,
                    SCHEDULE=schedule,IDS=ids,COUNTS=counts,PACK=ids.shape[-1],num_warps=warps,REUSE_QPROB=_REUSE_QUERY_PROBABILITY,
                    QBOUND=dq,
                    ROW=attention_grad_log if attention_mean is not None else grad_log,
                    DQOUT=dqout, NEG=attention_mean is not None,
                    BR=_COMMON_DQ_ROWS,
                )
        else:
            kernels.chunk_log_state_bwd_kernel_dqk_inter[(10, N, B * HQ)](
                q,
                s,
                qp,
                kp,
                row_den,
                T,
                HQ,
                HS,
                D,
                max(16, triton.next_power_of_2(D)),
                num_warps=4, WORK=aux.readout_arena, FLAGS=aux.readout_scale_flags, GRAD_PRECISION=qk_precision,
                QBOUND=dq,
                ROW=attention_grad_log if attention_mean is not None else grad_log,
                DQOUT=dqout, NEG=attention_mean is not None,
                BR=_COMMON_DQ_ROWS,
                SCHEDULE=0, IDS=None, COUNTS=None, PACK=64, REUSE_QPROB=False,
            )
        diagonal_ids = diagonal_counts = None
        diagonal_pack = 64
        if aux.packed_pair_exceptions is not None:
            total = B*N*HQ*4
            blocks = host_cdiv(total,diagonal_pack)
            diagonal_ids = torch.empty((blocks,diagonal_pack),device=q.device,dtype=torch.int32)
            diagonal_counts = torch.empty((blocks,),device=q.device,dtype=torch.int32)
            kernels._pack_diagonal_tasks[(blocks,)](
                aux.readout_scale_flags,diagonal_ids,diagonal_counts,total,diagonal_pack,num_warps=4,
            )
        diagonal = kernels._export_backward_diagonal_op if torch.compiler.is_compiling() else kernels._export_backward_diagonal
        diagonal(
            q, k, p, prefix_low, e, route, z, s, qp, kp, row_shift, row_den,
            aux.readout_scale_flags, diagonal_ids, diagonal_counts, diagonal_pack,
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
            use_tma, pipeline, precision, _ = _SUMMARY_COTANGENT_SCHEDULE
            uv = vv = None
            if use_tma and kernels._supports_tma(local_bar_mean) and kernels._supports_tma(value):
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
                VK=sum_k, UV=uv, VV=vv, PIPE=pipeline, PREC=precision, num_warps=sum_w, ValueScale=value_scale,
            )

        if need_v:
            _, _, _, value_precision = _SUMMARY_COTANGENT_SCHEDULE
            dvs = torch.empty_like(value, dtype=torch.float32)
            chunk_log_state_bwd_kernel_dv[(host_cdiv(V, 64) * host_cdiv(64, value_query_tile) * B * N * HS,)](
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
                BV=64, PREC=value_precision,
                num_warps=4,
            )
    if need_q or need_k:
        query_rows, key_elements, store_warps = _GRADIENT_STORE_TILE
        kernels.chunk_log_state_bwd_kernel_reduce_dqk[
            ((host_cdiv(B * T * HQ, query_rows) if need_q else 0) + (host_cdiv(B * T * HS * D, key_elements) if need_k else 0),)
        ](
            qp,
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
            enable_fp_fusion=False, FLAGS=aux.readout_scale_flags, SharedKey=shared_key,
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
