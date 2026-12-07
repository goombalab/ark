"""Combined Ark attention: sparse attention, recurrent attention and blending.

One forward sequence serves training and inference. Autograd owns shared
backward preparation where its outputs permit it; inference retains no VJP
workspace. Cache initialization and optional attention matrices are explicit.
"""
from contextlib import nullcontext
from typing import Dict, NamedTuple, Optional, Tuple

import torch
from torch.utils._python_dispatch import is_in_torch_dispatch_mode
from fla.ops.utils.decay import log_decay, log_decay_prefix
from fla.ops.utils import eager_cuda_launchers
from fla.utils import is_hopper_device
from .routing import routing_masks_from_logits
from .qk_normalization import normalize_ark, normalize_for_cache_append
from .packed_forgetting_attention.pack_kv import (
    _can_fuse_pack,
    _launch_fused_pack_kv,
    _launch_fused_unpack_kv,
    compress_kv,
)
from .packed_forgetting_attention import packed_causal as pc
from .log_state_recurrence import chunk as matrix
from .log_state_recurrence import fused_decode_step_logstate, normalized_ark_log_feature_prefill
from .materialize import materialize_mixture_attention


EAGER_TRAINING_SHAPE = eager_cuda_launchers.TrainingShape(chunk_size=64, short_bounds=(5, 8))


@torch.compiler.assume_constant_result
def _inference_mode_enabled() -> bool:
    return torch.is_inference_mode_enabled()


def eager_training_chunk_bounds(length):
    chunks, remainder = divmod(length, EAGER_TRAINING_SHAPE.chunk_size)
    if remainder:
        return None
    for bounds in (EAGER_TRAINING_SHAPE.short_bounds, (48, 64)):
        if bounds[0] <= chunks <= bounds[1]:
            return bounds
    return None


def enable_eager_cuda_launchers(
    hidden_states, config, *, training, use_cache, output_attentions, gradient_checkpointing,
):
    if (
        not torch.compiler.is_compiling()
        and training
        and torch.is_grad_enabled()
        and not use_cache
        and not output_attentions
        and not gradient_checkpointing
        and config.feature_map == "1+elu"
        and (config.num_heads, config.num_kv_heads, config.head_qk_dim) == (20, 4, 128)
        and hidden_states.shape[0] == 1
        and hidden_states.shape[-1] == 2560
        and eager_training_chunk_bounds(hidden_states.shape[1]) is not None
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        return eager_cuda_launchers.scope(hidden_states, EAGER_TRAINING_SHAPE)
    return nullcontext()


def _eager_training_dimensions(operands, length):
    chunk_size = EAGER_TRAINING_SHAPE.chunk_size
    chunks = length // chunk_size
    return tuple(
        (1, chunk_size) if value is not None and value.ndim > 1 and value.shape[1] == length
        else (1, 1) if value is not None and value.ndim > 1 and value.shape[1] == chunks
        else None
        for value in operands
    )


class GradientNeeds(NamedTuple):
    """Named requests in the joint operation's autograd input order."""
    q: bool = False
    k: bool = False
    v: bool = False
    indices: bool = False
    position: bool = False
    log_cum: bool = False
    valid: bool = False
    counts: bool = False
    q_log: bool = False
    k_log: bool = False
    value: bool = False
    gate: bool = False
    route: bool = False


def _joint_backward(saved, grad, scale, layer_idx, strict, needs):
    # Deserialize the custom-op boolean list only at its boundary.
    needs = GradientNeeds(*needs)
    tensors = iter(saved)
    sparse = pc.BackwardState.from_tensors(tensors)
    recurrent = matrix.BackwardState.from_tensors(tensors)
    need_packed = needs.q or needs.k or needs.v or needs.log_cum
    prepared = sparse.prepare() if need_packed else None
    recurrent_gradients = matrix.backward(
        recurrent, grad, length=sparse.q.shape[1], scale=scale,
        layer_idx=layer_idx, strict=strict,
        needs=matrix.GradientNeeds(
            q_log=needs.q_log, k_log=needs.k_log, value=needs.value, gate=needs.gate,
            attention_mean=need_packed, attention_log=need_packed,
        ),
        packed_rows=prepared,
    )
    sparse_gradients = (pc.backward(
        sparse, None, recurrent_gradients.attention_log, scale=scale, prepared=prepared,
    ) if need_packed else pc.Gradients(None, None, None, None))
    result = [sparse_gradients.q, sparse_gradients.k, sparse_gradients.v,
              None, None, sparse_gradients.log_cum, None, None,
              recurrent_gradients.q_log, recurrent_gradients.k_log,
              recurrent_gradients.value, recurrent_gradients.gate, None]
    return [g if needed else None for g, needed in zip(result, needs)]


torch.library.define(
    "ark::attention_bwd",
    "(Tensor?[] saved, Tensor grad, float scale, int? layer_idx, bool strict, bool[] needs) -> Tensor?[]",
    tags=(torch.Tag.pt2_compliant_tag,),
)
torch.library.impl("ark::attention_bwd", "default", _joint_backward)


@torch.library.register_fake("ark::attention_bwd")
def _joint_backward_fake(saved, grad, scale, layer_idx, strict, needs):
    # Deserialize the custom-op boolean list only at its boundary.
    needs = GradientNeeds(*needs)
    tensors = iter(saved)
    sparse = pc.BackwardState.from_tensors(tensors)
    recurrent = matrix.BackwardState.from_tensors(tensors)
    sg = pc.backward_fake(sparse, pc.GradientNeeds(
        q=needs.q, k=needs.k, v=needs.v, log_cum=needs.log_cum,
    ))
    rg = matrix.backward_fake(
        recurrent, length=sparse.q.shape[1],
        needs=matrix.GradientNeeds(
            q_log=needs.q_log, k_log=needs.k_log, value=needs.value, gate=needs.gate,
            attention_mean=False, attention_log=False,
        ),
    )
    return [sg.q, sg.k, sg.v, None, None, sg.log_cum, None, None,
            rg.q_log, rg.k_log, rg.value, rg.gate, None]


def _no_double_backward(ctx, *gradients):
    raise RuntimeError("Higher-order matrix gradients are not supported.")


torch.library.register_autograd("ark::attention_bwd", _no_double_backward)


def _attention_forward(
    q, k, v, indices, position, log_cum, valid, counts,
    q_feature, k_feature, value, gate, route, *, scale, layer_idx,
    strict_positive, output_fp32, output_final_state=False,
    packed_log_cum=None, joint_backward=False, direct_launch=False,
):
    """Own the sparse -> recurrent/blend sequence.

    ``joint_backward`` returns workspaces to the combined autograd context.
    Otherwise the operators retain their own gradients for exposed outputs;
    no-grad execution uses their existing inference workspace handling.
    """
    if joint_backward:
        packed_forward = (
            torch.ops.ark.packed_attn_fwd
            if not direct_launch and (torch.compiler.is_compiling() or is_in_torch_dispatch_mode())
            else pc.forward_for_backward
        )
        sparse = packed_forward(
            q, k, v, indices, position, log_cum, valid, scale, counts, packed_log_cum,
        )
    else:
        sparse = pc.packed_causal_attention(
            Q=q, K=k, V=v, key_idx=indices, q_pos_start=position,
            logf_cumsum=log_cum, n_valid=valid, causal_counts=counts,
            scaling=scale, packed_log_cum=packed_log_cum,
        )

    if joint_backward:
        output, recurrent = matrix.forward_for_backward(
            q_feature, k_feature, value, gate, route, sparse[0], sparse[1],
            scale=scale, layer_idx=layer_idx, strict=strict_positive, output_fp32=output_fp32,
            direct_launch=direct_launch,
        )
        state = None
        mean, log_mass, row_max, inv_sum, saved_mean = sparse
        packed = pc.BackwardState(
            q, k, v, indices, position, log_cum, valid,
            saved_mean if mean.dtype == torch.bfloat16 else mean, log_mass, row_max, inv_sum,
        )
        saved = (packed, recurrent)
    else:
        common = dict(
            v=value, raw_gate=gate, route=route, attention_mean=sparse[0],
            attention_log_mass=sparse[1], scale=scale, layer_idx=layer_idx,
            output_final_state=output_final_state,
        )
        result = normalized_ark_log_feature_prefill(
            q_log=q_feature, k_log=k_feature, strict_positive=strict_positive,
            output_fp32=output_fp32, **common,
        )
        output, state = result if output_final_state else (result, None)
        saved = ()
    return output, state, sparse[1], saved


def _joint_attention_packed_forward(
    q, k, v, position, log_cum, q_log, k_log, value, gate, route, retain_mask,
    *, scale, layer_idx, strict, output_fp32,
):
    k, v, indices, valid, counts = _launch_fused_pack_kv(k, v, retain_mask, return_causal_counts=True)
    output, _, _, (sparse, recurrent) = _attention_forward(
        q, k, v, indices, position, log_cum, valid, counts, q_log, k_log, value, gate, route,
        scale=scale, layer_idx=layer_idx, strict_positive=strict, output_fp32=output_fp32,
        joint_backward=True, direct_launch=True,
    )
    return output, *sparse, *recurrent.tensors(), indices, counts


class _JointAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, indices, position, log_cum, valid, counts,
                q_log, k_log, value, gate, route, scale, layer_idx, strict, output_fp32,
                retain_mask=None):
        ctx.packs_kv = retain_mask is not None
        ctx.native_backward = False
        if (ctx.packs_kv and eager_cuda_launchers.active(q) and q.shape[-2:] == (20, 128)
                and k.shape[-2:] == (4, 128) and v.shape[-2:] == (4, 128)
                and q.dtype == k.dtype == v.dtype == torch.bfloat16
                and strict and output_fp32 and log_cum is not None):
            bounds = eager_training_chunk_bounds(q.shape[1])
            if bounds is not None:
                options = dict(scale=scale, layer_idx=None, strict=strict, output_fp32=output_fp32)
                operands = (q, k, v, position, log_cum, q_log, k_log, value, gate, route, retain_mask)
                if all(x.data_ptr() % 16 == 0 for x in operands):
                    run = eager_cuda_launchers.launcher(
                        ("joint_attention_forward", scale),
                        lambda *values: _joint_attention_packed_forward(*values, **options),
                        operands, _eager_training_dimensions(operands, q.shape[1]), bounds,
                    )
                    result = run(*operands) if run is not None else None
                    if result is not None:
                        ctx.input_length = k.shape[1]
                        ctx.native_backward = bounds == EAGER_TRAINING_SHAPE.short_bounds
                        ctx.save_for_backward(*result[1:])
                        ctx.scale, ctx.layer_idx, ctx.strict = scale, layer_idx, strict
                        ctx.set_materialize_grads(False)
                        return result[0]
        if ctx.packs_kv:
            ctx.input_length = k.shape[1]
            k, v, indices, valid, counts = compress_kv(
                k, v, retain_mask, shrink=False, return_causal_counts=True,
            )
        inputs = (q, k, v, indices, position, log_cum, valid, counts,
                  q_log, k_log, value, gate, route)
        output, _, _, saved = _attention_forward(
            *inputs, scale=scale, layer_idx=layer_idx, strict_positive=strict,
            output_fp32=output_fp32, joint_backward=True,
        )
        sparse, recurrent = saved
        packed_routing = (indices, counts) if ctx.packs_kv else ()
        ctx.save_for_backward(*sparse, *recurrent.tensors(), *packed_routing)
        ctx.scale, ctx.layer_idx, ctx.strict = scale, layer_idx, strict
        ctx.set_materialize_grads(False)
        return output

    @staticmethod
    def backward(ctx, grad):
        if grad is None:
            return (None,) * len(ctx.needs_input_grad)
        saved = ctx.saved_tensors
        if ctx.packs_kv:
            indices, counts = saved[-2:]
            saved = saved[:-2]
        gradients = None
        needs = tuple(ctx.needs_input_grad[:13])
        if (ctx.native_backward and not torch.compiler.is_compiling() and not torch.is_grad_enabled()
                and not is_in_torch_dispatch_mode() and not torch.cuda.is_current_stream_capturing()):
            slots = tuple(i for i, need in enumerate(needs) if need)
            if slots == (0, 1, 2, 5, 8, 9, 10, 11):
                scale, strict = ctx.scale, ctx.strict

                def backward_operation(incoming, *state):
                    values = _joint_backward(state, incoming, scale, None, strict, needs)
                    return tuple(values[i] for i in slots)

                operands = (grad, *saved)
                run = eager_cuda_launchers.launcher(
                    ("joint_attention_backward", scale), backward_operation, operands,
                    _eager_training_dimensions(operands, grad.shape[1]), eager_training_chunk_bounds(grad.shape[1]),
                )
                result = run(*operands) if run is not None else None
                if result is not None:
                    gradients = [None] * len(needs)
                    for index, value in zip(slots, result, strict=True):
                        gradients[index] = value
        if gradients is None:
            gradients = torch.ops.ark.attention_bwd(
                list(saved), grad, ctx.scale, ctx.layer_idx, ctx.strict, list(needs),
            )
        if ctx.packs_kv:
            unpack = (
                torch.ops.ark.pack_kv_bwd
                if torch.is_grad_enabled() or is_in_torch_dispatch_mode()
                else _launch_fused_unpack_kv
            )
            gradients[1], gradients[2] = unpack(
                gradients[1], gradients[2], indices, ctx.input_length, False, counts,
            )
        return tuple(gradients) + (None,) * (len(ctx.needs_input_grad) - len(gradients))


def _prefill_attention(
    features, packed, position, logf_cumsum, *, scale, layer_idx,
    cache_state=None, output_attentions=False, feature_map_fn=None,
    use_nope=False, strict_positive=True, output_fp32=False,
):
    """Compute combined attention from prepared dense features and packed K/V.

    ``cache_state`` requests final recurrent-state initialization. Attention
    matrices are materialized only when ``output_attentions`` is requested.
    Shared backward preparation is internal; it is unnecessary without gradients
    and cannot replace the separate gradient interfaces of exposed outputs.
    """
    inputs = (
        features.q, packed.k, packed.v, packed.key_idx,
        position.to(device=features.q.device, dtype=torch.int32),
        None if use_nope else logf_cumsum, packed.n_valid, packed.causal_counts,
        *features.recurrent_features, features.v, features.logf, features.is_linear,
    )
    joint = (
        cache_state is None and not output_attentions
        and torch.is_grad_enabled()
        and any(x is not None and x.requires_grad for x in inputs)
    )
    if joint:
        output = _JointAttention.apply(
            *inputs, scale, layer_idx, strict_positive, output_fp32,
        )
        return output, None

    output, state, log_mass, _ = _attention_forward(
        *inputs, scale=scale, layer_idx=layer_idx, strict_positive=strict_positive,
        output_fp32=output_fp32,
        output_final_state=cache_state is not None,
        packed_log_cum=packed.packed_log_cum,
    )
    if cache_state is not None:
        cache_state.initialize_recurrent_state(state, take_ownership=_inference_mode_enabled())
    attentions = None
    if output_attentions:
        attentions = materialize_mixture_attention(
            features.q, features.k,
            feature_map_fn(features.q_feature_preactivation),
            feature_map_fn(features.k_feature_preactivation),
            logf_cumsum, features.is_softmax, log_mass,
            scale=scale, use_nope=use_nope,
        )
    return output, attentions


class _PrefillAttentionInputs(NamedTuple):
    """Packed attention inputs shared by cached and uncached prefill."""

    k: torch.Tensor
    v: torch.Tensor
    key_idx: torch.Tensor
    n_valid: torch.Tensor
    causal_counts: Optional[torch.Tensor]
    packed_log_cum: Optional[torch.Tensor] = None


class ArkFeatures(NamedTuple):
    """Attention streams and ready-to-use recurrent features.

    ``recurrent_features`` contains log-features. Preactivations are retained for auxiliary loss
    and attention diagnostics; log-only inference may omit them.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    q_feature_preactivation: Optional[torch.Tensor]
    k_feature_preactivation: Optional[torch.Tensor]
    recurrent_features: Tuple[torch.Tensor, torch.Tensor]
    logf: torch.Tensor
    router_logits: torch.Tensor
    is_softmax: torch.Tensor
    is_linear: torch.Tensor


def _prepare_features(projected, normalized, logf, router_logits, is_softmax, is_linear) -> ArkFeatures:
    """Assemble only completed projection, normalization and routing results."""
    return ArkFeatures(
        q=normalized.q,
        k=normalized.k,
        v=projected.v,
        q_feature_preactivation=normalized.q_feature_preactivation,
        k_feature_preactivation=normalized.k_feature_preactivation,
        recurrent_features=normalized.recurrent_features,
        logf=logf,
        router_logits=router_logits,
        is_softmax=is_softmax,
        is_linear=is_linear,
    )


def _prepare_attention_prefill(
    layer,
    q: torch.Tensor,
    k: torch.Tensor,  # [B,T,H_kv,D]
    v: torch.Tensor,  # [B,T,H_kv,Dv]
    logf_cumsum: torch.Tensor,
    is_softmax: torch.Tensor,  # [B,T,H_kv]
    use_cache: bool,
    layer_state,
    prefill_q_pos_start: Optional[torch.Tensor] = None,
):
    q_pos_start = prefill_q_pos_start
    if q_pos_start is None:
        q_pos_start = torch.zeros(
            (q.shape[0],), device=q.device, dtype=torch.int32,
        )

    # Cold prefill starts at position zero (chunked append is rejected by
    # the cache). Its packing prefix counts are exactly the causal limits.
    # Query heads in each KV group share these counts.
    if use_cache:
        causal_counts = torch.empty(k.shape[:3], device=q.device, dtype=torch.int32)
        layer_state.init_from_prefill(
            k=k,
            v=v,
            log_cum=torch.zeros_like(logf_cumsum) if layer.use_nope else logf_cumsum,
            is_softmax=is_softmax,
            causal_counts=causal_counts,
        )
        if not layer.use_nope:
            layer_state.certify_retained_decode_prefix()
        cached = layer_state.get_prefill_attn_inputs()
        attn_inputs = _PrefillAttentionInputs(
            k=cached.k,
            v=cached.v,
            key_idx=cached.key_idx,
            n_valid=cached.n_valid,
            causal_counts=causal_counts,
            packed_log_cum=None if layer.use_nope else cached.logk,
        )
    else:
        # Cold prefill queries use the original dense positions. Reuse
        # packing prefix counts rather than searching retained positions.
        attn_inputs = _PrefillAttentionInputs(*compress_kv(
            k, v, is_softmax, shrink=False, return_causal_counts=True,
        ))

    return attn_inputs, q_pos_start


def can_fuse_decode_postprocessing(layer, hidden_states):
    """Whether cache update can produce the built-in decay and routing outputs."""
    return (
        not layer.training and not torch.is_grad_enabled()
        and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
        and is_hopper_device(hidden_states.device)
        and layer.decay_type == "default" and layer.gate_logit_normalizer > 0
    )


def _decode(layer, hidden_states, projected, layer_state, *, retain_preactivations, load_output_weights_early=False):
    fused = (
        not layer.use_nope
        and can_fuse_decode_postprocessing(layer, hidden_states)
    )
    if fused:
        # These destinations stay local until cache.step has written them.
        logf = torch.empty(projected.decay_logits.shape, device=hidden_states.device, dtype=torch.float32)
        soft = torch.empty(projected.router_logits.shape, device=hidden_states.device, dtype=torch.bool)
        linear = torch.empty(
            (hidden_states.shape[0], 1, layer.num_state_heads, 1),
            device=hidden_states.device, dtype=torch.bool,
        )
    else:
        logf = log_decay(
            projected.decay_logits, layer.gate_logit_normalizer,
            decay_type=layer.decay_type, a_log=layer.A_log, dt_bias=layer.dt_bias,
            is_decode=True,
        )
        router_logits = projected.router_logits
        _, soft, linear = routing_masks_from_logits(
            router_logits, layer.router_threshold, layer.num_state_heads, return_scores=False,
        )
        if layer.training:
            layer.router_stats.update_from_logits(router_logits, soft)
    state_buffers = layer_state.get_log_decode_state_buffers()
    attention = layer_state.get_attn_inputs()
    batch = hidden_states.shape[0]
    kv_heads, key_dim = attention.k.shape[-2:]
    log_mass, log_scratch = state_buffers.state.log_mass, state_buffers.log_mass_scratch
    # Fused append owns one CTA per request. It can publish the recurrent
    # snapshot before the scan releases readout when each KV head owns one row.
    overlap = (
        fused and layer_state.retained_decode_prefix_is_causal
        and projected.q.dtype == projected.k.dtype == projected.v.dtype == torch.bfloat16
        and attention.k.dtype == attention.v.dtype == projected.q.dtype
        and attention.q_pos_start.ndim == 1
        and log_mass.shape == log_scratch.shape == (batch, kv_heads, key_dim)
        and log_mass.dtype == log_scratch.dtype
        and log_mass.is_contiguous() and log_scratch.is_contiguous()
    )
    coefficient_args = {}
    if (
        overlap and not torch.compiler.is_compiling() and torch.cuda.is_current_stream_capturing()
        and layer.feature_map == "1+elu"
        and log_mass.dtype == log_scratch.dtype == torch.float32
        and projected.decay_logits.shape == projected.router_logits.shape == (batch, 1, kv_heads)
    ):
        coefficient_args = dict(old_log_mass=log_mass, updated_log_mass=log_scratch, pair_query=True)
    normalized = normalize_for_cache_append(
        layer, projected, pair_qk=not coefficient_args, **coefficient_args,
    ) if overlap else None
    append_waits_for_norm = normalized is not None
    decode_coefficients = None if normalized is None else normalized.decode_coefficients
    if normalized is None:
        normalized = normalize_ark(
            layer, projected, is_decode=True, retain_preactivations=retain_preactivations,
        )
    check_capacity = layer.layer_idx == 0
    if fused:
        layer_state.step(
            normalized.k, projected.v,
            raw_decay=projected.decay_logits,
            router_logits=projected.router_logits,
            decay_out=logf, softmax_mask_out=soft[:, 0, :],
            linear_mask_out=linear,
            normalizer=layer.gate_logit_normalizer, threshold=layer.router_threshold,
            copy_log_snapshot=overlap and decode_coefficients is None,
            release_scan=overlap,
            wait_for_norm=append_waits_for_norm,
            check_capacity=check_capacity,
        )
        router_logits = projected.router_logits
    else:
        cache_decay = torch.zeros_like(logf) if layer.use_nope else logf
        layer_state.step(normalized.k, projected.v, soft[:, 0, :], cache_decay, check_capacity=check_capacity)
    features = _prepare_features(projected, normalized, logf, router_logits, soft, linear)
    q_log, k_log = features.recurrent_features
    output, _ = fused_decode_step_logstate(
        q_feature_log=q_log,
        k_feature_log=k_log,
        v_linear=features.v,
        logf_linear=features.logf,
        q_attn=features.q,
        k_buf=attention.k,
        v_buf=attention.v,
        key_idx=attention.key_idx,
        q_pos_start=attention.q_pos_start,
        logf_cumsum=attention.log_cum,
        logk_buf=attention.logk,
        n_valid=attention.n_valid,
        attention_scale=layer.linear_scale,
        linear_scale=layer.linear_scale,
        linear_route=features.is_linear,
        initial_state=state_buffers.state,
        inplace_state=True,
        log_mass_scratch=state_buffers.log_mass_scratch,
        _retained_cache_is_causal=layer_state.retained_decode_prefix_is_causal,
        _retained_has_decay=not layer.use_nope,
        _retained_norm_bound=layer_state.retained_decode_bound,
        _snapshot_ready=overlap,
        _append_released=overlap,
        load_output_weights_early=load_output_weights_early,
        _recurrent_coefficients=decode_coefficients,
    )
    return output


def _prefill(
    layer,
    features: ArkFeatures,
    layer_state,
    use_cache: bool,
    output_attentions: bool,
    aux_idx_all: Optional[torch.Tensor],
    prefill_q_pos_start: Optional[torch.Tensor] = None,
    *,
    logf_cumsum: torch.Tensor,
    aux_loss_state=None,
) -> tuple[
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[Dict[str, torch.Tensor]],
]:
    aux_losses = None
    if layer.training:
        idx_override = None if aux_idx_all is None else aux_idx_all[layer.layer_idx]
        q_pre = features.q_feature_preactivation
        k_pre = features.k_feature_preactivation
        q_feature = k_feature = None
        if layer.feature_map == "relu":
            q_feature = layer.feature_map_fn(q_pre)
            k_feature = layer.feature_map_fn(k_pre)
            q_pre = k_pre = None
        aux_losses = layer.aux_loss(
            q=features.q,
            k=features.k,
            q_feature=q_feature,
            k_feature=k_feature,
            logf_cumsum=logf_cumsum,
            router_logits=features.router_logits,
            linear_scale=layer.linear_scale,
            q_feature_preactivation=q_pre,
            k_feature_preactivation=k_pre,
            idx_override=idx_override,
            **({} if aux_loss_state is None else {"aux_loss_state": aux_loss_state}),
        )

    can_pack_inside_attention = (
        not use_cache and not output_attentions
        and torch.is_grad_enabled() and not torch.compiler.is_compiling()
        and not is_in_torch_dispatch_mode()
        and _can_fuse_pack(features.k, features.v, features.is_softmax)
    )
    if can_pack_inside_attention:
        q_log, k_log = features.recurrent_features
        log_cum = None if layer.use_nope else logf_cumsum
        attached = (features.q, features.k, features.v, q_log, k_log, features.logf, log_cum)
        if any(tensor is not None and tensor.requires_grad for tensor in attached):
            position = prefill_q_pos_start
            if position is None:
                position = torch.zeros(features.q.shape[0], device=features.q.device, dtype=torch.int32)
            output = _JointAttention.apply(
                features.q, features.k, features.v, None,
                position.to(device=features.q.device, dtype=torch.int32), log_cum, None, None,
                q_log, k_log, features.v, features.logf, features.is_linear,
                layer.linear_scale, layer.layer_idx, layer.feature_map != "relu",
                layer.attention_output_fp32, features.is_softmax,
            )
            return output, None, aux_losses

    packed, position = _prepare_attention_prefill(
        layer, features.q, features.k, features.v, logf_cumsum,
        features.is_softmax, use_cache, layer_state, prefill_q_pos_start,
    )
    output, attentions = _prefill_attention(
        features, packed, position, logf_cumsum,
        scale=layer.linear_scale, layer_idx=layer.layer_idx,
        cache_state=layer_state if use_cache else None,
        output_attentions=output_attentions, feature_map_fn=layer.feature_map_fn,
        use_nope=layer.use_nope, strict_positive=layer.feature_map != "relu",
        output_fp32=layer.attention_output_fp32,
    )
    return output, attentions, aux_losses


class ArkAttentionOutput(NamedTuple):
    """Attention output, optional diagnostics and training auxiliary losses."""

    output: torch.Tensor
    attentions: Optional[torch.Tensor]
    aux_losses: Optional[Dict[str, torch.Tensor]]


def ark_attention(
    layer, hidden_states, projected, *, is_decode, layer_state=None,
    use_cache=False, output_attentions=False, aux_idx_all=None,
    prefill_q_pos_start=None, aux_loss_state=None, load_output_weights_early=False,
) -> ArkAttentionOutput:
    """Prepare and execute Ark attention from already-projected inputs.

    Training and prefill share one sequence. Decode uses fused postprocessing
    when eligible and updates the cache in place.
    """
    if is_decode:
        return ArkAttentionOutput(_decode(
            layer, hidden_states, projected, layer_state,
            retain_preactivations=output_attentions, load_output_weights_early=load_output_weights_early,
        ), None, None)
    logf, prefix = log_decay_prefix(
        projected.decay_logits, layer.gate_logit_normalizer,
        decay_type=layer.decay_type, a_log=layer.A_log, dt_bias=layer.dt_bias,
    )
    router_logits = projected.router_logits
    _, soft, linear = routing_masks_from_logits(
        router_logits, layer.router_threshold, layer.num_state_heads, return_scores=False,
    )
    if layer.training:
        layer.router_stats.update_from_logits(router_logits, soft)
    normalized = normalize_ark(
        layer, projected, is_decode=False,
        retain_preactivations=output_attentions,
    )
    features = _prepare_features(projected, normalized, logf, router_logits, soft, linear)
    return ArkAttentionOutput(*_prefill(
        layer, features, layer_state, use_cache, output_attentions,
        aux_idx_all, prefill_q_pos_start, logf_cumsum=prefix,
        aux_loss_state=aux_loss_state,
    ))
