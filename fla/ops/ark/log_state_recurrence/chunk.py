"""Log-state sequence execution: shared forward, autograd, and inference orchestration."""

from typing import NamedTuple

import torch

from fla.debug_utils import debug_enabled

from fla.ops.ark.state import LogArkState
from fla.utils import input_guard

from .prefill_types import GradientNeeds, PrefillResult, PrefillWorkspaces
from .chunk_bwd import chunk_log_state_gla_bwd, prepare_matrix_backward, prepare_matrix_backward
from .validation import (
    _assert_finite_tensors_async,
    _assert_strict_branch_survives_async,
)
from .chunk_fwd import _CHUNK_SIZE, _chunk_log_state_gla_fwd


_FORWARD_CHUNK_SIZE = 64


class BackwardState(NamedTuple):
    """Recurrent operands and workspaces retained for the operation's VJP."""
    q_log: torch.Tensor
    k_log: torch.Tensor
    value: torch.Tensor
    gate: torch.Tensor
    route: torch.Tensor
    attention_mean: torch.Tensor
    attention_log: torch.Tensor
    linear_log: torch.Tensor
    workspaces: PrefillWorkspaces

    def tensors(self):
        """Flatten only at a save_for_backward or custom-op boundary."""
        return (self.q_log, self.k_log, self.value, self.gate, self.route,
                self.attention_mean, self.attention_log, self.linear_log,
                *self.workspaces)

    @classmethod
    def from_tensors(cls, tensors):
        operands = [next(tensors) for _ in range(8)]
        workspaces = PrefillWorkspaces(*(next(tensors) for _ in PrefillWorkspaces._fields))
        return cls(*operands, workspaces)


class Gradients(NamedTuple):
    q_log: torch.Tensor | None
    k_log: torch.Tensor | None
    value: torch.Tensor | None
    gate: torch.Tensor | None
    attention_mean: torch.Tensor | None
    attention_log: torch.Tensor | None


def _unpad_gradient(gradient, length, repeat_last=False):
    if gradient is None or gradient.shape[1] == length:
        return gradient
    result = gradient[:, :length].contiguous()
    if repeat_last:
        # Adjoint of the repeated final query/key row.
        result = result.clone()
        result[:, -1:] += gradient[:, length:].sum(1, keepdim=True)
    return result


def backward(state, grad, *, length, scale, layer_idx, strict, needs: GradientNeeds, packed_rows=None):
    """Apply the recurrent VJP and the adjoint of final-chunk padding."""
    if grad.shape[1] != state.q_log.shape[1]:
        grad = torch.cat((grad, grad.new_zeros(
            (grad.shape[0], state.q_log.shape[1] - length, *grad.shape[2:]))), 1)
    if (packed_rows is not None and grad.dtype == torch.float32 and grad.shape[1] > 512
            and state.q_log.dtype == state.k_log.dtype == state.value.dtype == torch.bfloat16):
        grad = grad.to(torch.bfloat16)
    gradients = Gradients(*_chunk_log_state_bwd_impl(
        state.q_log, state.gate, scale, state.k_log, state.value, state.route,
        state.linear_log, state.attention_mean, state.attention_log, *state.workspaces,
        grad, state.q_log.dtype, state.k_log.dtype, layer_idx, strict, needs,
        packed_rows=packed_rows,
    ))
    return Gradients(
        _unpad_gradient(gradients.q_log, length, True),
        _unpad_gradient(gradients.k_log, length, True),
        _unpad_gradient(gradients.value, length),
        _unpad_gradient(gradients.gate, length),
        _unpad_gradient(gradients.attention_mean, length),
        _unpad_gradient(gradients.attention_log, length),
    )


def backward_fake(state, *, length, needs: GradientNeeds):
    """Describe owner-defined gradient layouts after removing padding."""
    gradients = Gradients(*chunk_log_state_bwd_fake(
        state.q_log, state.gate, 1.0, state.k_log, state.value, state.route,
        state.linear_log, state.attention_mean, state.attention_log, *state.workspaces,
        state.value, state.q_log.dtype, state.k_log.dtype, None, False, needs,
    ))
    return Gradients(*(_unpad_gradient(g, length) for g in gradients))


def forward_for_backward(q_log, k_log, value, gate, route, attention_mean, attention_log,
                         *, scale, layer_idx, strict, output_fp32, direct_launch=False):
    """Run shared prefill and return its private, named backward state."""
    padded, length = _pad_final_chunk(
        q_log, k_log, value, gate, route, attention_mean, attention_log,
    )
    launch = _chunk_log_state_fwd_impl if direct_launch else chunk_log_state_fwd_op
    output, _, _, linear_log, *workspaces = launch(
        *padded, scale, layer_idx, strict, False, output_fp32, True,
    )
    return output[:, :length], BackwardState(
        *padded, linear_log, PrefillWorkspaces(*workspaces),
    )


def _pad_final_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log_mass: torch.Tensor,
    *,
    chunk_size: int = _CHUNK_SIZE,
) -> tuple[tuple[torch.Tensor, ...], int]:
    """Pad a partial final chunk without changing its recurrent state.

    Query/key rows repeat the final real row so strict log-feature balancing
    sees exactly the same extrema as the unpadded sequence.  Padded routes and
    attention masses are structurally absent, while zero gate increments keep the
    canonical state unchanged through the padding.
    """

    original_length = q.shape[1]
    if original_length <= 0:
        raise ValueError("log-state Ark prefill requires at least one token")
    padding = (-original_length) % chunk_size
    if padding == 0:
        return (
            q,
            k,
            v,
            raw_gate,
            route,
            attention_mean,
            attention_log_mass,
        ), original_length

    def repeat_last(value: torch.Tensor) -> torch.Tensor:
        tail = value[:, -1:].expand(-1, padding, *value.shape[2:])
        return torch.cat((value, tail), dim=1)

    def append_zeros(value: torch.Tensor) -> torch.Tensor:
        tail = value.new_zeros((value.shape[0], padding, *value.shape[2:]))
        return torch.cat((value, tail), dim=1)

    padded_attention_log = attention_log_mass.new_full(
        (attention_log_mass.shape[0], padding, *attention_log_mass.shape[2:]),
        -torch.inf,
    )
    return (
        repeat_last(q),
        repeat_last(k),
        append_zeros(v),
        append_zeros(raw_gate),
        append_zeros(route),
        append_zeros(attention_mean),
        torch.cat((attention_log_mass, padded_attention_log), dim=1),
    ), original_length


@torch.no_grad()
def chunk_log_state_fwd_blend(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log_mass: torch.Tensor,
    scale: float,
    synchronous_validation: bool = True,
    *,
    retain_auxiliaries: bool = True,
    output_dtype: torch.dtype = torch.float32,
    return_linear: bool = True,
    return_mean: bool = True,
    output_final_state: bool = True,
    chunk_size: int = _CHUNK_SIZE,
    allow_fused_decay: bool = True,
    blended_out: torch.Tensor | None = None,
) -> PrefillResult:
    """Run normalized linear attention and blend directly from log-features.

    ``return_linear`` controls exporting intermediate results, not whether
    linear attention runs. With True (the default), return the linear branch's
    normalized value mean and log normalization mass in the ``linear_mean``
    and ``linear_log`` fields of the result. Keep these exports enabled
    when a caller needs them, including a caller preparing inputs for backward.

    With False, the fused matrix path skips allocating and writing those two
    tensors and returns None in their slots. It still computes their values
    inside the kernel to blend linear and retained attention. The final blended
    output and recurrent final-state writes are unchanged. Debug validation may
    force these exports back on. ``return_mean=False`` retains only log mass
    for backward, omitting the unused mean export.
    """

    try:
        result = _chunk_log_state_gla_fwd(
            q_log,
            k_log,
            v,
            raw_gate,
            route,
            scale=float(scale),
            synchronous_validation=synchronous_validation,
            retain_auxiliaries=retain_auxiliaries,
            attention_mean=attention_mean,
            attention_log_mass=attention_log_mass,
            output_dtype=output_dtype,
            return_linear=return_linear,
            return_mean=return_mean,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            allow_fused_decay=allow_fused_decay,
            blended_out=blended_out,
        )
    except ValueError as error:
        if str(error) == "log features must contain only finite values or -inf":
            raise RuntimeError(
                "log-state Ark received a non-finite log-feature input; "
                "only finite values and structural -inf are valid"
            ) from error
        raise
    return result


@torch.no_grad()
@input_guard
def _chunk_log_state_fwd_impl(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log_mass: torch.Tensor,
    scale: float,
    layer_idx: int | None,
    strict_branch: bool,
    output_final_state: bool,
    output_fp32: bool = False,
    needs_backward: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Export only state requested by the caller and workspaces backward reads.

    Multi-chunk backward rebuilds state summaries, so their forward tensors
    stay internal. Single-chunk backward still consumes its forward states.
    """

    original_length = q_log.shape[1]
    padded, _ = _pad_final_chunk(
        q_log, k_log, v, raw_gate, route, attention_mean, attention_log_mass,
        chunk_size=_FORWARD_CHUNK_SIZE,
    )
    q_log, k_log, v, raw_gate, route, attention_mean, attention_log_mass = padded

    if not needs_backward:
        output, state = _inference_prefill(
            (q_log, k_log, v, raw_gate, route, attention_mean, attention_log_mass),
            scale=float(scale), layer_idx=layer_idx, strict_positive=strict_branch,
            output_final_state=output_final_state,
            output_dtype=torch.float32 if output_fp32 else v.dtype,
        )
        return (output[:, :original_length].contiguous(), state.mean if state is not None else None,
                state.log_mass if state is not None else None, *((None,) * 8))

    parts = chunk_log_state_fwd_blend(
        q_log,
        k_log,
        v,
        raw_gate,
        route,
        attention_mean,
        attention_log_mass,
        float(scale),
        layer_idx is None,
        output_dtype=torch.float32 if output_fp32 else v.dtype,
        return_mean=False,
        retain_auxiliaries=needs_backward,
        output_final_state=output_final_state,
        chunk_size=_FORWARD_CHUNK_SIZE,
        allow_fused_decay=False,
    )
    output = parts.output[:, :original_length].contiguous()
    linear_log = parts.linear_log[:, :original_length].contiguous()
    route_bool = parts.route
    final_state = parts.final_state
    auxiliaries = parts.auxiliaries
    if strict_branch:
        _assert_strict_branch_survives_async(
            route_bool[:, :original_length],
            raw_gate[:, :original_length],
            linear_log,
            layer_idx=layer_idx,
        )
    output_error = "FP32 log-state Ark forward produced a non-finite storage output"
    output = _assert_finite_tensors_async((output,), output_error)[0]
    return (
        output,
        final_state.mean if final_state is not None else None,
        final_state.log_mass if final_state is not None else None,
        linear_log,
        *PrefillWorkspaces(
            auxiliaries.boundary_mean if original_length == _CHUNK_SIZE else None,
            auxiliaries.boundary_log_mass if original_length == _CHUNK_SIZE else None,
            auxiliaries.local_mean if original_length == _CHUNK_SIZE else None,
            auxiliaries.local_log_mass if original_length == _CHUNK_SIZE else None,
            auxiliaries.decay_prefix[:, :original_length].contiguous(), auxiliaries.decay_epoch[:, :original_length].contiguous(), auxiliaries.chunk_decay,
        ),
    )


torch.library.define('ark::log_feature_matrix_prefill_fwd', '(Tensor q_log, Tensor k_log, Tensor v, Tensor raw_gate, Tensor route, Tensor attention_mean, Tensor attention_log_mass, float scale, int? layer_idx, bool strict_branch, bool output_final_state, bool output_fp32=False, bool needs_backward=True) -> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)', tags=(torch.Tag.pt2_compliant_tag,))
torch.library.impl('ark::log_feature_matrix_prefill_fwd', "default", _chunk_log_state_fwd_impl)
chunk_log_state_fwd_op = torch.ops.ark.log_feature_matrix_prefill_fwd.default


@torch.library.register_fake('ark::log_feature_matrix_prefill_fwd')
def chunk_log_state_fwd_fake(
    q_log,
    k_log,
    v,
    raw_gate,
    route,
    attention_mean,
    attention_log_mass,
    scale,
    layer_idx,
    strict_branch,
    output_final_state,
    output_fp32=False,
    needs_backward=True,
):
    B, T, HQ, D = q_log.shape
    HS = k_log.shape[2]
    V = v.shape[-1]
    chunks = (T + _FORWARD_CHUNK_SIZE - 1) // _FORWARD_CHUNK_SIZE
    state = (B, chunks, HS, D)

    def fp32(shape):
        return q_log.new_empty(shape, dtype=torch.float32)

    if not needs_backward:
        return (
            v.new_empty((B, T, HQ, V), dtype=torch.float32 if output_fp32 else v.dtype),
            fp32((B, HS, D, V)) if output_final_state else None,
            fp32((B, HS, D)) if output_final_state else None,
            *((None,) * 8),
        )

    return (
        v.new_empty((B, T, HQ, V), dtype=torch.float32 if output_fp32 else v.dtype),
        fp32((B, HS, D, V)) if output_final_state else None,
        fp32((B, HS, D)) if output_final_state else None,
        fp32((B, T, HQ)),
        fp32((*state, V)) if T == _CHUNK_SIZE else None,
        fp32(state) if T == _CHUNK_SIZE else None,
        fp32((*state, V)) if T == _CHUNK_SIZE else None,
        fp32(state) if T == _CHUNK_SIZE else None,
        raw_gate.new_empty((B, T, HS), dtype=torch.float32),
        raw_gate.new_empty((B, T, HS), dtype=torch.int64),
        fp32((B, chunks, HS)),
    )


@torch.no_grad()
@input_guard
def _chunk_log_state_bwd_impl(
    q_log: torch.Tensor,
    raw_gate: torch.Tensor,
    scale: float,
    k_log: torch.Tensor,
    value: torch.Tensor,
    route: torch.Tensor,
    linear_log: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log: torch.Tensor,
    boundary_mean: torch.Tensor | None,
    boundary_log: torch.Tensor | None,
    local_summary_mean: torch.Tensor | None,
    local_summary_log: torch.Tensor | None,
    decay_prefix: torch.Tensor,
    decay_epoch: torch.Tensor,
    chunk_decay: torch.Tensor,
    grad_output: torch.Tensor,
    q_dtype: torch.dtype,
    k_dtype: torch.dtype,
    layer_idx: int | None,
    strict_branch: bool,
    needs: list[bool] | GradientNeeds,
    packed_rows=None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    # Custom-op calls arrive as lists; owner-to-owner calls already use fields.
    needs = needs if isinstance(needs, GradientNeeds) else GradientNeeds(*needs)
    need_q, need_k = needs.q_log, needs.k_log
    need_v, need_gate = needs.value, needs.gate
    need_attention, need_log = needs.attention_mean, needs.attention_log
    need_linear = need_q or need_k or need_v or need_gate or need_log
    label = "exact log-feature Ark" if strict_branch else "FP32 log-state Ark"
    cotangent_error = (
        f"{label} received a non-finite output cotangent at layer={layer_idx}"
    )
    grad_output = _assert_finite_tensors_async(
        (grad_output,),
        cotangent_error,
    )[0]
    k_log_work = k_log.contiguous()
    if route.ndim == 4:
        route = route[..., 0]
    route_bool = route.to(torch.bool).contiguous()
    # Derivative statistics are reconstructed only when backward is requested.
    auxiliaries = PrefillWorkspaces(
        boundary_mean,
        boundary_log,
        local_summary_mean,
        local_summary_log,
        decay_prefix,
        decay_epoch,
        chunk_decay,
    )
    from .chunk_bwd_kernels import (
        prepare_matrix_blend_vjp,
        prepare_matrix_value_scale,
    )

    bf16_inputs = q_dtype == k_dtype == value.dtype == grad_output.dtype == torch.bfloat16
    backward_value, value_exponent = prepare_matrix_value_scale(
        value.contiguous(), attention_mean.contiguous(), attention_log.contiguous(),
        direct_bf16_value_load=bf16_inputs,
    )

    blend = prepare_matrix_blend_vjp(
        attention_log, grad_output.contiguous(), float(scale),
        need_linear=need_linear, need_attention=need_attention, need_log=need_q or need_log,
        value_exponent=value_exponent, packed_rows=packed_rows,
    )
    if _FORWARD_CHUNK_SIZE != _CHUNK_SIZE:
        from .chunk_fwd import _chunk_log_state_fwd_decay
        decay_prefix, decay_epoch, chunk_decay = _chunk_log_state_fwd_decay(raw_gate, chunk_size=_CHUNK_SIZE)
        auxiliaries = PrefillWorkspaces(None, None, None, None, decay_prefix, decay_epoch, chunk_decay)
        if raw_gate.shape[1] == _CHUNK_SIZE:
            batch, _, heads, features = k_log.shape
            state_shape = (batch, 1, heads, features)
            empty_log = torch.full(state_shape, -torch.inf, device=k_log.device, dtype=torch.float32)
            empty_mean = torch.zeros((*state_shape, value.shape[-1]), device=k_log.device, dtype=torch.float32)
            auxiliaries = PrefillWorkspaces(empty_mean, empty_log, empty_mean, empty_log, decay_prefix, decay_epoch, chunk_decay)
    auxiliaries = prepare_matrix_backward(
        q_log.contiguous(),
        k_log_work,
        backward_value,
        route_bool,
        auxiliaries,
        raw_gate.contiguous(), blend=blend, forward_mass=linear_log,
        bf16_inputs=q_dtype == k_dtype == value.dtype == torch.bfloat16,
    )
    linear_u = blend.grad_output if blend.linear_weight is not None else blend.linear_grad
    attention_u, attention_r = blend.attention_grad, blend.log_grad
    if need_linear:
        dq, dk, dv, dg = chunk_log_state_gla_bwd(
            k_log_work,
            backward_value,
            route_bool,
            auxiliaries,
            linear_u,
            q_log=q_log,
            raw_gate=raw_gate,
            linear_log=linear_log,
            scale=scale,
            attention_mean=attention_mean.contiguous(),
            value_exponent=value_exponent, linear_weight=blend.linear_weight,
            attention_log=attention_log,
            attention_grad_log=attention_r,
            attention_output_grad=grad_output.contiguous(), original_value=value.contiguous(),
            fp32_values=value.dtype == torch.float32,
            storage_dtypes=(q_dtype, k_dtype, value.dtype),
            needs=needs,
        )
    else:
        dq = dk = dv = dg = None
    gradients = tuple(
        grad.to(dtype) if needed and grad is not None else None
        for grad, dtype, needed in zip(
            (dq, dk, dv, dg, attention_u, attention_r),
            (q_dtype, k_dtype, value.dtype, torch.float32, attention_mean.dtype, attention_log.dtype), needs,
        )
    )
    checked = iter(_assert_finite_tensors_async(
        tuple(g for g in gradients if g is not None),
        f"{label} backward produced a non-finite storage gradient at layer={layer_idx}",
    ))
    return tuple(next(checked) if g is not None else None for g in gradients)


torch.library.define('ark::log_feature_matrix_prefill_bwd', '(Tensor q_log, Tensor raw_gate, float scale, Tensor k_log, Tensor value, Tensor route, Tensor linear_log, Tensor attention_mean, Tensor attention_log, Tensor? boundary_mean, Tensor? boundary_log, Tensor? local_summary_mean, Tensor? local_summary_log, Tensor decay_prefix, Tensor decay_epoch, Tensor chunk_decay, Tensor grad_output, ScalarType q_dtype, ScalarType k_dtype, int? layer_idx, bool strict_branch, bool[] needs) -> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)', tags=(torch.Tag.pt2_compliant_tag,))
torch.library.impl('ark::log_feature_matrix_prefill_bwd', "default", _chunk_log_state_bwd_impl)
chunk_log_state_bwd_op = torch.ops.ark.log_feature_matrix_prefill_bwd.default


@torch.library.register_fake('ark::log_feature_matrix_prefill_bwd')
def chunk_log_state_bwd_fake(
    q_log,
    raw_gate,
    scale,
    k_log,
    value,
    route,
    linear_log,
    attention_mean,
    attention_log,
    boundary_mean,
    boundary_log,
    local_summary_mean,
    local_summary_log,
    decay_prefix,
    decay_epoch,
    chunk_decay,
    grad_output,
    q_dtype,
    k_dtype,
    layer_idx,
    strict_branch,
    needs,
):
    needs = needs if isinstance(needs, GradientNeeds) else GradientNeeds(*needs)
    B, T, HQ, D = q_log.shape
    gradients = (
        q_log.new_empty((B, T, HQ, D), dtype=q_dtype),
        k_log.new_empty(k_log.shape, dtype=k_dtype),
        value.new_empty(value.shape),
        # Backward returns a permuted chunk/head/time workspace. For one
        # chunk the reshape is a view; multiple chunks materialize contiguous
        # storage. Describe that exact layout instead of forcing a copy.
        linear_log.new_empty((B, T // _CHUNK_SIZE, k_log.shape[2], _CHUNK_SIZE), dtype=torch.float32)
        .permute(0, 1, 3, 2).reshape(B, T, k_log.shape[2]),
        attention_mean.new_empty(attention_mean.shape),
        attention_log.new_empty(attention_log.shape),
    )
    return tuple(g if needed else None for g, needed in zip(gradients, needs))



def _unsupported_matrix_double_backward(ctx, *gradients):
    raise RuntimeError(
        "Trying to backward through ark.log_feature_matrix_prefill_bwd.default "
        "but no autograd formula was registered. Higher-order matrix gradients "
        "are not supported."
    )


# Preserve the original custom_op behavior for create_graph=True: first
# derivatives can be formed, but differentiating the backward op must fail.
torch.library.register_autograd(
    "ark::log_feature_matrix_prefill_bwd", _unsupported_matrix_double_backward,
)


def chunk_log_state_setup_context(ctx, inputs, output):
    (
        q_log,
        k_log,
        value,
        raw_gate,
        route,
        attention_mean,
        attention_log,
        scale,
        layer_idx,
        strict_branch,
        *_,
    ) = inputs
    ctx.input_count = len(inputs)
    ctx.scale = scale
    ctx.needs_backward = inputs[12] if len(inputs) > 12 else True
    ctx.mark_non_differentiable(*(x for x in output[1:] if x is not None))
    ctx.set_materialize_grads(False)
    if not ctx.needs_backward:
        return
    _, _, _, linear_log, *workspaces = output
    state = BackwardState(q_log, k_log, value, raw_gate, route,
                          attention_mean, attention_log, linear_log,
                          PrefillWorkspaces(*workspaces))
    ctx.save_for_backward(*state.tensors())
    ctx.q_dtype = q_log.dtype
    ctx.k_dtype = k_log.dtype
    ctx.layer_idx = layer_idx
    ctx.strict_branch = strict_branch


def chunk_log_state_backward(ctx, grad_output, *ignored_gradients):
    if grad_output is None or not ctx.needs_backward:
        return (None,) * ctx.input_count
    state = BackwardState.from_tensors(iter(ctx.saved_tensors))
    q_log, k_log, value, gate, _route, attention_mean, attention_log, *_ = ctx.needs_input_grad
    needs = GradientNeeds(q_log=q_log, k_log=k_log, value=value, gate=gate,
                          attention_mean=attention_mean, attention_log=attention_log)
    gradients = Gradients(*torch.ops.ark.log_feature_matrix_prefill_bwd(
        state.q_log,
        state.gate,
        ctx.scale,
        state.k_log,
        state.value,
        state.route,
        state.linear_log,
        state.attention_mean,
        state.attention_log,
        *state.workspaces,
        grad_output,
        ctx.q_dtype,
        ctx.k_dtype,
        ctx.layer_idx,
        ctx.strict_branch,
        list(needs),
    ))
    return (
        gradients.q_log,
        gradients.k_log,
        gradients.value,
        gradients.gate,
        None,
        gradients.attention_mean,
        gradients.attention_log,
        None,
        None,
        None,
        None,
    ) + (None,) * (ctx.input_count - 11)


torch.library.register_autograd(
    "ark::log_feature_matrix_prefill_fwd",
    chunk_log_state_backward,
    setup_context=chunk_log_state_setup_context,
)


_MAX_BATCH_TOKENS = 131072

def _inference_batch(
    args, scale, layer_idx, strict_positive, output_final_state, output_dtype=None, *, blended_out=None,
):

    result = chunk_log_state_fwd_blend(
        *args, scale=scale, synchronous_validation=layer_idx is None,
        retain_auxiliaries=False, output_dtype=output_dtype or args[2].dtype,
        return_linear=debug_enabled(),
        output_final_state=output_final_state,
        chunk_size=_FORWARD_CHUNK_SIZE,
        allow_fused_decay=False,
        blended_out=blended_out,
    )
    if strict_positive:
        _assert_strict_branch_survives_async(
            result.route, args[3], result.linear_log, layer_idx=layer_idx
        )
    output = _assert_finite_tensors_async(
        (result.output,),
        "FP32 log-state Ark forward produced a non-finite storage output",
    )[0]
    return output, result.final_state


def _inference_prefill(args, *, scale, layer_idx, strict_positive, output_final_state, output_dtype=None):
    """Run padded inference inputs; all public validation remains enabled."""
    q, _, v, _, _, attention_mean, _ = args
    B, T = q.shape[:2]
    step = max(1, _MAX_BATCH_TOKENS // T)
    if B <= step:
        return _inference_batch(args, scale, layer_idx, strict_positive, output_final_state, output_dtype)
    # The core validates complete shapes before each slice. Preserve errors
    # for mismatched batch dimensions rather than silently dropping extras.
    if any(x.shape[0] != B for x in args) or attention_mean.shape[:3] != q.shape[:3]:
        return _inference_batch(args, scale, layer_idx, strict_positive, output_final_state, output_dtype)
    output = torch.empty_like(
        attention_mean, dtype=output_dtype or v.dtype, memory_format=torch.contiguous_format,
    )
    final_state = None
    for lo in range(0, B, step):
        hi = min(B, lo + step)
        _, state = _inference_batch(
            tuple(x[lo:hi] for x in args), scale, layer_idx, strict_positive, output_final_state, output_dtype,
            blended_out=output[lo:hi],
        )
        if state is not None and final_state is None:
            final_state = LogArkState(
                *(
                    torch.empty((B, *x.shape[1:]), dtype=x.dtype, device=x.device)
                    for x in state
                )
            )
        if state is not None:
            for dst, src in zip(final_state, state):
                dst[lo:hi].copy_(src)
    return output, final_state


def normalized_ark_log_feature_prefill(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    attention_mean: torch.Tensor,
    attention_log_mass: torch.Tensor,
    *,
    scale: float,
    layer_idx: int | None = None,
    output_final_state: bool = False,
    strict_positive: bool = True,
    output_fp32: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, LogArkState]:
    """Run normalized prefill directly from exact log-features.

    The returned q/k cotangents are ``dL/dlog(phi)``.  In particular, callers
    may construct the inputs as ``log(1 + ELU(x))`` and let autograd apply its
    piecewise Jacobian without ever materializing ``1 + ELU(x)`` itself.
    Values must be BF16 or FP32 on NVIDIA SM90; unsupported dtypes/devices raise
    regardless of DEBUG_MODE. Log features may be FP16, BF16 or FP32 and
    retain their storage dtype at the prefill kernel boundary.

    ``output_fp32`` retains the actual blend accumulator for AMP training,
    including its no-grad checkpoint pass. It does not change value storage
    or recurrent-state storage and defaults to the input value dtype.

    Set ``strict_positive=False`` for maps such as ReLU whose structural zeros
    are represented by ``-inf``.
    """

    original_features, original_values = q_log.shape[-1], v.shape[-1]
    padded_features = max(16, 1 << (original_features - 1).bit_length())
    padded_values = max(16, 1 << (original_values - 1).bit_length())
    if padded_features != original_features:
        q_log = torch.nn.functional.pad(q_log, (0, padded_features - original_features), value=-float("inf"))
        k_log = torch.nn.functional.pad(k_log, (0, padded_features - original_features), value=-float("inf"))
    if padded_values != original_values:
        v = torch.nn.functional.pad(v, (0, padded_values - original_values))
        attention_mean = torch.nn.functional.pad(attention_mean, (0, padded_values - original_values))
    inputs = (q_log, k_log, v, raw_gate, route, attention_mean, attention_log_mass)
    needs_backward = torch.is_grad_enabled() and any(x.requires_grad for x in inputs)
    padded, original_length = _pad_final_chunk(
        *inputs, chunk_size=_FORWARD_CHUNK_SIZE,
    )
    # Both dispatch routes use the same inference sequence when no VJP is needed.
    if not needs_backward:
        output, state = _inference_prefill(
            padded,
            scale=float(scale),
            layer_idx=layer_idx,
            strict_positive=strict_positive,
            output_final_state=output_final_state,
            output_dtype=torch.float32 if output_fp32 else v.dtype,
        )
        output = output[:, :original_length, :, :original_values]
        if output_final_state:
            state = LogArkState(state.mean[..., :original_features, :original_values], state.log_mass[..., :original_features])
            return output, state
        return output
    result = torch.ops.ark.log_feature_matrix_prefill_fwd(
        *padded,
        float(scale),
        layer_idx,
        strict_positive,
        output_final_state,
        output_fp32,
        needs_backward,
    )
    output, final_mean, final_log = result[:3]
    output = output[:, :original_length, :, :original_values]
    if output_final_state:
        return output, LogArkState(final_mean[..., :original_features, :original_values], final_log[..., :original_features])
    return output


__all__ = ["normalized_ark_log_feature_prefill"]
