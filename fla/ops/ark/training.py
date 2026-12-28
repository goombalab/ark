"""Fused normalization and projection autograd boundaries for Ark training."""

from typing import NamedTuple

import torch
from torch import nn

from fla.modules.fused_norm_gate import FusedRMSNormGated, _projected_gate_forward, layer_norm_gated_bwd
from fla.modules.layernorm import RMSNorm, layer_norm_bwd, layer_norm_fwd
from fla.modules.linear import (
    Linear,
    _finish_projection_gradients,
    _fp32_gradient_products,
    _packed_projection_forward,
    _packed_projection_products,
    _separate_projection_products,
    complete_lora_projections,
)
from fla.modules.mlp import GatedMLP
from fla.ops.ark.projections import prepare_projection_outputs
from fla.utils import is_hopper_device


class ResidualPair(NamedTuple):
    residual: torch.Tensor
    branch: torch.Tensor


def supports_training_fusion(model, hidden):
    """Require ordinary, unwrapped FP32 modules under BF16 autocast.

    Whole-block fusion bypasses module calls. Inspect live hooks and weights
    before the layer loop, including after conversion or parameter replacement.
    """
    if (torch.compiler.is_compiling() or not model.training or not torch.is_grad_enabled()
            or not hidden.is_cuda or hidden.dtype != torch.float32 or not hidden.numel()
            or not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16
            or not is_hopper_device(hidden.device) or hidden.shape[1] == 1):
        return False
    config = model.config
    if not (config.packed_projections and config.fuse_norm and config.fuse_swiglu
            and config.use_output_gate and config.use_output_norm):
        return False
    hooks = nn.modules.module
    if (hooks._global_forward_hooks or hooks._global_forward_pre_hooks
            or hooks._global_backward_hooks or hooks._global_backward_pre_hooks):
        return False
    for block in model.layers:
        children = block._modules
        attn, mlp = children.get("attn"), children.get("mlp")
        if attn is None or type(mlp) is not GatedMLP:
            return False
        attention = attn._modules
        inputs, outputs = attention.get("input_proj"), attention.get("o_proj")
        if (type(children.get("attn_norm")) is not RMSNorm or type(children.get("mlp_norm")) is not RMSNorm
                or type(attention.get("o_norm")) is not FusedRMSNormGated
                or type(inputs) is not Linear or type(outputs) is not Linear
                or not inputs.pack or not inputs._has_prepared_parameters()):
            return False
        # project_mlp and project_output consume only these weights. A bias
        # or a custom forward requires the ordinary module calls.
        projections = mlp._modules
        for proj in (projections.get("gate_proj"), projections.get("up_proj"),
                     projections.get("down_proj"), outputs._modules.get("output")):
            if type(proj) is not nn.Linear or proj._parameters.get("bias") is not None:
                return False
        for module in block.modules():
            if (not module.training or module._forward_hooks or module._forward_pre_hooks
                    or module._backward_hooks or module._backward_pre_hooks
                    or "forward" in vars(module) or "parametrizations" in module._modules):
                return False
            for param in module._parameters.values():
                if param is not None and (type(param) is not nn.Parameter or param.dtype != torch.float32
                                          or not param.requires_grad or not param.is_contiguous()):
                    return False
    return True


def _norm_forward(x, residual, weight, eps):
    # Only the GEMM operand is rounded. Saving the FP32 residual and keeping
    # the projection inside this autograd boundary also keeps its VJP FP32.
    y, _, rstd, summed = layer_norm_fwd(
        x.flatten(0, 1), weight, None, eps, residual.flatten(0, 1),
        out_dtype=torch.bfloat16, residual_dtype=torch.float32, is_rms_norm=True,
    )
    return y.view_as(x), rstd, summed


def _norm_backward(dy, dr, summed, weight, rstd, *, separate_add=False):
    dx, dw, _, _ = layer_norm_bwd(
        dy.flatten(0, 1), summed, weight, None, rstd=rstd,
        dres=dr.flatten(0, 1) if dr is not None else None,
        is_rms_norm=True, unfused_add=separate_add,
    )
    return dx.view_as(dy), dw


class _NormMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, gate, up, eps):
        y, rstd, summed = _norm_forward(x, residual, weight, eps)
        wg, wu = gate.bfloat16(), up.bfloat16()
        ctx.save_for_backward(y, weight, rstd, summed, wg, wu)
        return nn.functional.linear(y, wg), nn.functional.linear(y, wu), summed.view_as(x)

    @staticmethod
    def backward(ctx, dg, du, dr):
        y, weight, rstd, summed, wg, wu = ctx.saved_tensors
        dy, (dwg, dwu) = _separate_projection_products(
            y, (wg, wu), (dg, du), y.shape, (True, False, True, True),
        )
        dx, dw = _norm_backward(dy, dr, summed, weight, rstd)
        return dx, dx, dw, dwg, dwu, None


def project_mlp(mlp, norm, x, residual):
    gate, up, summed = _NormMLP.apply(
        x, residual, norm.weight, mlp.gate_proj.weight, mlp.up_proj.weight, norm.eps,
    )
    return summed, mlp.swiglu_linear(gate, up, mlp.down_proj.weight, None)


class _NormPacked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, branch, weight, eps, layout, indices, *params):
        y, rstd, summed = _norm_forward(x, branch, weight, eps)
        outputs, xb, wb = _packed_projection_forward(y, layout, params, None, indices)
        ctx.save_for_backward(xb, wb, weight, rstd, summed, *params)
        ctx.layout = layout
        ctx.set_materialize_grads(False)
        return summed.view_as(x), *outputs

    @staticmethod
    def backward(ctx, dr, *gs):
        xb, wb, weight, rstd, summed, *params = ctx.saved_tensors
        needs = (True, False, *ctx.needs_input_grad[6:])
        products = _packed_projection_products(gs, xb, wb, ctx.layout, xb.shape, needs)
        dy, _, *dp = _finish_projection_gradients(
            gs, None, None, params, ctx.layout, needs, *products,
        )
        dx, dw = _norm_backward(dy, dr, summed, weight, rstd, separate_add=True)
        return dx, dx, dw, None, None, None, *dp


def project_residual(attn, norm, pair):
    group = attn.input_proj
    names = group._training_names
    layout = group._execution_layouts[1]
    if attn.detach_inputs_for_aux_loss:
        layout = layout._replace(detach_index=names.index("router_proj"))
    indices = tuple(names.index(k) for k in ("v_proj", "f_proj", "router_proj"))
    summed, *parts = _NormPacked.apply(
        pair.residual, pair.branch, norm.weight, norm.eps, layout, indices, *group._execution_parameters[1],
    )
    values = dict(zip(names, parts, strict=True))
    if group.lora_bases:
        values = complete_lora_projections(values, group._modules, group.lora_bases)
    return summed, prepare_projection_outputs(attn, values)


class _GateLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, projection, activation, eps):
        y, rstd = _projected_gate_forward(x, gate, weight, None, activation, eps, True, torch.bfloat16)
        wb = projection.bfloat16()
        ctx.save_for_backward(x.contiguous().flatten(0, 2), gate, weight, rstd, y, wb)
        ctx.activation, ctx.eps = activation, eps
        out = torch.mm(y.view(-1, wb.shape[1]), wb.t(), out_dtype=torch.float32)
        return out.view(*x.shape[:2], -1)

    @staticmethod
    def backward(ctx, grad):
        x, gate, weight, rstd, y, wb = ctx.saved_tensors
        dy, dprojection = _fp32_gradient_products(
            grad.flatten(0, 1), y.view(-1, wb.shape[1]), wb, True, True, higher_order=False,
        )
        dx, dg, dw, _, _ = layer_norm_gated_bwd(
            dy.view_as(x), x, gate.contiguous().view_as(x), weight, None,
            activation=ctx.activation, eps=ctx.eps, rstd=rstd, is_rms_norm=True,
            compute_input_grad=True, compute_gate_grad=True, compute_weight_grad=True, compute_bias_grad=False,
        )
        return dx.view_as(y), dg.view_as(y), dw, dprojection, None, None


def project_output(attn, x, gate):
    norm = attn.o_norm
    return _GateLinear.apply(x, gate, norm.weight, attn.o_proj.output.weight, norm.activation, norm.eps)
