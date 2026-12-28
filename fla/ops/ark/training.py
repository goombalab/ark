"""Fused residual normalization and MLP projections for Ark training."""

import torch
from torch import nn

from fla.modules.fused_norm_gate import FusedRMSNormGated
from fla.modules.layernorm import RMSNorm, layer_norm_bwd, layer_norm_fwd
from fla.modules.linear import Linear, _separate_projection_products
from fla.modules.mlp import GatedMLP
from fla.utils import is_hopper_device


def supports_training_fusion(model, hidden):
    """Require ordinary, unwrapped FP32 modules under BF16 autocast.

    Keep MLP fusion limited to standard Ark blocks. Inspect hooks and weights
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
        # Keep the existing eligibility rules for modified blocks.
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


def _norm_backward(dy, dr, summed, weight, rstd):
    dx, dw, _, _ = layer_norm_bwd(
        dy.flatten(0, 1), summed, weight, None, rstd=rstd,
        dres=dr.flatten(0, 1) if dr is not None else None,
        is_rms_norm=True,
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
