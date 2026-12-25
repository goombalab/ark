"""Linear execution, weight packing and autograd with explicit precision.

Single and grouped linear calls share dtype and gradient handling. Linear
owns storage prepared at construction or explicit conversion/loading; training
uses temporary casts and inference reads that allocation.
Model-specific selection, attention layouts and features belong to callers.
"""
import ctypes
import linecache
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import is_fake
from torch._subclasses.functional_tensor import FunctionalTensorMode
from torch.utils._python_dispatch import is_in_torch_dispatch_mode
import triton
import triton.language as tl

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

try:
    from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2
except ImportError:
    async_copy = mma_v2 = None

try:
    from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma, warpgroup_mma
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
except ImportError:
    # Triton builds without these primitives still support ordinary Linear.
    mbarrier = tma = warpgroup_mma = TensorDescriptor = None

from fla.debug_utils import debug_enabled
from fla.ops.utils import eager_cuda_launchers
from fla.ops.utils.matmul import matmul_fp32_bf16, matmul_tile
from fla.ops.utils.pack import pack_tensors_kernel
from fla.utils import host_cdiv, is_hopper_device


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%% Projection definitions and Linear %%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

class PackedLinearOperands(NamedTuple):
    weight: torch.Tensor
    bias: torch.Tensor | None
    widths: tuple[int, ...]


class LinearOverlap(NamedTuple):
    """Launch settings for a small BF16 inference projection.

    TMA consumes a programmatic release from the producer. Staged loading
    can attach an early edge during graph capture.
    """

    method: Literal["staged", "tma"]
    columns: int = 64
    stages: int = 0
    early_panels: int = 0
    interleave_groups: int = 1


@dataclass(frozen=True, eq=False)
class Projection:
    """A parameter-free declaration of a base or LoRA-adapted projection.

    A LoRA declaration references the exact base object registered in its Linear
    group. Its output is base(x) + up(down(x)); the base output remains available.
    amp_output_dtype controls the supported FP32-weight/BF16-autocast output,
    not parameter storage or ordinary inference. None keeps the default dtype.
    """
    in_features: int | None = None
    out_features: int | None = None
    bias: bool = False
    base_proj: "Projection | None" = None
    lora_dim: int | None = None
    amp_output_dtype: torch.dtype | None = None

    def __post_init__(self):
        if self.amp_output_dtype not in (None, torch.bfloat16, torch.float32):
            raise ValueError("amp_output_dtype must be None, torch.bfloat16 or torch.float32")
        if self.base_proj is not None and self.amp_output_dtype == torch.float32:
            raise ValueError("FP32 AMP output is supported only for a base projection")
        if self.base_proj is None:
            if (self.in_features is None or self.out_features is None
                    or self.in_features <= 0 or self.out_features <= 0 or self.lora_dim is not None):
                raise ValueError("a base projection requires positive input/output dimensions")
        elif (self.in_features is not None or self.out_features is not None or self.bias
              or not isinstance(self.base_proj, Projection) or self.base_proj.base_proj is not None
              or self.lora_dim is None or self.lora_dim <= 0):
            raise ValueError("a LoRA projection requires a base projection and positive lora_dim only")


class Linear(nn.Module):
    """Own projection Parameters, optionally backed by one contiguous allocation.

    Parameters remain separate leaves so hooks, freezing and optimizer policies
    belong to each projection. Storage is assembled only at construction, explicit
    device/dtype conversion, copying, or checkpoint loading; never in forward.
    """

    def __init__(self, projections: dict[str, Projection], *, pack=True, device=None, dtype=None):
        """Declare projections and choose their storage and execution contract.

        ``pack=False`` executes each projection or declared LoRA sequence
        independently, with native autograd and ordinary autocast. Biased
        BF16/autocast row views use native 2D addmm to keep bias before output
        rounding; hooks and overrides retain their module calls. It has no
        hidden grouped execution or custom training dispatch. An
        explicit ``amp_output_dtype=torch.float32`` declaration is the exception:
        FP32-weight/BF16-autocast execution calls that native linear with FP32
        input and autocast locally disabled.

        ``pack=True`` enables owned packed parameter storage and packed
        execution when eligible. Packed BF16 AMP uses BF16 operands with FP32
        accumulation; ``amp_output_dtype=torch.float32`` retains the FP32 result
        instead of rounding it to BF16. It does not request FP32 operands.
        Completed packed outputs split into views,
        which may be noncontiguous. Request names through ``contiguous_outputs``
        in forward when a consumer requires contiguous storage.
        """
        super().__init__()
        if not projections or not all(isinstance(spec, Projection) for spec in projections.values()):
            raise ValueError("Linear requires named Projection declarations")
        if len({id(spec) for spec in projections.values()}) != len(projections):
            raise ValueError("each Projection must have exactly one registered name")
        self.pack = bool(pack)
        self.specifications = dict(projections)
        self.output_names = tuple(projections)
        base_names = {id(spec): name for name, spec in projections.items() if spec.base_proj is None}
        self.base_names = tuple(base_names.values())
        fp32_names = tuple(name for name, spec in projections.items()
                           if spec.amp_output_dtype == torch.float32)
        if fp32_names and fp32_names != (self.base_names[-1],):
            raise ValueError("FP32 AMP output must be the last base projection")
        self._fp32_output = fp32_names[0] if fp32_names else None
        self.lora_bases = {}
        for name, spec in projections.items():
            if spec.base_proj is not None:
                if id(spec.base_proj) not in base_names:
                    raise ValueError(f"{name}: base_proj must reference a Projection in this group")
                self.lora_bases[name] = base_names[id(spec.base_proj)]
        inputs = {spec.in_features for spec in projections.values() if spec.base_proj is None}
        if len(inputs) != 1:
            raise ValueError("projections sharing an input must have the same in_features")
        self.in_features = inputs.pop()
        self.lora_features = {name: (projections[name].lora_dim, projections[base].out_features)
                              for name, base in self.lora_bases.items()}
        widths = {name: projections[name].out_features for name in self.base_names}
        # Match main's inference bundle: base projections, then LoRA downs.
        widths.update({name + ".0": rank for name, (rank, _) in self.lora_features.items()})
        self.names = tuple(widths)
        self.widths = tuple(widths.values())
        self.bias_names = tuple(name for name in self.base_names if projections[name].bias)
        self.output_width = sum(self.widths)
        self.storage_width = triton.cdiv(self.output_width, 64) * 64
        for name in projections:
            if not isinstance(name, str) or not name or "." in name or hasattr(type(self), name) or name in self.__dict__ or name in ("weight", "bias"):
                raise ValueError(f"projection name {name!r} conflicts with the Linear interface")
        for name in self.base_names:
            self.add_module(name, nn.Linear(
                self.in_features, projections[name].out_features, bias=projections[name].bias,
                device=device, dtype=dtype,
            ))
        for name, (rank, width) in self.lora_features.items():
            self.add_module(name, nn.Sequential(
                nn.Linear(self.in_features, rank, bias=False, device=device, dtype=dtype),
                nn.Linear(rank, width, bias=False, device=device, dtype=dtype),
            ))
        # These are backing allocations for registered Parameters, not extra
        # model-state buffers. Registering them again would duplicate distributed
        # broadcasts and state synchronization of the same parameter storage.
        self._packed_weight = None
        self._packed_bias = None
        self._prepare_storage()
        self.register_load_state_dict_post_hook(Linear._after_load)
        # Transformers loads native and sharded tensors into their leaf modules.
        # Keep the lifecycle with this allocation owner, including assign=True.
        for child in self.modules():
            if isinstance(child, nn.Linear):
                child.register_load_state_dict_pre_hook(self._before_child_load)
                child.register_load_state_dict_post_hook(self._after_child_load)

    @property
    def weight(self):
        """The logical parameter of a single-projection Linear."""
        if len(self.output_names) != 1:
            raise AttributeError("a projection group has no single weight")
        return self.get_submodule(self.output_names[0]).weight

    @property
    def bias(self):
        if len(self.output_names) != 1:
            raise AttributeError("a projection group has no single bias")
        return self.get_submodule(self.output_names[0]).bias

    def _before_child_load(self, child, state_dict, prefix, *args):
        child._linear_parameter_policies = {
            name: {tag: getattr(parameter, tag) for tag in ("_no_weight_decay", "_no_reinit")
                   if hasattr(parameter, tag)}
            for name, parameter in child.named_parameters(recurse=False)
        }

    def _after_child_load(self, child, incompatible_keys):
        for name, policies in child.__dict__.pop("_linear_parameter_policies", {}).items():
            for tag, value in policies.items():
                setattr(getattr(child, name), tag, value)
        self._after_load(self, incompatible_keys)

    @property
    def storage_dtype(self):
        module = self._modules[self.base_names[0]]
        weight = module._parameters.get("weight")
        # Parametrizations expose their computed weight through a property.
        return (module.weight if weight is None else weight).dtype

    @property
    def requires_contiguous_input(self):
        """Whether biased native calls need contiguous rows before BF16 rounding.

        Unobserved native projections can flatten packed rows into addmm without
        copying. Hooks and overrides retain their original three-dimensional
        input and module-call semantics, so producers must supply contiguous
        storage when they require the contiguous native bias epilogue.
        """
        if not self.bias_names:
            return False
        if (type(self) is not Linear or "forward" in self.__dict__
                or self._forward_hooks or self._forward_pre_hooks
                or self._backward_hooks or self._backward_pre_hooks
                or not _can_bypass_module_calls(self._modules.values())):
            return True
        for name in self.bias_names:
            module = self._modules[name]
            if type(module) is not nn.Linear:
                return True
            # Inspect live Parameters without repeated Module.__getattr__ calls.
            # Explicit instance attributes retain ordinary lookup precedence.
            attributes = module.__dict__
            parameters = attributes["_parameters"]
            if "weight" in parameters and "bias" in parameters:
                weight = attributes.get("weight", parameters["weight"])
                bias = attributes.get("bias", parameters["bias"])
            else:
                weight, bias = module.weight, module.bias
            if torch.overrides.has_torch_function((weight, bias)):
                return True
        return False

    def weight_views(self):
        return tuple(self.get_submodule(name).weight for name in self.names)

    @torch.no_grad()
    def _prepare_storage(self):
        # Rebuild declared layout metadata when constructing or restoring state.
        self._training_names = (tuple(name for name in self.names if name != self._fp32_output)
                                + (self._fp32_output,)) if self._fp32_output else self.names
        widths = dict(zip(self.names, self.widths))
        self._training_widths = tuple(widths[name] for name in self._training_names)
        self._training_pads = tuple(((width + 63) // 64) * 64 for width in self._training_widths)
        if not self.pack:
            return
        weights = self.weight_views()
        self._packed_weight = F.pad(torch.cat([p.detach() for p in weights]),
                            (0, 0, 0, self.storage_width - self.output_width))
        self._packed_bias = self._packed_weight.new_zeros(self.storage_width) if self.bias_names else None
        offset = 0
        for name, width in zip(self.names, self.widths):
            module = self.get_submodule(name)
            module.weight.set_(self._packed_weight[offset:offset + width])
            if module.bias is not None:
                self._packed_bias[offset:offset + width].copy_(module.bias)
                module.bias.set_(self._packed_bias[offset:offset + width])
            offset += width
        self._prepared_parameters = tuple(
            (name, self.get_submodule(name).weight, self.get_submodule(name).bias)
            for name in self.names
        )
        # Parameter identity and layout change only at this owner's explicit
        # storage lifecycle boundaries. Keep the immutable execution metadata
        # here rather than rebuilding it for every differentiable forward.
        self._execution_parameters = []
        self._execution_layouts = []
        for amp in (False, True):
            names = self._training_names if amp else self.names
            modules = tuple(self.get_submodule(name) for name in names)
            params = [module.weight for module in modules]
            bias_ids = []
            for module in modules:
                bias_ids.append(None if module.bias is None else len(params))
                if module.bias is not None:
                    params.append(module.bias)
            self._execution_parameters.append(tuple(params))
            self._execution_layouts.append(PackedProjectionLayout(
                self._training_widths if amp else self.widths,
                self._training_pads if amp else self.widths,
                tuple(bias_ids), None, amp and self._fp32_output is not None,
            ))

        # Read-only view of existing storage, rebuilt only by its owner.
        inference_weight = self._packed_weight
        if self._packed_bias is None:
            inference_width = host_cdiv(self.output_width, 8) * 8
            if inference_width != inference_weight.shape[0]:
                inference_weight = inference_weight[:inference_width]
        self._inference_operands = PackedLinearOperands(
            inference_weight, self._packed_bias, self.widths)

    def _has_prepared_parameters(self):
        # Direct Parameter replacement leaves the explicit backing allocation
        # intact. Use live module calls until loading/conversion prepares it.
        for name, weight, bias in self._prepared_parameters:
            module = (self._modules[name] if name in self._modules else
                      self._modules[name[:-2]][0])
            parameters = module._parameters
            if parameters.get("weight") is not weight or parameters.get("bias") is not bias:
                return False
        return True

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._prepare_storage()
        return result

    def __setstate__(self, state):
        super().__setstate__(state)
        self._prepare_storage()

    @staticmethod
    def _after_load(module, incompatible_keys):
        # assign=True may replace Parameters. Ordinary copying loads keep their
        # existing allocation, including addresses used by captured CUDA graphs.
        if not module.pack or any(p.is_meta for p in module.parameters()):
            return
        if not module._has_prepared_parameters():
            module._prepare_storage()
            return
        offset = 0
        for name, width in zip(module.names, module.widths):
            child = module.get_submodule(name)
            if (child.weight.device != module._packed_weight.device
                    or child.weight.data_ptr() != module._packed_weight[offset:].data_ptr()
                    or (child.bias is not None and child.bias.data_ptr() != module._packed_bias[offset:].data_ptr())):
                module._prepare_storage()
                break
            offset += width

    def supports_weight_overlap(self, x, overlap_weights: LinearOverlap):
        """Check whether the next call can use the selected inference schedule."""
        if (
            self.training or torch.is_grad_enabled() or torch.is_autocast_enabled("cuda")
            or debug_enabled() or not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 3 or x.shape[1] != 1
            or not 0 < x.shape[0] <= 16 or not x.is_contiguous()
            or not is_hopper_device(x.device)
            or not self.pack or self.lora_features or "forward" in self.__dict__
            or self._forward_hooks or self._forward_pre_hooks or self._backward_hooks or self._backward_pre_hooks
            or not self._has_prepared_parameters() or not _can_bypass_module_calls(tuple(self.modules())[1:])
        ):
            return False
        weight, bias, widths = self._inference_operands
        k = x.shape[-1]
        width = host_cdiv(sum(widths), 8) * 8
        if (
            weight.dtype != x.dtype or weight.device != x.device or not weight.is_contiguous()
            or weight.shape[0] < width or weight.shape[1] != k
            or torch.overrides.has_torch_function((x, weight) if bias is None else (x, weight, bias))
            or is_in_torch_dispatch_mode(include_infra_modes=False)
        ):
            return False
        method = overlap_weights.method
        tile_rows = 8 if x.shape[0] <= 8 else 16
        if method == "tma":
            return (
                warpgroup_mma is not None and bias is None and len(widths) == 1 and widths[0] == weight.shape[0]
                and overlap_weights.columns in (32, 64) and overlap_weights.interleave_groups >= 1
                and width % (overlap_weights.columns * overlap_weights.interleave_groups) == 0
                and k % 256 == 0 and 1 <= overlap_weights.stages <= k // 256
                and 0 <= overlap_weights.early_panels <= overlap_weights.stages
                and overlap_weights.stages * (64 + tile_rows) * 512 <= 229376
            )
        if method != "staged" or mma_v2 is None:
            return False
        if (torch.compiler.is_compiling() or torch.cuda.current_device() != x.device.index
                or not torch.cuda.is_current_stream_capturing() or x.storage_offset() % 8 or k % 512):
            return False
        return (
            k >= 1024
            and bias is not None and bias.dtype == x.dtype and bias.device == x.device
            and bias.is_contiguous() and bias.numel() >= width
        )

    def _early_weight_load_config(self) -> LinearOverlap:
        columns = 64 if self.output_width % 64 == 0 else 32
        stages = min(4, self.in_features // 256)
        return LinearOverlap("tma", columns=columns, stages=stages, early_panels=min(3, stages))

    def can_load_weights_early(self, x) -> bool:
        """Check eligibility before the producer decides whether to signal early."""
        return self.supports_weight_overlap(x, self._early_weight_load_config())

    def forward(
        self, x, *, contiguous_outputs=(), detach_input=None,
        overlap_weights: LinearOverlap | None = None, load_weights_early: bool = False,
    ):
        if load_weights_early:
            overlap_weights = self._early_weight_load_config()
        if (overlap_weights is not None and detach_input is None
                and self.supports_weight_overlap(x, overlap_weights)):
            operands = self._inference_operands
            result = _linear_weight_overlap(x, operands, overlap_weights)
            if result is not None:
                outputs = split_packed_outputs(
                    result[..., :sum(operands.widths)], operands.widths,
                    tuple(self.names.index(name) for name in contiguous_outputs),
                )
                return dict(zip(self.names, outputs, strict=True))

        fp32_output = self._fp32_output
        storage_dtype = self.storage_dtype
        amp = (storage_dtype == torch.float32 and x.is_cuda
               and torch.is_autocast_enabled("cuda")
               and torch.get_autocast_dtype("cuda") == torch.bfloat16)
        if not self.pack:
            outputs = {}
            for name in self.base_names:
                module = self._modules[name]
                operand = x.detach() if name == detach_input else x
                if amp and name == fp32_output:
                    # This declaration requests FP32 arithmetic, not a BF16
                    # result cast after native autocast has rounded it.
                    with torch.autocast("cuda", enabled=False):
                        outputs[name] = module(operand.float())
                elif (self.specifications[name].bias and operand.ndim == 3
                      and operand.is_cuda and not operand.is_contiguous()
                      and operand.stride(-1) == 1
                      and (operand.shape[0] == 1 or operand.shape[1] == 1
                           or operand.stride(0) == operand.shape[1] * operand.stride(1))
                      and (amp or (storage_dtype == operand.dtype == torch.bfloat16
                                   and not torch.is_autocast_enabled("cuda")))):
                    # A packed row view can feed native addmm directly. Native
                    # linear on a strided 3D operand otherwise rounds its dot
                    # product before adding bias. Retain the contiguous native
                    # projection's bias epilogue and sole BF16 output rounding.
                    if (not self.requires_contiguous_input and type(module) is nn.Linear
                            and module.bias is not None
                            and not torch.overrides.has_torch_function((operand, module.weight, module.bias))):
                        matrix = operand.view(-1, operand.shape[-1])
                        if is_in_torch_dispatch_mode(include_infra_modes=False):
                            # Keep the contraction visible to user dispatch modes.
                            result = torch.addmm(module.bias, matrix, module.weight.t())
                        else:
                            result = F.linear(matrix, module.weight, module.bias)
                        outputs[name] = result.view(*operand.shape[:-1], result.shape[-1])
                    else:
                        # Preserve 3D child calls, hooks and replacement results.
                        outputs[name] = module(operand)
                else:
                    outputs[name] = module(operand)
            for name, base in self.lora_bases.items():
                operand = x.detach() if name == detach_input else x
                outputs[name] = outputs[base] + self._modules[name](operand)
            return ({name: outputs[name] for name in self.output_names}
                    if self.lora_bases else outputs)
        # Main's BF16 training calls preserve each module's rounding and
        # input-gradient accumulation; production FP32 AMP stays packed.
        bf16 = (not self.training and storage_dtype == x.dtype == torch.bfloat16
                and x.is_cuda and not torch.is_autocast_enabled("cuda"))
        # Ordinary base calls check their own hooks in project_linear. Only
        # packed execution and complete LoRA sequences bypass those calls.
        # The owner's own hooks still run through its normal Module invocation.
        # Flat groups can inspect their live children directly. Recurse if
        # LoRA or a subsequently attached child introduces descendants.
        inspected = self._modules.values()
        if any(module is not None and module._modules for module in inspected):
            inspected = (module for module in self.modules() if module is not self)
        hooked = not _can_bypass_module_calls(inspected)
        if (not hooked and x.ndim == 3 and x.numel() and (amp or bf16)
                and is_hopper_device(x.device) and self._has_prepared_parameters()):
            names = self._training_names if amp else self.names
            widths = self._training_widths if amp else self.widths
            packed = None if amp else self._inference_operands
            params, layout = (), None
            # BF16 inference already owns its operands. Backward layout and
            # parameter lists are needed only by differentiable or AMP execution.
            if amp or torch.is_grad_enabled():
                params = self._execution_parameters[1 if amp else 0]
                layout = self._execution_layouts[1 if amp else 0]
                if detach_input is not None:
                    layout = layout._replace(detach_index=names.index(detach_input))
                # Aligned, unbiased training groups already own the required layout.
                if amp and not self.bias_names and names == self.names and layout.pads == self.widths:
                    packed = PackedLinearOperands(self._packed_weight, None, widths)
            outputs = project_packed_linear(
                x, params, layout, packed=packed,
                materialize_indices=tuple(names.index(name) for name in contiguous_outputs),
            )
        else:
            outputs = {}
            remaining = self.names
            modules = self._modules if not self.lora_features else {
                name + ".0" if name in self.lora_features else name:
                module[0] if name in self.lora_features else module
                for name, module in self.named_children()
            }
            prepared = x.to(torch.bfloat16) if amp else None
            if not hooked:
                shared = tuple(name for name in remaining if name not in (fp32_output if amp else None, detach_input))
                unbiased = tuple(name for name in shared if name not in outputs
                                 and modules[name].bias is None)
                if unbiased:
                    outputs.update(zip(unbiased, project_linear(
                        tuple(modules[name] for name in unbiased), x,
                        prepared_input=prepared,
                    )))
                remaining = tuple(name for name in remaining if name not in outputs)
            for name in remaining:
                if hooked and name.endswith(".0") and name[:-2] in self.lora_features:
                    # Preserve the sequence and child hooks with one complete
                    # sequence call instead of separately invoking its stages.
                    outputs[name[:-2]] = self.get_submodule(name[:-2])(x)
                else:
                    outputs[name] = project_linear(
                        modules[name], x.detach() if name == detach_input else x,
                        output_fp32=amp and name == fp32_output,
                    )
            if self.lora_bases:
                outputs = complete_lora_projections(outputs, self._modules, self.lora_bases, grouped=False)
            return {name: outputs[name] for name in self.output_names}
        outputs = dict(zip(names, outputs))
        if not self.lora_bases:
            return outputs
        outputs = complete_lora_projections(outputs, self._modules, self.lora_bases)
        return {name: outputs[name] for name in self.output_names}


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%% Packing and output preparation %%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

@triton.jit(do_not_specialize=["M"])
def finish_packed_outputs_kernel(
    Y, Bias, Outputs, M, N: tl.constexpr,
    WIDTHS: tl.constexpr, PADS: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    start = 0
    group = 0
    for i in tl.static_range(len(WIDTHS)):
        size = tl.cast(M, tl.int64) * WIDTHS[i]
        blocks = tl.cdiv(size, BLOCK)
        if WIDTHS[i] > 0:
            if pid >= group and pid < group + blocks:
                offset = (pid - group) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
                row = offset // WIDTHS[i]
                col = offset % WIDTHS[i] + start
                value = tl.load(Y + row * N + col, offset < size, other=0).to(tl.float32)
                if Bias is not None:
                    value += tl.load(Bias + col, offset < size, other=0).to(tl.float32)
                tl.store(Outputs[i] + offset, value, offset < size)
        group += blocks
        start += PADS[i]


@lru_cache(None)
def _finish_packed_outputs_compiler_kernel(arity):
    # wrap_triton recognizes only top-level tensor arguments. Rebuild the
    # output tuple inside a flat launch adapter, retaining the owned kernel's
    # arithmetic for every arity. linecache lets triton.jit inspect this source
    # without creating generated files or adding model-storage state.
    outputs = [f"Output{i}" for i in range(arity)]
    signature = ", ".join([
        "Y", "Bias", *outputs, "M", "N: tl.constexpr",
        "WIDTHS: tl.constexpr", "PADS: tl.constexpr", "BLOCK: tl.constexpr",
    ])
    source = (
        f"def finish_packed_outputs_compiler_kernel({signature}):\n"
        f"    finish_packed_outputs_kernel(Y, Bias, ({', '.join(outputs)},), "
        "M, N, WIDTHS, PADS, BLOCK)\n"
    )
    filename = f"<{__name__}.finish_packed_outputs_compiler_kernel_{arity}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    namespace = {"__name__": __name__, "tl": tl,
                 "finish_packed_outputs_kernel": finish_packed_outputs_kernel}
    exec(compile(source, filename, "exec"), namespace)
    return triton.jit(namespace["finish_packed_outputs_compiler_kernel"], do_not_specialize=["M"])


def finish_packed_outputs(y, bias, widths, pads, fp32_last):
    """Fuse bias addition and the existing output-dtype boundaries.

    The optional last output retains FP32; other outputs round once to BF16.
    Each output owns contiguous storage, as required by downstream projections.
    """
    outputs = tuple(
        torch.empty((*y.shape[:-1], width), device=y.device,
                    dtype=torch.float32 if fp32_last and i == len(widths) - 1 else torch.bfloat16)
        for i, width in enumerate(widths)
    )
    widths, pads = tuple(widths), tuple(pads)
    rows = y.numel() // y.shape[-1]
    # Larger BF16 output matrices amortize block scheduling with more elements
    # per block. Keep the established launch for small and FP32-tail groups.
    block = 1024 if not fp32_last and rows >= 1024 and y.shape[-1] >= 1024 else 256
    blocks = sum((rows * width + block - 1) // block for width in widths)
    if blocks:
        if type(y) is not torch.Tensor and is_fake(y):
            kernel = _finish_packed_outputs_compiler_kernel(len(widths))
            torch.library.wrap_triton(kernel)[(blocks,)](
                y, bias, *outputs, rows, y.shape[-1], widths, pads, block,
            )
        else:
            finish_packed_outputs_kernel[(blocks,)](
                y, bias, outputs, rows, y.shape[-1], widths, pads, block,
            )
    return outputs


class PackedProjectionLayout(NamedTuple):
    """Projection widths, parameter ownership and output precision in packed order."""

    widths: tuple[int, ...]
    pads: tuple[int, ...]  # Padded widths, not padding amounts.
    bias_ids: tuple[int | None, ...]  # Bias indices in params; None means no bias.
    detach_index: int | None  # Projection excluded from input-gradient accumulation.
    fp32_last: bool  # Keep the last output in FP32 instead of BF16.


def pack_linear_weights(params, layout, x):
    """Pack Linear's contiguous parameter rows, retaining fused bias packing."""
    widths, pads = tuple(layout.widths), tuple(layout.pads)
    if type(x) is not torch.Tensor and is_fake(x):
        # Retain packing's casts and structural zeros in the AOT graph; concrete
        # tensors use the fused packing launch below.
        weights = torch.cat(tuple(
            F.pad(weight.to(torch.bfloat16), (0, 0, 0, pad - width))
            for weight, width, pad in zip(params[:len(widths)], widths, pads)
        ), 0)
        bias = torch.cat(tuple(
            F.pad(params[j].to(torch.bfloat16), (0, pad - width)) if j is not None
            else x.new_zeros(pad, dtype=torch.bfloat16)
            for j, width, pad in zip(layout.bias_ids, widths, pads)
        ), 0)
        return weights, bias
    k = x.shape[-1]
    rows = sum(pads)
    w = torch.empty((rows, k), device=x.device, dtype=torch.bfloat16)
    b = torch.empty(rows, device=x.device, dtype=torch.bfloat16)
    weights = tuple(params[:len(widths)])
    pack_tensors_kernel[sum((n * k + 1023) // 1024 for n in pads),](
        weights, w, widths, pads, None, rows, k, 1, 1024, 0,
        tuple(params[j] if j is not None else None for j in layout.bias_ids), b,
    )
    return (w, b)


def pack_linear_gradients(gs, widths, pads, shape, xb):
    widths, pads = tuple(widths), tuple(pads)
    rows, columns = shape[0] * shape[1], sum(pads)
    if not gs:
        return xb.new_empty((rows, columns))
    # Native concatenation already implements the complete operation when no
    # padding, absent cotangents or dtype conversion needs to be fused.
    if gs and widths == pads:
        if all(g is not None and g.dtype == torch.bfloat16 for g in gs):
            return torch.cat(gs, -1).reshape(rows, columns)
        if all(g is None or g.dtype == torch.bfloat16 for g in gs):
            # AOT backward can arrive with absent output cotangents. Retain a
            # native, traceable concatenation and explicit structural zeros.
            pieces = tuple(g if g is not None else xb.new_zeros((*shape[:-1], width))
                           for g, width in zip(gs, widths))
            return torch.cat(pieces, -1).reshape(rows, columns)
    if torch.compiler.is_compiling() or (type(xb) is not torch.Tensor and is_fake(xb)):
        pieces = tuple(
            F.pad(g.to(torch.bfloat16), (0, pad - width)) if g is not None
            else xb.new_zeros((*shape[:-1], pad))
            for g, width, pad in zip(gs, widths, pads)
        )
        return torch.cat(pieces, -1).reshape(rows, columns)
    out = torch.empty((rows, columns), device=xb.device, dtype=torch.bfloat16)
    blocks = 0
    strides = []
    for g, pad in zip(gs, pads):
        blocks += (rows * pad + 1023) // 1024
        if g is None:
            strides.append((None, 0, 0))
        else:
            batch_stride, token_stride, column_stride = g.stride()
            flat_rows = g.shape[0] == 1 or batch_stride == g.shape[1] * token_stride
            # Triton specializes tuple elements independently of the outer argument.
            # A fixed low nibble keeps a length-dependent batch pitch out of the key.
            strides.append((None if flat_rows else (batch_stride << 4) | 3, token_stride, column_stride))
    strides = None if all(g is None or g.is_contiguous() for g in gs) else tuple(strides)
    pack_tensors_kernel[(blocks,)](
        tuple(gs), out, widths, pads, strides, rows, columns, shape[1], 1024, 1,
        ENCODED_BATCH_STRIDE=True,
    )
    return out


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%% Linear forward execution %%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

@triton.jit
def _biased_projection_kernel(
    X, Weight, Bias, Output,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BK: tl.constexpr,
):
    """Add bias to the FP32 accumulator before the sole BF16 output rounding."""
    rows = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1).to(tl.int64) * 32 + tl.arange(0, 32)
    offsets = tl.arange(0, BK)
    acc = tl.full((16, 32), 0, tl.float32)
    for block in range(tl.cdiv(K, BK)):
        keys = block * BK + offsets
        x = tl.load(
            X + rows[:, None] * K + keys[None, :],
            (rows[:, None] < M) & (keys[None, :] < K), 0,
        )
        weight = tl.load(
            Weight + cols[None, :] * K + keys[:, None],
            (cols[None, :] < N) & (keys[:, None] < K), 0,
        )
        acc = tl.dot(x, weight, acc, input_precision="tf32x3")
    acc += tl.load(Bias + cols, cols < N, 0).to(tl.float32)[None, :]
    tl.store(
        Output + rows[:, None] * N + cols[None, :], acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit(do_not_specialize=["M"])
def split_packed_outputs_kernel(Y, OUT, WIDTHS: tl.constexpr, SELECTED: tl.constexpr,
                       M, N: tl.constexpr, ALIGN: tl.constexpr, BLOCK: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    start = 0
    first = 0
    output_start = 0
    M = tl.cast(M, tl.int64)
    for i in tl.static_range(len(WIDTHS)):
        width = WIDTHS[i]
        if SELECTED[i]:
            count = tl.cdiv(M * width, BLOCK)
            if (block >= first) & (block < first + count):
                idx = (block - first) * BLOCK + tl.arange(0, BLOCK)
                row = idx // width
                col = idx % width
                value = tl.load(Y + row * N + start + col, idx < M * width, 0)
                tl.store(OUT + output_start + idx, value, idx < M * width)
            first += count
            output_start += tl.cdiv(M * width, ALIGN) * ALIGN
        start += width


def split_packed_outputs(y, widths, materialize_indices):
    """Split completed projections, copying only requested contiguous outputs."""
    if not materialize_indices:
        return (y.split(widths, -1) if torch.overrides.has_torch_function_unary(y)
                else torch.split_with_sizes(y, widths, -1))
    shape = y.shape[:-1]
    rows = y.numel() // y.shape[-1]
    selected = tuple(i in materialize_indices for i in range(len(widths)))
    # Keep each materialized view 16-byte aligned at every token count.
    # Its alignment remains independent of preceding stream lengths.
    alignment = 16 // y.element_size()
    sizes = tuple(host_cdiv(rows * width, alignment) * alignment if keep else 0
                  for width, keep in zip(widths, selected))
    storage = torch.empty((sum(sizes),), device=y.device, dtype=y.dtype)
    outputs = []
    offset = 0
    for i, width in enumerate(widths):
        if selected[i]:
            outputs.append(storage.as_strided((*shape, width), (shape[1] * width, width, 1), offset))
            offset += sizes[i]
        else:
            outputs.append(None)
    blocks = sum(host_cdiv(rows * w, 1024) for i, w in enumerate(widths) if selected[i])
    if blocks:
        split_packed_outputs_kernel[(blocks,)](
            y, storage, tuple(widths), selected, rows, y.stride(-2), alignment, 1024,
        )
    return tuple(output if output is not None else view
                 for output, view in zip(outputs, y.split(widths, -1)))


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%% Linear backward execution %%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

# Compensated products and decomposition live in fla.ops.utils.matmul.
# Linear gradient bookkeeping stays with the autograd adapters below.

# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%% Linear autograd and compiler adapters %%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


def _apply_training_projection(function, *args):
    # Dynamo traces backward while building the forward graph. Keep its
    # backward-only AMP scopes from changing the surrounding forward context.
    if torch.compiler.is_compiling():
        with torch.autocast("cuda", enabled=torch.is_autocast_enabled("cuda"),
                            dtype=torch.get_autocast_dtype("cuda")):
            return function.apply(*args)
    return function.apply(*args)


def _can_bypass_module_calls(modules):
    """Whether direct projection execution preserves Module call semantics."""
    hooks = nn.modules.module
    # A hook-free Identity attached below a projection changes neither its
    # arithmetic nor its call semantics. Live hooks still prevent bypass.
    return not (hooks._global_forward_hooks or hooks._global_forward_pre_hooks
                or hooks._global_backward_hooks or hooks._global_backward_pre_hooks
                or any(type(module) not in (nn.Linear, nn.Sequential, nn.Identity)
                       or module._forward_hooks or module._forward_pre_hooks
                       or module._backward_hooks or module._backward_pre_hooks
                       or "forward" in module.__dict__
                       or "parametrizations" in module.__dict__ or "parametrizations" in module._modules
                       or "parametrizations" in module._parameters or "parametrizations" in module._buffers
                       for module in modules if module is not None))


if warpgroup_mma is not None:
    _OVERLAP_TILE_LAYOUT: gl.constexpr = gl.NVMMASharedLayout(128, 16, rank=2)
    _OVERLAP_WEIGHT_LAYOUT: gl.constexpr = gl.NVMMASharedLayout(128, 16, rank=3)


@gluon.jit
def _linear_overlap_tma_kernel(
    X, W, Y, B: gl.constexpr, N: gl.constexpr, K: gl.constexpr, WIDTH: gl.constexpr,
    BK: gl.constexpr, STAGES: gl.constexpr, AHEAD: gl.constexpr, INTERLEAVE_GROUPS: gl.constexpr,
):
    ROWS: gl.constexpr = 8 if B <= 8 else 16
    program = gl.program_id(0)
    if INTERLEAVE_GROUPS > 1:
        block = (program % INTERLEAVE_GROUPS) * (N // WIDTH // INTERLEAVE_GROUPS) + program // INTERLEAVE_GROUPS
    else:
        block = program
    weights = gl.allocate_shared_memory(gl.bfloat16, (STAGES, 1, 64, BK), _OVERLAP_WEIGHT_LAYOUT)
    activations = gl.allocate_shared_memory(gl.bfloat16, (STAGES, ROWS, BK), _OVERLAP_TILE_LAYOUT)
    barriers = mbarrier.allocate_mbarrier(batch=STAGES)
    tile_bytes: gl.constexpr = 2 * BK * (64 + ROWS)
    for init in gl.static_range(STAGES):
        barrier = barriers.index(init)
        mbarrier.init(barrier, count=1)
        mbarrier.expect(barrier, tile_bytes)
        # The descriptor zero-fills the unused rows of the MMA operand.
        if init < AHEAD:
            tma.async_load(W, (block, 0, init * BK), barrier, weights.index(init))
    ready = gl.inline_asm_elementwise(
        "griddepcontrol.wait; mov.u32 $0, $1;", constraints="=r,r",
        args=[gl.full((), 0, gl.int32, gl.BlockedLayout([1], [32], [4], [0]))],
        dtype=gl.int32, is_pure=False, pack=1,
    )
    for warm in gl.static_range(STAGES):
        if warm >= AHEAD:
            tma.async_load(W, (block, 0, ready + warm * BK), barriers.index(warm), weights.index(warm))
        tma.async_load(X, (0, ready + warm * BK), barriers.index(warm), activations.index(warm))
    layout: gl.constexpr = gl.NVMMADistributedLayout([3, 0], [4, 1], [16, 8, 16])
    total = gl.full((64, ROWS), 0., gl.float32, layout)
    for step in range(K // BK):
        slot = step % STAGES
        barrier = barriers.index(slot)
        mbarrier.wait(barrier, (step // STAGES) % 2)
        w = weights.index(slot).reshape((64, BK))
        total = warpgroup_mma(w, activations.index(slot).permute((1, 0)), total)
        if step + STAGES < K // BK:
            mbarrier.expect(barrier, tile_bytes)
            tma.async_load(W, (block, 0, (step + STAGES) * BK), barrier, weights.index(slot))
            tma.async_load(X, (0, ready + (step + STAGES) * BK), barrier, activations.index(slot))
    row = gl.arange(0, ROWS, layout=gl.SliceLayout(0, layout))
    column = gl.arange(0, 64, layout=gl.SliceLayout(1, layout))
    column_id = block * WIDTH + column
    valid_col = (column < WIDTH) & (column_id < N)
    gl.store(Y + row[None, :] * N + column_id[:, None], total,
             (row[None, :] < B) & valid_col[:, None])
    for final in gl.static_range(STAGES):
        mbarrier.invalidate(barriers.index(final))


class _CudaGraphEdge(ctypes.Structure):
    _fields_ = [
        ("source_port", ctypes.c_ubyte),
        ("destination_port", ctypes.c_ubyte),
        ("dependency_type", ctypes.c_ubyte),
        ("reserved", ctypes.c_ubyte * 5),
    ]


@lru_cache(maxsize=1)
def _capture_dependency_functions():
    if torch.version.cuda is None:
        return None
    major = torch.version.cuda.split(".")[0]
    try:
        runtime = ctypes.CDLL(f"libcudart.so.{major}")
        capture_info = runtime.cudaStreamGetCaptureInfo_v3
        update = runtime.cudaStreamUpdateCaptureDependencies_v2
        node_type = runtime.cudaGraphNodeGetType
    except (AttributeError, OSError):
        return None
    ptr = ctypes.c_void_p
    integer = ctypes.c_int
    pointer = ctypes.POINTER
    size = ctypes.c_size_t
    capture_info.argtypes = [
        ptr, pointer(integer), pointer(ctypes.c_ulonglong), pointer(ptr),
        pointer(pointer(ptr)), pointer(pointer(_CudaGraphEdge)), pointer(size),
    ]
    node_type.argtypes = [ptr, pointer(integer)]
    update.argtypes = [ptr, pointer(ptr), pointer(_CudaGraphEdge), size, ctypes.c_uint]
    return capture_info, node_type, update


def _enable_projection_overlap():
    functions = _capture_dependency_functions()
    if functions is None:
        return False
    capture_info, node_type, update = functions
    stream = torch.cuda.current_stream().cuda_stream
    status = ctypes.c_int()
    count = ctypes.c_size_t()
    parents = ctypes.POINTER(ctypes.c_void_p)()
    edges = ctypes.POINTER(_CudaGraphEdge)()
    result = capture_info(
        stream, ctypes.byref(status), None, None,
        ctypes.byref(parents), ctypes.byref(edges), ctypes.byref(count),
    )
    if result:
        raise RuntimeError(f"CUDA graph capture query failed with error {result}")
    # Change only an ordinary dependency on a single kernel.
    if status.value != 1 or count.value != 1 or not edges or any(bytes(edges[0])):
        return False
    kind = ctypes.c_int()
    result = node_type(parents[0], ctypes.byref(kind))
    if result:
        raise RuntimeError(f"CUDA graph node query failed with error {result}")
    if kind.value != 0:
        return False
    # CUDA's programmatic edge from the launch-completion port lets the
    # projection prefetch weights. The GPU wait still protects activation reads.
    parent = (ctypes.c_void_p * 1)(parents[0])
    edge = (_CudaGraphEdge * 1)(_CudaGraphEdge(source_port=2, dependency_type=1))
    result = update(stream, parent, edge, 1, 1)
    if result:
        raise RuntimeError(f"CUDA graph dependency update failed with error {result}")
    return True


class _CudaAccessPolicyWindow(ctypes.Structure):
    _fields_ = [
        ("base", ctypes.c_void_p), ("size", ctypes.c_size_t), ("hit_ratio", ctypes.c_float),
        ("hit_property", ctypes.c_int), ("miss_property", ctypes.c_int),
    ]


class _CudaKernelNodeAttribute(ctypes.Union):
    _fields_ = [("pad", ctypes.c_uint64 * 8), ("window", _CudaAccessPolicyWindow)]


_CUDA_ACCESS_POLICY_WINDOW = 1
_CUDA_ACCESS_PROPERTY_NORMAL = 0
_CUDA_ACCESS_PROPERTY_STREAMING = 1


@lru_cache(maxsize=1)
def _set_kernel_node_attribute():
    try:
        runtime = ctypes.CDLL(f"libcudart.so.{torch.version.cuda.split('.')[0]}")
        function = runtime.cudaGraphKernelNodeSetAttribute
    except (AttributeError, OSError):
        return None
    function.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_CudaKernelNodeAttribute)]
    function.restype = ctypes.c_int
    return function


def _mark_overlap_weights_streaming(weight):
    set_attribute = _set_kernel_node_attribute()
    if set_attribute is None:
        return False
    capture_info, node_type, _ = _capture_dependency_functions()
    status = ctypes.c_int()
    count = ctypes.c_size_t()
    nodes = ctypes.POINTER(ctypes.c_void_p)()
    stream = torch.cuda.current_stream().cuda_stream
    result = capture_info(stream, ctypes.byref(status), None, None, ctypes.byref(nodes), None, ctypes.byref(count))
    if result or status.value != 1 or count.value != 1:
        return False
    kind = ctypes.c_int()
    if node_type(nodes[0], ctypes.byref(kind)) or kind.value != 0:
        return False
    # These BF16 weights are streamed once per layer. Limit the hint to
    # their address range so activations retain the default cache policy.
    attribute = _CudaKernelNodeAttribute()
    attribute.window = _CudaAccessPolicyWindow(
        weight.data_ptr(), weight.nbytes, 1., _CUDA_ACCESS_PROPERTY_STREAMING, _CUDA_ACCESS_PROPERTY_NORMAL,
    )
    return set_attribute(nodes[0], _CUDA_ACCESS_POLICY_WINDOW, ctypes.byref(attribute)) == 0


@gluon.jit
def _linear_overlap_staged_kernel(
    X, W, Bias, Y, B: gl.constexpr, N: gl.constexpr, K: gl.constexpr, WARPS: gl.constexpr,
):
    BK: gl.constexpr = 512
    gl.static_assert((B > 0) & (B <= 16))
    ROWS: gl.constexpr = 8 if B <= 8 else 16
    global_layout: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [WARPS, 1], [1, 0])
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
    columns = gl.program_id(0) * 16
    row = gl.arange(0, 16, layout=gl.SliceLayout(1, global_layout))
    feature = gl.arange(0, BK, layout=gl.SliceLayout(0, global_layout))
    x_row = gl.arange(0, ROWS, layout=gl.SliceLayout(1, global_layout))
    w_row = columns + row
    x_mask = (x_row < B)[:, None]
    w_mask = (w_row < N)[:, None]
    # Unused MMA rows/columns stay independent of every output that is stored.
    x_ptr = X + x_row[:, None] * K + feature[None, :]
    w_ptr = W + w_row[:, None] * K + feature[None, :]
    weights = gl.allocate_shared_memory(gl.bfloat16, (2, 16, BK), shared_layout)
    activations = gl.allocate_shared_memory(gl.bfloat16, (2, ROWS, BK), shared_layout)
    async_copy.async_load(weights.index(0), w_ptr, mask=w_mask, cache_modifier=".cg")
    async_copy.commit_group()
    ready = gl.inline_asm_elementwise(
        "griddepcontrol.wait; mov.u32 $0, $1;", constraints="=r,r",
        args=[gl.full((), 0, gl.int32, gl.BlockedLayout([1], [32], [WARPS], [0]))],
        dtype=gl.int32, is_pure=False, pack=1,
    )
    ready = gl.multiple_of(ready, BK)
    async_copy.async_load(activations.index(0), x_ptr + ready, mask=x_mask, cache_modifier=".cg")
    async_copy.commit_group()
    async_copy.async_load(weights.index(1), w_ptr + BK + ready, mask=w_mask, cache_modifier=".cg")
    async_copy.async_load(activations.index(1), x_ptr + BK + ready, mask=x_mask, cache_modifier=".cg")
    async_copy.commit_group()

    matrix: gl.constexpr = gl.NVMMADistributedLayout([2, 0], [1, WARPS], [16, 8])
    operand_a: gl.constexpr = gl.DotOperandLayout(0, matrix, 2)
    operand_b: gl.constexpr = gl.DotOperandLayout(1, matrix, 2)
    result = gl.full((16, ROWS), 0., gl.float32, matrix)
    for panel in range(K // BK - 1):
        async_copy.wait_group(1)
        gl.barrier()
        slot = panel % 2
        w = weights.index(slot).load(operand_a)
        x = activations.index(slot).permute((1, 0)).load(operand_b)
        result = mma_v2(w, x, result)
        if panel + 2 < K // BK:
            gl.barrier()
            offset = (panel + 2) * BK + ready
            async_copy.async_load(weights.index(slot), w_ptr + offset, mask=w_mask, cache_modifier=".cg")
            async_copy.async_load(activations.index(slot), x_ptr + offset, mask=x_mask, cache_modifier=".cg")
            async_copy.commit_group()

    async_copy.wait_group(0)
    gl.barrier()
    final_slot: gl.constexpr = (K // BK - 1) % 2
    w = weights.index(final_slot).load(operand_a)
    x = activations.index(final_slot).permute((1, 0)).load(operand_b)
    result = mma_v2(w, x, result)

    out_col = columns + gl.arange(0, 16, layout=gl.SliceLayout(1, matrix))
    out_row = gl.arange(0, ROWS, layout=gl.SliceLayout(0, matrix))
    if Bias is not None:
        result += gl.load(Bias + out_col, out_col < N, 0.).to(gl.float32)[:, None]
    gl.store(Y + out_row[None, :] * N + out_col[:, None], result,
             (out_row[None, :] < B) & (out_col[:, None] < N))


def _linear_overlap_tma(x, weight, columns, stages, early_panels, interleave_groups):
    if x.storage_offset() % 8:
        return F.linear(x, weight)
    rows, k = x.shape[0], x.shape[-1]
    n = weight.shape[0]
    blocks = n // columns
    activations = TensorDescriptor.from_tensor(x.view(rows, k), [8 if rows <= 8 else 16, 256], _OVERLAP_TILE_LAYOUT)
    weights = TensorDescriptor.from_tensor(
        weight.view(blocks, columns, k), [1, 64, 256], _OVERLAP_WEIGHT_LAYOUT,
    )
    output = x.new_empty((*x.shape[:-1], n))
    _linear_overlap_tma_kernel[(blocks,)](
        activations, weights, output, rows, n, k, columns, 256, stages, early_panels,
        interleave_groups, num_warps=4, launch_pdl=True,
    )
    return output


@torch.library.custom_op("fla::linear_overlap_tma", mutates_args=())
def _linear_overlap_tma_op(
    x: torch.Tensor, weight: torch.Tensor, columns: int, stages: int, early_panels: int, interleave_groups: int,
) -> torch.Tensor:
    return _linear_overlap_tma(x, weight, columns, stages, early_panels, interleave_groups)


@_linear_overlap_tma_op.register_fake
def _linear_overlap_tma_op_fake(x, weight, columns, stages, early_panels, interleave_groups):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _linear_weight_overlap(x, operands, overlap):
    weight, bias, widths = operands
    if overlap.method == "tma":
        launch = _linear_overlap_tma_op if torch.compiler.is_compiling() else _linear_overlap_tma
        return launch(x, weight, overlap.columns, overlap.stages, overlap.early_panels, overlap.interleave_groups)
    rows, k = x.shape[0], x.shape[-1]
    width = host_cdiv(sum(widths), 8) * 8
    output = x.new_empty((*x.shape[:-1], width))
    if not _enable_projection_overlap():
        return None
    columns = host_cdiv(width, 16)
    warps = 1 if rows <= 8 else 2
    _linear_overlap_staged_kernel[(columns,)](
        x, weight, bias, output, rows, width, k, warps, num_warps=warps,
    )
    _mark_overlap_weights_streaming(weight)
    return output


def _can_training_projection(module, x):
    return not (not module.training or not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") != torch.bfloat16
            or type(module) is not nn.Linear or module.bias is not None
            or not x.is_cuda or x.dtype not in (torch.float32, torch.bfloat16)
            or module.weight.dtype != torch.float32
            or not _can_bypass_module_calls((module,)))


def project_linear(modules, x, *, output_fp32=False, prepared_input=None):
    """Project through one module or a tuple, preserving the AMP gradient path.

    Eligible FP32-weight/BF16-autocast projections retain FP32 gradients and,
    when requested, FP32 forward accumulators. Other modules use their normal
    forward (including hooks and its output dtype), as before. Tuples always
    return tuples; grouped execution shares casts and input-gradient ownership.
    """
    single = isinstance(modules, nn.Module)
    modules = (modules,) if single else tuple(modules)
    # AOT deduplicates identical custom-autograd inputs. Keep tied Parameters
    # in their ordinary per-module calls so each projection owns its VJP.
    if not single and modules and not output_fp32 and all(
        _can_training_projection(module, x) for module in modules
    ) and all(module.weight is not previous.weight
              for index, module in enumerate(modules) for previous in modules[:index]):
        return _apply_training_projection(
            _LinearProjection, x, None, None, (), prepared_input, False,
            *(module.weight for module in modules),
        )[:len(modules)]
    outputs = tuple(
        _apply_training_projection(
            _LinearProjection, x, None, None, (), prepared_input, output_fp32, module.weight,
        )[0] if _can_training_projection(module, x) else module(x)
        for module in modules
    )
    return outputs[0] if single else outputs


class _LinearProjection(torch.autograd.Function):
    """One autograd owner for packed and separate projection execution."""

    @staticmethod
    def forward(ctx, x, layout, packed, materialize_indices, prepared_input, output_fp32, *params):
        if not torch.compiler.is_compiling():
            ctx.launcher_shape = eager_cuda_launchers.short_training_shape(x)
        needs = (ctx.needs_input_grad[0], ctx.needs_input_grad[4], *ctx.needs_input_grad[6:])
        if layout is None:
            xb = x.to(torch.bfloat16) if prepared_input is None else prepared_input
            weights = tuple(weight.to(torch.bfloat16) for weight in params)
            outputs = tuple(
                torch.mm(xb.reshape(-1, xb.shape[-1]), weight.t(),
                         out_dtype=torch.float32).reshape(*x.shape[:-1], weight.shape[0])
                if output_fp32 else F.linear(xb, weight)
                for weight in weights
            )
            result = (*outputs, xb, *weights)
        else:
            outputs, xb, wb = _packed_projection_forward(x, layout, params, packed, materialize_indices)
            result = (*outputs, xb, wb)
        _linear_projection_setup_context(ctx, x, params, layout, result, needs,
                                 prepared=prepared_input is not None,
                                 cached=packed is not None and packed.weight.dtype == torch.bfloat16)
        return outputs if ctx.cached else result

    @staticmethod
    @eager_cuda_launchers.autograd_backward(
        attributes=("layout", "shape", "needs", "prepared", "cached"),
        shape_attribute="shape", eligible=lambda ctx: ctx.layout is not None and not ctx.cached,
    )
    def backward(ctx, *grads):
        dx, prepared_grad, parameter_grads = _linear_projection_backward(ctx, grads)
        return dx, None, None, None, prepared_grad, None, *parameter_grads


def _packed_projection_forward(x, layout, params, packed=None, materialize_indices=(), *, independent_outputs=False):
    if packed is not None and (layout is None or packed.weight.dtype == torch.bfloat16):
        weight = packed.weight
        if packed.bias is None:
            # Storage is aligned to 64 rows for all modes. An unbiased native
            # BF16 GEMM needs only eight-row alignment; exclude unused columns
            # without changing parameter storage or the output precision.
            width = host_cdiv(sum(packed.widths), 8) * 8
            if width != weight.shape[0]:
                weight = weight[:width]
        if packed.bias is not None and x.shape[1] == 1:
            # Preserve main's single-token biased bundle operation. Prefill
            # below uses its original native GEMM with bias.
            flat = x.contiguous().view(-1, x.shape[-1])
            rows, features = flat.shape
            width = host_cdiv(sum(packed.widths), 8) * 8
            result = torch.empty((rows, width), device=x.device, dtype=x.dtype)
            wide_small = features >= 2048 and features % 512 == 0 and rows <= 16
            key_tile = 512 if wide_small else (256 if features % 128 else 128)
            _biased_projection_kernel[(host_cdiv(rows, 16), host_cdiv(width, 32))](
                flat, weight, packed.bias, result, rows, width, features,
                BK=key_tile, num_warps=2 if wide_small else 4,
            )
            result = result.view(*x.shape[:-1], width)
        else:
            result = F.linear(x, weight, packed.bias)
        if result.shape[-1] != sum(packed.widths):
            result = result[..., :sum(packed.widths)]
        outputs = split_packed_outputs(result, packed.widths, materialize_indices)
        return outputs, x, weight
    xb = x.bfloat16()
    if packed is None:
        wb, bias = pack_linear_weights(params, layout, x)
    else:
        wb, bias = packed.weight.to(torch.bfloat16), None
    if bias is None and not layout.fp32_last and layout.pads == layout.widths:
        # An unbiased BF16 output has no FP32 epilogue to retain. Let the GEMM
        # perform its sole output rounding and keep completed outputs as views.
        ys = F.linear(xb, wb)
        if independent_outputs:
            # Registered custom-op autograd requires independent outputs.
            # Use the same owned output preparation as padded groups.
            outputs = finish_packed_outputs(ys, None, layout.widths, layout.pads, False)
        else:
            outputs = split_packed_outputs(ys, layout.widths, materialize_indices)
        return outputs, xb, wb
    flat = xb.reshape(-1, xb.shape[-1])
    # The unbiased FP32 gate already has its final dtype. Write it directly
    # from GEMM instead of streaming it through the BF16 packing epilogue.
    widths, pads = layout.widths, layout.pads
    tail = ()
    if layout.fp32_last and layout.bias_ids[-1] is None and widths[-1] == pads[-1]:
        gate = torch.mm(flat, wb[-widths[-1]:].t(), out_dtype=torch.float32)
        tail = (gate.reshape(*x.shape[:-1], widths[-1]),)
        if len(widths) == 1:
            return tail, xb, wb
        widths, pads = widths[:-1], pads[:-1]
    ys = torch.mm(flat, wb[:sum(pads)].t(), out_dtype=torch.float32).reshape(*x.shape[:-1], -1)
    outputs = finish_packed_outputs(ys, bias, widths, pads, layout.fp32_last and not tail)
    return outputs + tail, xb, wb


@triton.jit(do_not_specialize=["rows"])
def _round_projection_cotangent_kernel(G, Out, rows, cols: tl.constexpr, s0, s1, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < rows * cols
    value = tl.load(G + index // cols * s0 + index % cols * s1, mask, 0)
    limit = 3.3895313892515355e38
    bounded = tl.minimum(tl.maximum(value, -limit), limit)
    rounded = tl.where((tl.abs(value) > limit) & (tl.abs(value) < float("inf")), bounded, value)
    tl.store(Out + index, rounded.to(tl.bfloat16), mask)


def _fp32_gradient_products(gradient, x, weight, need_input, need_weight, *,
                            higher_order, existing=None):
    """Compute projection input and weight gradients from an FP32 cotangent."""
    # For a vector projection the weight gradient is an outer product.
    # Native FP32 GEMV and outer avoid narrowing the cotangent in either
    # product and need no temporary matrix of rounded gradients.
    if gradient.shape[0] == 1 and not higher_order:
        g = gradient[0]
        dx = torch.mv(weight.float().t(), g).unsqueeze(0) if need_input else None
        if dx is not None and existing is not None:
            dx = existing.reshape_as(dx) + dx
        dw = torch.outer(g, x[0].float()) if need_weight else None
        return dx, dw
    if higher_order:
        gradient, x, weight = gradient.float(), x.float(), weight.float()
        dx = gradient @ weight if need_input else None
        if dx is not None and existing is not None:
            dx = existing.reshape_as(dx) + dx
        dw = gradient.t() @ x if need_weight else None
    else:
        # Rounding the incoming FP32 gradient to BF16 here compounds
        # across residual blocks. Keep three more mantissa bits for dX
        # and add any other projection's contribution in FP32.
        dx = matmul_fp32_bf16(gradient, weight, existing=existing) if need_input else None
        dw = None
        if need_weight:
            g = torch.empty(gradient.shape, device=gradient.device, dtype=torch.bfloat16)
            if gradient.numel():
                _round_projection_cotangent_kernel[(host_cdiv(gradient.numel(), 1024),)](
                    gradient, g, *gradient.shape, *gradient.stride(), 1024, num_warps=4,
                )
            dw = torch.mm(g.t(), x, out_dtype=torch.float32)
    return dx, dw


def _packed_projection_products(gs, xb, wb, layout, shape, needs, *, cached=False):
    if cached:
        # Cached BF16 operands keep their existing GEMM and reduction dtypes.
        present = [g is not None for g in gs]
        pieces = [g if g is not None else xb.new_zeros((*shape[:-1], width))
                  for g, width in zip(gs, layout.widths)]
        padding = wb.shape[0] - sum(layout.widths)
        if padding:
            pieces.append(xb.new_zeros((*shape[:-1], padding)))
        g = torch.cat(pieces, -1).reshape(-1, wb.shape[0])
        dw = g.t() @ xb.reshape(-1, xb.shape[-1]) if any(
            needs[i + 2] and used for i, used in enumerate(present)
        ) else None
        db = g.sum(0) if any(
            j is not None and needs[j + 2] and used
            for j, used in zip(layout.bias_ids, present)
        ) else None
        dx = None
        if needs[0]:
            if layout.detach_index is not None:
                start = sum(layout.widths[:layout.detach_index])
                if torch.is_grad_enabled():
                    g = g.clone()
                g[:, start:start + layout.widths[layout.detach_index]] = 0
            dx = (g @ wb).reshape(shape)
        return dx, dw, db

    n = len(layout.widths)
    present = [g is not None for g in gs]
    gate = gs[-1] if layout.fp32_last else None
    group_gs = gs[:-1] if layout.fp32_last else gs
    group_widths = layout.widths[:-1] if layout.fp32_last else layout.widths
    group_pads = layout.pads[:-1] if layout.fp32_last else layout.pads
    group_w = wb[:sum(group_pads)]
    higher = torch.is_grad_enabled()
    with (torch.autocast("cuda", enabled=False)
          if torch.is_autocast_enabled("cuda") else nullcontext()):
        g = torch.cat([F.pad(v, (0, pad - w)) if v is not None else xb.new_zeros((*shape[:-1], pad)) for v, w, pad in zip(group_gs, group_widths, group_pads)], -1).reshape(-1, sum(group_pads)) if higher else pack_linear_gradients(group_gs, group_widths, group_pads, shape, xb)
        x = xb.reshape(-1, xb.shape[-1])
        if higher:
            g, x, group_w = (g.float(), x.float(), group_w.float())
        dw = None
        dx = None
        if any((v is not None for v in group_gs)):
            if any(needs[2:2 + n]):
                if higher and layout.detach_index is not None:
                    lo = sum(layout.pads[:layout.detach_index])
                    hi = lo + layout.pads[layout.detach_index]
                    dw = torch.cat((g[:, :lo].t() @ x, g[:, lo:hi].t() @ x.detach(), g[:, hi:].t() @ x))
                else:
                    dw = g.t() @ x if higher else torch.mm(g.t(), x, out_dtype=torch.float32)
            if needs[0] and any((v for i, v in enumerate(present) if i != layout.detach_index)):
                if layout.detach_index is not None:
                    if higher:
                        g = g.clone()
                    start = sum(layout.pads[:layout.detach_index])
                    g[:, start:start + layout.pads[layout.detach_index]] = 0
                dx = (g @ group_w if higher else torch.mm(g, group_w, out_dtype=torch.float32)).reshape(shape)
        gate_dw = None
        if gate is not None:
            gg = gate.reshape(-1, gate.shape[-1])
            wg = wb[sum(group_pads):sum(group_pads) + layout.widths[-1]]
            gate_dx, gate_dw = _fp32_gradient_products(
                gg, x, wg, needs[0], needs[n + 1], higher_order=higher, existing=dx,
            )
            if gate_dx is not None:
                dx = gate_dx.reshape(shape)
    return dx, dw, gate_dw


def _finish_projection_gradients(gs, gx, gw, params, layout, needs, dx, dw, extra, *, cached=False, prepared=False):
    if layout is None:
        out = [private if value is None else value + private
               if private is not None else value
               for value, private in zip(dw, gw)]
        if gx is not None and not prepared:
            dx = gx if dx is None else dx + gx
        return dx, (gx if prepared else None), *out
    # The third product is the packed bias reduction for cached BF16 operands,
    # or the separate FP32 gate weight gradient for freshly packed operands.
    gate_dw = None if cached else extra
    n = len(layout.widths)
    present = [g is not None for g in gs]
    out = [None] * len(params)
    start = 0
    for i, (w, pad, j) in enumerate(zip(layout.widths, layout.pads, layout.bias_ids)):
        if needs[i + 2]:
            value = gate_dw if layout.fp32_last and i == n - 1 else dw[start:start + w] if dw is not None and present[i] else None
            if gw is not None and i != layout.detach_index:
                value = gw[start:start + w] if value is None else value + gw[start:start + w]
            out[i] = value
        if j is not None and present[i] and needs[j + 2]:
            out[j] = extra[start:start + w] if cached else gs[i].float().reshape(-1, w).sum(0)
        start += pad
    if gx is not None:
        dx = gx if dx is None else dx + gx
    return (dx, None, *out)


def _packed_projection_forward_op_impl(x, params, widths, pads, bias_ids, detach_index, fp32_last, weight_storage):
    layout = PackedProjectionLayout(tuple(widths), tuple(pads), tuple(bias_ids), detach_index, fp32_last)
    packed = None if weight_storage is None else PackedLinearOperands(weight_storage, None, tuple(widths))
    # torch.library custom-op outputs must have independent storage. Eager
    # autograd can retain the packed result's views without this materialization.
    outputs, xb, wb = _packed_projection_forward(x, layout, params, packed, independent_outputs=True)
    outputs = [*outputs, xb, wb]
    # Custom-op returns cannot alias an input. FP32 training inputs already
    # allocate this BF16 saved operand; BF16 operator inputs need a private copy.
    if x.dtype == torch.bfloat16:
        outputs[-2] = outputs[-2].clone()
    return outputs


_packed_projection_forward_op = torch.library.custom_op(
    "ark::packed_projection_forward", _packed_projection_forward_op_impl, mutates_args=(),
    schema="(Tensor x, Tensor[] params, int[] widths, int[] pads, int?[] bias_ids, int? detach_index, bool fp32_last, Tensor? weight_storage) -> Tensor[]",
)


@_packed_projection_forward_op.register_fake
def _packed_projection_forward_op_fake(x, params, widths, pads, bias_ids, detach_index, fp32_last, weight_storage):
    return [
        x.new_empty((*x.shape[:-1], width),
                    dtype=torch.float32 if fp32_last and i == len(widths) - 1 else torch.bfloat16)
        for i, width in enumerate(widths)
    ] + [
        x.new_empty(x.shape, dtype=torch.bfloat16),
        x.new_empty((sum(pads), x.shape[-1]), dtype=torch.bfloat16),
    ]


def _packed_projection_products_op_impl(gs, xb, wb, widths, pads, bias_ids, detach_index, fp32_last, shape, needs):
    return _packed_projection_products(
        gs, xb, wb, PackedProjectionLayout(tuple(widths), tuple(pads), tuple(bias_ids), detach_index, fp32_last),
        tuple(shape), needs,
    )


_packed_projection_products_op = torch.library.custom_op(
    "ark::packed_projection_products", _packed_projection_products_op_impl, mutates_args=(),
    schema="(Tensor?[] gs, Tensor xb, Tensor wb, int[] widths, int[] pads, int?[] bias_ids, int? detach_index, bool fp32_last, int[] shape, bool[] needs) -> (Tensor?, Tensor?, Tensor?)",
)


@_packed_projection_products_op.register_fake
def _packed_projection_products_op_fake(gs, xb, wb, widths, pads, bias_ids, detach_index, fp32_last, shape, needs):
    group = gs[:-1] if fp32_last else gs
    group_pads = pads[:-1] if fp32_last else pads
    gate = gs[-1] if fp32_last else None
    dx = xb.new_empty(shape, dtype=torch.float32) if (
        needs[0] and any(g is not None for i, g in enumerate(gs) if i != detach_index)
    ) else None
    dw = xb.new_empty((sum(group_pads), xb.shape[-1]), dtype=torch.float32) if (
        any(g is not None for g in group) and any(needs[2:2 + len(widths)])
    ) else None
    gate_dw = xb.new_empty((widths[-1], xb.shape[-1]), dtype=torch.float32) if (
        gate is not None and needs[len(widths) + 1]
    ) else None
    return dx, dw, gate_dw


@_packed_projection_forward_op.register_torch_dispatch(FunctionalTensorMode)
def _packed_projection_forward_op_dispatch(mode, op, types, args, kwargs):
    x, params, widths, pads, bias_ids, detach_index, fp32_last, weight_storage = args
    # Decompose BF16-output groups inside AOT while preserving the registered
    # autograd owner's absent-gradient bookkeeping. The compensated FP32 gate
    # retains its existing opaque kernel adapter and arithmetic.
    if not fp32_last:
        with mode:
            return _packed_projection_forward_op_impl(*args, **kwargs)
    return mode.__torch_dispatch__(op, types, args, kwargs)


@_packed_projection_products_op.register_torch_dispatch(FunctionalTensorMode)
def _packed_projection_products_op_dispatch(mode, op, types, args, kwargs):
    gs, xb, wb, widths, pads, bias_ids, detach_index, fp32_last, shape, needs = args
    if not fp32_last:
        with mode:
            return _packed_projection_products_op_impl(*args, **kwargs)
    return mode.__torch_dispatch__(op, types, args, kwargs)


def _linear_projection_setup_context(ctx, x, params, layout, output, needs, *, prepared=False, cached=False):
    """Shared saved-state contract for eager and compiler autograd adapters."""
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*(tuple(output[-2:]) + tuple(params) if layout is not None
                            else output[len(params):]))
    ctx.layout = layout
    ctx.shape = list(x.shape)
    ctx.needs = needs
    ctx.prepared = prepared
    ctx.cached = cached
    if layout is not None and not cached and not all(needs[2:]):
        inactive = [
            value for i, value in enumerate(output[:-2])
            if not (needs[i + 2]
                    or (layout.bias_ids[i] is not None and needs[layout.bias_ids[i] + 2])
                    or (needs[0] and i != layout.detach_index))
        ]
        if inactive:
            ctx.mark_non_differentiable(*inactive)


def _packed_projection_forward_op_setup_context(ctx, inputs, output):
    x, params, widths, pads, bias_ids, detach_index, fp32_last, _ = inputs
    layout = PackedProjectionLayout(
        tuple(widths), tuple(pads), tuple(bias_ids), detach_index, fp32_last,
    )
    _linear_projection_setup_context(
        ctx, x, params, layout, output,
        [x.requires_grad, False, *[p.requires_grad for p in params]],
    )


def _packed_projection_forward_op_backward(ctx, gradients):
    dx, _, parameter_grads = _linear_projection_backward(ctx, gradients, compiled=True)
    return dx, parameter_grads, None, None, None, None, None, None


def _linear_projection_backward(ctx, gradients, *, compiled=False):
    if ctx.layout is None:
        xb, *weights = ctx.saved_tensors
        count = len(weights)
        gs, gx, gw = gradients[:count], gradients[count], gradients[count + 1:]
        dx, dw = _separate_projection_products(xb, weights, gs, ctx.shape, ctx.needs)
        dx, prepared_grad, *parameter_grads = _finish_projection_gradients(
            gs, gx, gw, weights, None, ctx.needs, dx, dw, None, prepared=ctx.prepared,
        )
        return dx, prepared_grad, parameter_grads
    if ctx.cached:
        gs, gx, gw = gradients, None, None
    else:
        *gs, gx, gw = gradients
    xb, wb, *params = ctx.saved_tensors
    products = _packed_projection_products_op(
        gs, xb, wb, *ctx.layout, ctx.shape, ctx.needs,
    ) if compiled else _packed_projection_products(
        gs, xb, wb, ctx.layout, ctx.shape, ctx.needs, cached=ctx.cached)
    # Slice the shared dW buffer outside the custom-op boundary. No copies;
    # preserve None for unused projections instead of manufacturing zero grads.
    dx, _, *parameter_grads = _finish_projection_gradients(
        gs, gx, gw, params, ctx.layout, ctx.needs, *products, cached=ctx.cached,
    )
    return dx, None, parameter_grads


def _separate_projection_products(xb, weights, output_grads, shape, needs):
    dx, parameter_grads = None, []
    higher_order = torch.is_grad_enabled()
    with (torch.autocast("cuda", enabled=False)
          if torch.is_autocast_enabled("cuda") else nullcontext()):
        x2 = xb.reshape(-1, xb.shape[-1])
        if higher_order:
            x2 = x2.float()
        for index, (grad, weight) in enumerate(
            zip(output_grads, weights)
        ):
            dw = None
            if grad is not None:
                g = grad.reshape(-1, grad.shape[-1])
                if higher_order or g.dtype == torch.float32:
                    contribution, dw = _fp32_gradient_products(
                        g, x2, weight, needs[0], needs[index + 2], higher_order=higher_order,
                    )
                    if contribution is not None:
                        dx = contribution if dx is None else dx + contribution
                else:
                    if needs[0] and dx is None:
                        dx = torch.mm(g, weight, out_dtype=torch.float32)
                    elif needs[0] and torch.compiler.is_compiling():
                        # FakeTensor dtype_out addmm misbinds out_dtype as beta.
                        # Keep the existing traceable FP32 mm + add ordering.
                        dx = dx + torch.mm(g, weight, out_dtype=torch.float32)
                    elif needs[0]:
                        torch.addmm(dx, g, weight, out_dtype=torch.float32, out=dx)
                    if needs[index + 2]:
                        dw = torch.mm(g.t(), x2, out_dtype=torch.float32)
            parameter_grads.append(dw)
    if dx is not None:
        dx = dx.reshape(shape)
    return dx, parameter_grads


_packed_projection_forward_op.register_autograd(
    _packed_projection_forward_op_backward, setup_context=_packed_projection_forward_op_setup_context,
)


def project_packed_linear(x, params=(), layout=None, *, packed=None, materialize_indices=()):
    """Execute a packed linear group on [batch, time, features] inputs.

    The caller validates compatible modules and chooses whether weights are
    freshly packed or reused via ``packed``.
    ``layout`` maps separate parameters to packed columns and specifies input
    detachment and output precision. Owned BF16 no-grad operands need no layout;
    aligned FP32 storage is converted each call using the training layout.
    ``materialize_indices`` selects outputs that require contiguous storage.
    """
    if packed is not None and layout is None:
        return _packed_projection_forward(x, layout, params, packed, materialize_indices)[0]
    cached = packed is not None and packed.weight.dtype == torch.bfloat16
    if not cached and torch.compiler.is_compiling():
        return _packed_projection_forward_op(x, params, *layout, None if packed is None else packed.weight)[:len(layout.widths)]
    outputs = _LinearProjection.apply(x, layout, packed, materialize_indices, None, False, *params)
    return outputs if cached else outputs[:len(layout.widths)]


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%% LoRA completion %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def complete_lora_projections(outputs, modules, associations, *, grouped=True):
    """Finish declared adaptations, consuming private down-projection outputs."""
    pending = tuple(name for name in associations if name + ".0" in outputs)
    operands = tuple((outputs[associations[name]], outputs[name + ".0"], modules[name][1].weight)
                     for name in pending) if grouped and len(pending) == 2 else ()
    if operands and all(base.is_cuda and base.dtype == down.dtype == torch.bfloat16
                        and weight.shape == (base.shape[-1], down.shape[-1])
                        for base, down, weight in operands):
        (base_first, down_first, weight_first), (base_second, down_second, weight_second) = operands
        values = grouped_lora_up(down_first, down_second, weight_first, weight_second,
                                 base_first, base_second)
        for name, value in zip(pending, values):
            outputs.pop(name + ".0")
            outputs[name] = value
    else:
        for name in pending:
            outputs[name] = outputs[associations[name]] + modules[name][1](outputs.pop(name + ".0"))
    for name, base in associations.items():
        if name not in pending and name in outputs:
            # A hooked sequence ran as a complete module, producing its delta.
            outputs[name] = outputs[base] + outputs[name]
    return outputs


@triton.jit
def _lora_up_forward_tile(X, W, B, O, M, N: tl.constexpr, K: tl.constexpr, XS: tl.constexpr, BS: tl.constexpr, WS: tl.constexpr, WK: tl.constexpr, PID, TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr):
    row = PID // tl.cdiv(N, TN) * TM + tl.arange(0, TM)
    col = PID % tl.cdiv(N, TN) * TN + tl.arange(0, TN)
    kk = tl.arange(0, TK)
    acc = tl.zeros((TM, TN), tl.float32)
    for k in range(tl.cdiv(K, TK)):
        r = k * TK + kk
        x = tl.load(X + row[:, None].to(tl.int64) * XS + r[None, :], (row[:, None] < M) & (r[None, :] < K), 0)
        w = tl.load(W + col[None, :].to(tl.int64) * WS + r[:, None] * WK, (col[None, :] < N) & (r[:, None] < K), 0).to(x.dtype)
        acc = tl.dot(x, w, acc)
    b = tl.load(B + row[:, None].to(tl.int64) * BS + col[None, :], (row[:, None] < M) & (col[None, :] < N), 0).to(tl.float32)
    # Preserve the existing projection output dtype before adding base features.
    tl.store(O + row[:, None].to(tl.int64) * N + col[None, :], acc.to(B.dtype.element_ty).to(tl.float32) + b, (row[:, None] < M) & (col[None, :] < N))

@triton.jit(do_not_specialize=["M"])
def _lora_up_forward_kernel(XQ, XK, WQ, WK, BQ, BK, OQ, OK, M, NQ: tl.constexpr, NK: tl.constexpr, RQ: tl.constexpr, RK: tl.constexpr, XQS: tl.constexpr, XKS: tl.constexpr, BQS: tl.constexpr, BKS: tl.constexpr, WQS: tl.constexpr, WQK: tl.constexpr, WKS: tl.constexpr, WKK: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr):
    pid = tl.program_id(0)
    qtiles = tl.cdiv(M, TM) * tl.cdiv(NQ, TN)
    if pid < qtiles:
        _lora_up_forward_tile(XQ, WQ, BQ, OQ, M, NQ, RQ, XQS, BQS, WQS, WQK, pid, TM, TN, TK)
    else:
        _lora_up_forward_tile(XK, WK, BK, OK, M, NK, RK, XKS, BKS, WKS, WKK, pid - qtiles, TM, TN, TK)

def _lora_up_forward(xq, xk, wq, wk, bq, bk):
    shape = bq.shape[:-1]
    xq = xq.reshape(-1, xq.shape[-1])
    xk = xk.reshape(-1, xk.shape[-1])
    bq = bq.reshape(-1, bq.shape[-1])
    bk = bk.reshape(-1, bk.shape[-1])
    m, nq = bq.shape
    nk = bk.shape[-1]
    oq = torch.empty_like(bq, memory_format=torch.contiguous_format)
    ok = torch.empty_like(bk, memory_format=torch.contiguous_format)
    tm, tn, tk = (32, 64, 32)
    _lora_up_forward_kernel[triton.cdiv(m, tm) * (triton.cdiv(nq, tn) + triton.cdiv(nk, tn)),](xq, xk, wq, wk, bq, bk, oq, ok, m, nq, nk, xq.shape[-1], xk.shape[-1], xq.stride(0), xk.stride(0), bq.stride(0), bk.stride(0), wq.stride(0), wq.stride(1), wk.stride(0), wk.stride(1), tm, tn, tk, num_warps=4)
    return (oq.reshape(*shape, nq), ok.reshape(*shape, nk))


@triton.jit(do_not_specialize=["ROWS"])
def _lora_up_backward_kernel(AQ, AK, BQ, BK, CQ, CK, ROWS, FQ: tl.constexpr, FK: tl.constexpr, NQ: tl.constexpr, NK: tl.constexpr, AQM: tl.constexpr, AQK: tl.constexpr, AKM: tl.constexpr, AKK: tl.constexpr, BQK: tl.constexpr, BQN: tl.constexpr, BKK: tl.constexpr, BKN: tl.constexpr, NS: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr, WEIGHT_GRAD: tl.constexpr):
    pid = tl.program_id(0)
    sp = tl.program_id(1)
    mq, mk = (FQ, FK) if WEIGHT_GRAD else (ROWS, ROWS)
    kq, kk = (ROWS, ROWS) if WEIGHT_GRAD else (FQ, FK)
    nt = tl.cdiv(mq, TM) * tl.cdiv(NQ, TN)
    if pid < nt:
        if CQ is not None:
            matmul_tile(AQ, BQ, CQ, mq, NQ, kq, AQM, AQK, BQK, BQN, pid, sp, NS, TM, TN, TK)
    elif CK is not None:
        matmul_tile(AK, BK, CK, mk, NK, kk, AKM, AKK, BKK, BKN, pid - nt, sp, NS, TM, TN, TK)

@triton.jit(do_not_specialize=["NS"])
def _merge_lora_up_gradients_kernel(PQ, PK, OQ, OK, NQ: tl.constexpr, NK: tl.constexpr, NS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = tl.arange(0, BLOCK)
    qt = tl.cdiv(NQ, BLOCK)
    if pid < qt:
        if OQ is not None:
            ix = pid * BLOCK + offset
            total = tl.full((BLOCK,), 0, tl.float32)
            for s in range(NS):
                total += tl.load(PQ + s * NQ + ix, ix < NQ, 0)
            tl.store(OQ + ix, total, ix < NQ)
    elif OK is not None:
        ix = (pid - qt) * BLOCK + offset
        total = tl.full((BLOCK,), 0, tl.float32)
        for s in range(NS):
            total += tl.load(PK + s * NK + ix, ix < NK, 0)
        tl.store(OK + ix, total, ix < NK)

def _lora_up_backward(gq, gk, xq, xk, wq, wk, needs):
    n = xq.numel() // xq.shape[-1]
    rq = xq.shape[-1]
    rk = xk.shape[-1]
    oq = wq.shape[0]
    ok = wk.shape[0]
    xq = xq.reshape(n, rq)
    xk = xk.reshape(n, rk)
    gq = None if gq is None else gq.reshape(n, oq)
    gk = None if gk is None else gk.reshape(n, ok)
    dxq = torch.empty_like(xq, memory_format=torch.contiguous_format) if gq is not None and needs[0] else None
    dxk = torch.empty_like(xk, memory_format=torch.contiguous_format) if gk is not None and needs[1] else None

    def stride(t, axis):
        return 0 if t is None else t.stride(axis)
    dx_tile = 64 if n >= 8192 else 32 if n >= 2048 else 16
    if dxq is not None or dxk is not None:
        _lora_up_backward_kernel[triton.cdiv(n, dx_tile) * (triton.cdiv(rq, 32) + triton.cdiv(rk, 32)), 1](gq, gk, wq, wk, dxq, dxk, n, oq, ok, rq, rk, stride(gq, 0), stride(gq, 1), stride(gk, 0), stride(gk, 1), wq.stride(0), wq.stride(1), wk.stride(0), wk.stride(1), 1, dx_tile, 32, 32, WEIGHT_GRAD=False, num_warps=4)
    dwq = torch.empty_like(wq, memory_format=torch.contiguous_format) if gq is not None and needs[2] else None
    dwk = torch.empty_like(wk, memory_format=torch.contiguous_format) if gk is not None and needs[3] else None
    if dwq is not None or dwk is not None:
        ns = min(16, triton.cdiv(n, 1024 if n >= 2048 else 512))
        dw_tile = 64 if n >= 2048 else 32
        dw_rows = 64 if n >= 8192 else 32
        pq = dwq if ns == 1 else torch.empty((ns, oq, rq), device=wq.device, dtype=torch.float32) if dwq is not None else None
        pk = dwk if ns == 1 else torch.empty((ns, ok, rk), device=wk.device, dtype=torch.float32) if dwk is not None else None
        _lora_up_backward_kernel[triton.cdiv(oq, dw_rows) * triton.cdiv(rq, dw_tile) + triton.cdiv(ok, dw_rows) * triton.cdiv(rk, dw_tile), ns](gq, gk, xq, xk, pq, pk, n, oq, ok, rq, rk, stride(gq, 1), stride(gq, 0), stride(gk, 1), stride(gk, 0), xq.stride(0), xq.stride(1), xk.stride(0), xk.stride(1), ns, dw_rows, dw_tile, 32, WEIGHT_GRAD=True, num_warps=4)
        if ns > 1:
            _merge_lora_up_gradients_kernel[triton.cdiv(oq * rq, 256) + triton.cdiv(ok * rk, 256),](pq, pk, dwq, dwk, oq * rq, ok * rk, ns, 256)
    return (dxq, dxk, dwq, dwk)

class _GroupedLoRAUp(torch.autograd.Function):

    @staticmethod
    @eager_cuda_launchers.autograd_forward(materialize=False)
    def forward(ctx, xq, xk, wq, wk, bq, bk):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(xq, xk, wq, wk)
        return _lora_up_forward(xq, xk, wq, wk, bq, bk)

    @staticmethod
    @eager_cuda_launchers.autograd_backward(attributes=('needs_input_grad',))
    def backward(ctx, gq, gk):
        xq, xk, wq, wk = ctx.saved_tensors
        # Higher-order differentiation needs a differentiable contraction graph.
        if not torch.is_grad_enabled():
            dxq, dxk, dwq, dwk = _lora_up_backward(gq, gk, xq, xk, wq, wk, ctx.needs_input_grad)
            return (None if dxq is None else dxq.reshape_as(xq), None if dxk is None else dxk.reshape_as(xk), dwq, dwk, gq, gk)

        def one(g, x, w, needx, needw):
            if g is None:
                return (None, None)
            gf = g.reshape(-1, g.shape[-1])
            xf = x.reshape(-1, x.shape[-1])
            with torch.autocast('cuda', enabled=False):
                dx = (gf @ w.to(gf.dtype)).reshape_as(x) if needx else None
                dw = (gf.T @ xf).to(w.dtype) if needw else None
            return (dx, dw)
        dxq, dwq = one(gq, xq, wq, ctx.needs_input_grad[0], ctx.needs_input_grad[2])
        dxk, dwk = one(gk, xk, wk, ctx.needs_input_grad[1], ctx.needs_input_grad[3])
        return (dxq, dxk, dwq, dwk, gq, gk)

def grouped_lora_up(xq, xk, wq, wk, bq, bk):
    """Project two LoRA streams and add their corresponding base outputs.

    Called only after Linear eligibility validates plain bias-free
    modules, hooks, device and dtype. Inputs have contiguous last dimensions;
    leading rows and parameter matrices may be strided. No weight cache or
    parameter-storage mutation is used. Only training saves backward operands.
    """
    if torch.is_grad_enabled():
        return _GroupedLoRAUp.apply(xq, xk, wq, wk, bq, bk)
    return _lora_up_forward(xq, xk, wq, wk, bq, bk)
