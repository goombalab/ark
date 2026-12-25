"""Compile host launchers for eager CUDA operations.

Python calls a compiled C++ routine that submits the operation's CUDA kernels
to the current stream. This reduces Python dispatch while preserving the
individual GPU kernel launches and their order. Ark currently enables these
launchers only during eager training.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from operator import itemgetter
from os import getenv
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, get_ident
from typing import NamedTuple
import warnings

import torch

_training = ContextVar("eager_cuda_training", default=None)
_build_lock = Lock()
_launchers = {}
_trace = getenv("FLA_TRACE_NATIVE_TRAINING") == "1"


class TrainingShape(NamedTuple):
    chunk_size: int
    short_bounds: tuple[int, int]

    def matches(self, x):
        if x.ndim < 3 or x.shape[0] != 1:
            return False
        chunks, remainder = divmod(x.shape[1], self.chunk_size)
        lower, upper = self.short_bounds
        return remainder == 0 and lower <= chunks <= upper


@contextmanager
def scope(x, shape: TrainingShape):
    reset_handle = None
    if x.is_cuda and _supported(x.device) and not torch.cuda.is_current_stream_capturing():
        reset_handle = _training.set(shape)
    try:
        yield
    finally:
        if reset_handle is not None:
            _training.reset(reset_handle)


@lru_cache(maxsize=None)
def _supported(device):
    return (
        hasattr(torch._inductor, "aoti_compile_and_package")
        and torch.cuda.get_device_capability(device) == (9, 0)
    )


def active(x):
    return (
        not torch.compiler.is_compiling()
        and _training.get() is not None
        and x.is_cuda
    )


class _ExportModule(torch.nn.Module):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def forward(self, *operands):
        return self.operation(*operands)


@contextmanager
def _limit_tma_swizzle_box(enabled):
    if not enabled:
        yield
        return
    from torch._inductor.codegen.cuda.device_op_overrides import CUDADeviceOpOverrides

    # Some Inductor releases cap the 2-D descriptor box but omit the same
    # limit for the rank-generic initializer. Match Triton's host encoder.
    # Scope the workaround to this build and leave other compiler threads alone.
    original = CUDADeviceOpOverrides.tma_descriptor_helpers
    building_thread = get_ident()
    encode = (
        "CUDA_DRIVER_CHECK(cuTensorMapEncodeTiled(\n"
        "                    m, type, rank, globalAddress,\n"
        "                    shapeInt,"
    )
    limit = "if (rank > 1 && contigDimSizeInByte > 128) { blockSizeInt[0] = 128 / elemSize; }"

    def helpers(codegen):
        source = original(codegen)
        if get_ident() != building_thread or "blockSizeInt[0] = 128 / elemSize" in source:
            return source
        return source.replace(encode, limit + "\n                " + encode, 1)

    CUDADeviceOpOverrides.tma_descriptor_helpers = helpers
    try:
        yield
    finally:
        CUDADeviceOpOverrides.tma_descriptor_helpers = original


def _build(key, operation, operands, dimensions, bounds):
    from torch._C._dynamo.guards import TensorGuards
    from torch.utils import _pytree

    first, last = bounds
    chunks = torch.export.Dim("chunks", min=first, max=last)
    dynamic_shapes = tuple(
        None if dim is None else {dim[0]: chunks * dim[1]} if dim[1] > 1 else {dim[0]: chunks}
        for dim in dimensions
    )
    assert len(dynamic_shapes) == len(operands)
    positions = tuple(i for i, value in enumerate(operands) if value is not None)
    distinct, aliases = [], []
    by_identity = {}
    for i in positions:
        identity = id(operands[i])
        if identity in by_identity:
            aliases.append((i, by_identity[identity]))
        else:
            by_identity[identity] = i
            distinct.append(i)
    args = tuple(operands[i] for i in distinct)
    sizes, strides = [], []
    for i, tensor in zip(distinct, args, strict=True):
        size, stride = list(tensor.shape), list(tensor.stride())
        dim = dimensions[i]
        if dim is not None:
            size[dim[0]] = None
            # In a single-batch view, the leading stride does not affect addressing.
            if dim[0] == 1 and size[0] == 1:
                stride[0] = None
        sizes.append(size)
        strides.append(stride)
    guard = TensorGuards(*args, dynamic_dims_sizes=sizes, dynamic_dims_strides=strides)
    module = _ExportModule(operation)
    with torch.no_grad():
        exported = torch.export.export(module, operands, strict=True, dynamic_shapes={"operands": dynamic_shapes})
        with TemporaryDirectory(prefix="ark-training-") as folder:
            path = str(Path(folder) / "launcher.pt2")
            with _limit_tma_swizzle_box(key[0] == "joint_attention_forward"):
                torch._inductor.aoti_compile_and_package(
                    exported, package_path=path, inductor_configs={"triton.cudagraphs": False},
                )
            model = torch._inductor.aoti_load_package(path, run_single_threaded=True)

    _, output = model.loader.get_call_spec()
    output = _pytree.treespec_loads(output)
    flat_tuple = output.type is tuple and all(child.is_leaf() for child in output.children())
    check = guard.check
    run = model.loader.boxed_run
    run_lock = Lock()
    pick_args = None if len(positions) == len(operands) else itemgetter(*positions)
    pick_guard = itemgetter(*distinct) if aliases else None
    calls = rejects = 0

    def invoke(*current):
        nonlocal calls, rejects
        supplied = current if pick_args is None else pick_args(current)
        checked = supplied if pick_guard is None else pick_guard(current)
        if not check(*checked) or (aliases and any(current[i] is not current[j] for i, j in aliases)):
            if _trace:
                if rejects == 0:
                    print("NATIVE GUARD REJECTED", key[:2],
                          guard.check_verbose(*checked, tensor_check_names=[str(i) for i in distinct]),
                          flush=True)
                rejects += 1
            return None
        with run_lock:
            values = run(list(supplied))
        if _trace:
            if calls in (0, 279):
                print("NATIVE DISPATCH", key[:2], calls + 1, flush=True)
            calls += 1
        return tuple(values) if flat_tuple else _pytree.tree_unflatten(values, output)

    return invoke


def launcher(key, operation, operands, dimensions, bounds):
    """Reuse a dimension-polymorphic launcher, compiling from the first eligible inputs."""
    device = operands[0].device
    key = (key, bounds, device)
    if key not in _launchers:
        with _build_lock:
            if key not in _launchers:
                try:
                    _launchers[key] = _build(key[0], operation, operands, dimensions, bounds)
                except (torch._dynamo.exc.Unsupported, torch._dynamo.exc.UserError, RuntimeError) as error:
                    warnings.warn(f"Native Ark training launcher {key[0]} unavailable: {error}", stacklevel=2)
                    _launchers[key] = None
    return _launchers[key]


class _ForwardContext:
    def __init__(self, needs_input_grad):
        self.needs_input_grad = needs_input_grad
        self.saved = ()
        self.materialize = True

    def save_for_backward(self, *tensors):
        self.saved = tensors

    def set_materialize_grads(self, enabled):
        self.materialize = enabled


def short_training_shape(x):
    if not active(x):
        return None
    shape = _training.get()
    return shape if shape.matches(x) else None


def autograd_forward(*, attributes=(), shape_attribute=None, materialize=True, tensor_position=0):
    """Lower an operator's forward and preserve its existing autograd bookkeeping."""
    from functools import wraps

    def decorate(forward):
        cache = {}

        @wraps(forward)
        def apply(ctx, *args, **kwargs):
            if (torch.compiler.is_compiling() or ctx is None or kwargs or not args
                    or not isinstance(args[tensor_position], torch.Tensor)):
                return forward(ctx, *args, **kwargs)
            x = args[tensor_position]
            shape = short_training_shape(x)
            if shape is None:
                return forward(ctx, *args, **kwargs)
            ctx.launcher_shape = shape
            needs = ctx.needs_input_grad
            constants, positions, tensors = [], [], []
            for i, value in enumerate(args):
                if isinstance(value, torch.Tensor):
                    constants.append(None)
                    positions.append(i)
                    tensors.append(value)
                elif value is None or isinstance(value, (bool, float, int, str, tuple, torch.dtype)):
                    constants.append(value)
                else:
                    # Workspaces and other owner-specific objects use eager dispatch.
                    return forward(ctx, *args, **kwargs)
            constants, positions, operands = tuple(constants), tuple(positions), tuple(tensors)
            key = (x.device, shape, needs, constants, positions)
            if key not in cache:
                result = forward(ctx, *args)
                metadata = tuple(getattr(ctx, attribute) for attribute in attributes)

                def operation(*tensors):
                    state = _ForwardContext(needs)
                    values = iter(tensors)
                    operands = tuple(next(values) if i in positions else value
                                     for i, value in enumerate(constants))
                    result = forward(state, *operands)
                    outputs = result if isinstance(result, tuple) else (result,)
                    return *outputs, *state.saved

                dimensions = tuple(
                    (1, shape.chunk_size) if x.ndim >= 3 and x.shape[1] == args[tensor_position].shape[1] else None
                    for x in operands
                )
                identifier = (forward.__module__, forward.__qualname__, key)
                run = launcher(identifier, operation, operands, dimensions, shape.short_bounds)
                cache[key] = run, metadata, len(result) if isinstance(result, tuple) else 1
                return result
            run, metadata, length = cache[key]
            result = run(*operands) if run is not None else None
            if result is None:
                return forward(ctx, *args)
            ctx.save_for_backward(*result[length:])
            for attribute, value in zip(attributes, metadata, strict=True):
                setattr(ctx, attribute, value)
            if shape_attribute is not None:
                setattr(ctx, shape_attribute, x.shape)
            if not materialize:
                ctx.set_materialize_grads(False)
            return result[0] if length == 1 else result[:length]

        return apply

    return decorate


def autograd_backward(*, attributes, shape_attribute=None, flat_rows=(), flat_scales=(), eligible=None, shape_from_gradient=False):
    """Lower a VJP, with the original saved tensors as runtime operands."""
    from collections import namedtuple
    from functools import wraps

    context_type = namedtuple("BackwardContext", ("saved_tensors", *attributes))

    def decorate(backward):
        cache = {}

        @wraps(backward)
        def apply(ctx, *grads):
            shape = getattr(ctx, "launcher_shape", None)
            if (torch.compiler.is_compiling() or shape is None
                    or torch.is_grad_enabled()
                    or (eligible is not None and not eligible(ctx))
                    or torch.cuda.is_current_stream_capturing()):
                return backward(ctx, *grads)
            x = grads[0]
            if x is None:
                x = next((grad for grad in grads[1:] if grad is not None), None)
            if x is None or not shape.matches(x):
                return backward(ctx, *grads)
            length = x.shape[1]
            metadata = tuple(None if field == shape_attribute else getattr(ctx, field)
                             for field in attributes)
            saved = ctx.saved_tensors
            key = (x.device, shape, metadata, tuple(grad is not None for grad in grads), saved[0].requires_grad)
            operands = (*saved, *grads)
            if key not in cache:
                saved_count = len(saved)
                shape_index = attributes.index(shape_attribute) if shape_attribute is not None else None

                def operation(*values):
                    static = metadata
                    if shape_index is not None:
                        shape = values[saved_count].shape if shape_from_gradient or shape_attribute == "x_shape_og" else values[0].shape
                        static = (*metadata[:shape_index], shape, *metadata[shape_index+1:])
                    return backward(context_type(values[:saved_count], *static), *values[saved_count:])

                dimensions = []
                scales = dict(flat_scales)
                for slot, value in enumerate(operands):
                    axis = None
                    if value is not None and value.ndim >= 3 and value.shape[1] == length:
                        axis = (1, shape.chunk_size)
                    elif value is not None and slot in flat_rows and value.shape[0] == length:
                        axis = (0, shape.chunk_size)
                    elif value is not None and slot in scales and value.shape[0] == length * scales[slot]:
                        axis = (0, shape.chunk_size * scales[slot])
                    dimensions.append(axis)
                identifier = (backward.__module__, backward.__qualname__, key)
                cache[key] = launcher(identifier, operation, operands, dimensions, shape.short_bounds)
            run = cache[key]
            result = run(*operands) if run is not None else None
            return backward(ctx, *grads) if result is None else result

        return apply

    return decorate
