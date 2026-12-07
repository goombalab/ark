"""Explicit execution modes shared by Ark numerical and integration tests."""
from __future__ import annotations

import gc
from contextlib import contextmanager

import torch

MODES = (
    "eager", "compiled", "cuda_graph", "compiled_cuda_graph",
    "fullgraph", "fullgraph_cuda_graph",
)


@contextmanager
def _capture_lifetime():
    # A previous test's graph can be held by Python cycles. Do not let its CUDA
    # resources be finalized by cyclic GC while another capture is active.
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _copy_input(value):
    """Own capture storage without erasing strided/expanded input coverage."""
    with torch.no_grad():
        target = torch.empty_strided(value.shape, value.stride(), device=value.device, dtype=value.dtype)
        source, destination = value, target
        for dim in reversed(range(value.ndim)):
            if value.shape[dim] > 1 and value.stride(dim) == 0:
                source = source.select(dim, 0)
                destination = destination.select(dim, 0)
        destination.copy_(source)
    return target


class _Call(torch.nn.Module):
    def __init__(self, function, modules):
        super().__init__()
        self.owners = torch.nn.ModuleList(modules)
        self.function = function

    def forward(self, *args):
        return self.function(*args)


class ArkExecution:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(f"Unknown Ark execution mode: {mode}")
        self.mode = mode
        self.fullgraph = mode in ("fullgraph", "fullgraph_cuda_graph")
        self.compiled = self.fullgraph or mode in ("compiled", "compiled_cuda_graph")
        self.captured = mode in ("cuda_graph", "compiled_cuda_graph", "fullgraph_cuda_graph")
        self.compilations = 0
        self.operators = set()
        self.replays = 0
        self.calls = 0

    def compile(self, function):
        if not self.compiled:
            return function
        from torch._dynamo.backends.registry import lookup_backend
        backend = lookup_backend("inductor")

        def recording_backend(gm, inputs):
            # Recompiling during capture is unsupported. Fail before Inductor
            # performs CUDA work that could invalidate this process's stream.
            assert not torch.cuda.is_current_stream_capturing(), (
                "compiled callable recompiled during CUDA graph capture"
            )
            self.compilations += 1
            for module in gm.modules():
                if isinstance(module, torch.fx.GraphModule):
                    self.operators.update(
                        str(node.target) for node in module.graph.nodes
                        if node.op == "call_function"
                    )
            return backend(gm, inputs)

        return torch.compile(function, backend=recording_backend, fullgraph=self.fullgraph)

    def assert_operator(self, name):
        assert any(target == name or target.startswith(name + ".") for target in self.operators), (
            f"Compiled graph did not contain {name}: {sorted(self.operators)}"
        )

    def operator(self, function, sample_args, *, modules=()):
        """Capture forward AND autograd backward, preserving parameter gradients.

        Higher-order derivative and hook-inspection tests deliberately do not use
        this API: make_graphed_callables does not support those contracts.
        """
        call = self.compile(_Call(function, modules))
        if self.captured:
            # AMP weight caching is incompatible with make_graphed_callables.
            # Test callers must use cache_enabled=False when autocast is active.
            # Capture owns its inputs: replay must not overwrite the test's
            # oracle leaves, and strided inputs retain their captured layout.
            owned = []
            with torch.no_grad():
                for value in sample_args:
                    sample = _copy_input(value)
                    if sample.is_floating_point():
                        unique = sample
                        for dim in reversed(range(sample.ndim)):
                            if sample.shape[dim] > 1 and sample.stride(dim) == 0:
                                unique = unique.select(dim, 0)
                        unique.mul_(0.75)
                    owned.append(sample.requires_grad_(value.requires_grad))
            with _capture_lifetime():
                call = torch.cuda.make_graphed_callables(
                    call, tuple(owned), allow_unused_input=True,
                )
            # Replay once with capture values, then the test supplies its
            # original values. The independent oracle checks the latter result.
            call(*owned)

        def run(*args):
            result = call(*args)
            self.calls += 1
            if self.compiled:
                assert self.compilations > 0, "compiled mode executed no compiled graph"
            return result

        return run

    def inference_operator(self, function, arguments):
        """Flatten named inference inputs; inputs must not alias output buffers.

        Used for independent decode updates, not in-place state evolution (which
        requires the explicit restoration contract of step).
        """
        from torch.utils._pytree import tree_flatten, tree_unflatten
        leaves, spec = tree_flatten(arguments)
        indices = [i for i, value in enumerate(leaves) if isinstance(value, torch.Tensor)]
        samples = tuple(leaves[i] for i in indices)

        def invoke(*values):
            flat = list(leaves)
            for i, value in zip(indices, values):
                flat[i] = value
            return function(**tree_unflatten(flat, spec))

        run = self.step(self.compile(invoke), samples, restore=lambda: None)
        if self.captured:
            changed = list(samples)
            for index, value in enumerate(samples):
                if value.is_floating_point():
                    changed[index] = value * 0.75
                    break
            run(*changed)
        return run(*samples)

    def step(self, function, sample_args, *, restore, restore_after_capture=True):
        """Capture a complete stateful step; compile its forward separately.

        restore resets warmup/capture mutations in-place, preserving all captured
        addresses. The caller owns model, optimizer and cache restoration.
        """
        if not self.captured:
            def eager(*args):
                result = function(*args)
                self.calls += 1
                return result
            return eager
        static_args = tuple(_copy_input(x).requires_grad_(x.requires_grad) for x in sample_args)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                function(*static_args)
                restore()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with _capture_lifetime(), torch.cuda.graph(graph, stream=stream):
            result = function(*static_args)
        torch.cuda.current_stream().wait_stream(stream)
        if restore_after_capture:
            restore()

        def replay(*args):
            assert len(args) == len(static_args)
            with torch.no_grad():
                for source, target in zip(args, static_args):
                    assert source.shape == target.shape and source.dtype == target.dtype
                    destination = target
                    for dim in reversed(range(target.ndim)):
                        if target.shape[dim] > 1 and target.stride(dim) == 0:
                            source = source.select(dim, 0)
                            destination = destination.select(dim, 0)
                    destination.copy_(source)
            graph.replay()
            self.calls += 1
            return result

        return replay
