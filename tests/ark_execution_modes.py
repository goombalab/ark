"""Representative execution coverage; numerical contracts remain in the callers."""
import torch

MODES = ("eager", "compile", "cudagraph", "compile_cudagraph",
         "fullgraph_compile", "fullgraph_compile_cudagraph")


class TrainingExecution:
    """Compile fixed-shape forward/AOT backward; capture both for graph modes.

    Fullgraph modes reject graph breaks; ordinary compile modes permit them.
    Explicit graphs are independent of Inductor's optional internal graph mode.
    The callable must not mutate gradients; use autograd.grad, not accumulation.
    """
    def __init__(self, forward, inputs, parameters, mode, *, output_gradients=None):
        self.output_gradients = output_gradients
        self.compilations = 0
        self.mode = mode
        if "compile" in mode:
            # Each case owns its compiled model. Prior cases must not exhaust
            # Dynamo's per-code cache limit and silently force this one eager.
            torch.compiler.reset()
            from torch._dynamo.backends.registry import lookup_backend
            inductor = lookup_backend("inductor")

            def backend(gm, example_inputs):
                self.compilations += 1
                # Production backward runs outside the forward autocast context.
                import torch._functorch.config as aot_config
                with aot_config.patch(backward_pass_autocast="off"):
                    return inductor(gm, example_inputs, config_patches={"triton.cudagraphs": False})
            # Replay reuses fixed-shape buffers. Do not auto-generalize shapes
            # from earlier compiled tests into symbolic autograd outputs.
            forward = torch.compile(forward, backend=backend, dynamic=False,
                                    fullgraph="fullgraph" in mode)
        self.forward = forward
        self.inputs = inputs
        self.leaves = (*[x for x in inputs if x.requires_grad], *parameters)
        self.graph = None
        if "cudagraph" in mode:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                stable = 0
                for iteration in range(10):
                    before = self.compilations
                    self.step()
                    stable = stable + 1 if self.compilations == before else 0
                    if iteration >= 2 and stable >= 2:
                        break
                else:
                    raise AssertionError("compilation did not stabilize before capture")
                warmed_compilations = self.compilations
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.captured = self.step()
                assert self.compilations == warmed_compilations, \
                    "graph capture triggered compilation after warmup"
            torch.cuda.current_stream().wait_stream(stream)

    def step(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.forward(*self.inputs)
        gradients = torch.autograd.grad(
            outputs, self.leaves,
            self.output_gradients if self.output_gradients is not None else tuple(torch.ones_like(y) for y in outputs),
            allow_unused=True,
        )
        return outputs, gradients

    def run(self):
        if self.graph is None:
            result = self.step()
        else:
            self.graph.replay()
            result = self.captured
        if "compile" in self.mode:
            assert self.compilations > 0, "compiled test silently ran entirely eager"
        return tuple(tuple(None if x is None else x.detach().clone() for x in xs)
                     for xs in result)


def check_result(actual, expected, precision_policy):
    # Execution parity supplements the independent numerical-oracle tests.
    # In baseline-budget mode the eager reference has zero error, requiring exact parity.
    for kind, aa, ee in zip(("forward", "backward"), actual, expected):
        assert len(aa) == len(ee)
        for index, (a, e) in enumerate(zip(aa, ee)):
            assert (a is None) == (e is None), (kind, index)
            if a is not None:
                assert a.dtype == e.dtype
                precision_policy.assert_close(a.double(), e.double(),
                                              baseline=e.double(), kind=kind,
                                              msg=lambda detail: f"{kind}[{index}]: {detail}")
