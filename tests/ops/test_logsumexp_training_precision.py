"""Log-sum-exp must retain FP32 normalization in every execution mode."""
import pytest
import torch

from fla.ops.utils.logsumexp import logsumexp_fwd
from tests.ark_execution_modes import MODES

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("width", [17, 128, 4097])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale", [None, 1.25])
def test_logsumexp_training_precision(mode, width, dtype, scale, precision_policy):
    # Numerical assertions, including future cases, use the selected policy.
    torch.manual_seed(2401)
    x = torch.randn(7, width, device="cuda", dtype=dtype)

    def operation(value):
        return logsumexp_fwd(value, scale=scale, dtype=torch.float32)

    run = operation
    if "compile" in mode:
        torch.compiler.reset()
        run = torch.compile(operation, fullgraph="fullgraph" in mode, dynamic=False,
                            options={"triton.cudagraphs": False})
    graph = None
    if "cudagraph" in mode:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = run(x)
        torch.cuda.current_stream().wait_stream(stream)

    for _ in range(2):
        x.normal_()
        if graph is None:
            output = run(x)
        else:
            graph.replay()
        factor = 1.0 if scale is None else scale
        reference = torch.logsumexp(x.double() * factor, -1)
        baseline = torch.logsumexp(x.float() * factor, -1)
        assert output.dtype == torch.float32
        precision_policy.assert_close(output.double(), reference,
                                      baseline=baseline.double(), kind="log")
