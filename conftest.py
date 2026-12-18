"""Project-wide pytest configuration."""

from __future__ import annotations

import pytest
import torch

from tests.ark_execution import MODES
from tests.precision_policy import PRECISION_POLICIES, get_precision_policy


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("ark precision")
    group.addoption(
        "--precision",
        action="store",
        choices=tuple(PRECISION_POLICIES),
        required=True,
        help="Numerical error budget for Ark precision checks.",
    )


def pytest_report_header(config: pytest.Config) -> str:
    return f"Ark precision contract: {config.getoption('--precision')}"


@pytest.fixture(scope="session")
def precision_policy(request: pytest.FixtureRequest):
    """Return the numerical contract selected for this pytest invocation."""

    # All numerical accuracy tests must use this fixture to honor --precision;
    # do not hardcode a policy or loop over policies inside a test.
    # Exact structural checks and tests of the policies themselves are separate.

    # cuBLAS flags are dynamic attributes that pytest may try to delete on teardown.
    matmul = torch.backends.cuda.matmul
    tf32 = matmul.allow_tf32
    bf16 = matmul.allow_bf16_reduced_precision_reduction
    if hasattr(matmul, "allow_bf16_reduced_precision_reduction_split_k"):
        bf16 = (bf16, matmul.allow_bf16_reduced_precision_reduction_split_k)
    try:
        matmul.allow_tf32 = False
        matmul.allow_bf16_reduced_precision_reduction = False
        yield get_precision_policy(request.config.getoption("--precision"))
    finally:
        matmul.allow_bf16_reduced_precision_reduction = bf16
        matmul.allow_tf32 = tf32


@pytest.fixture(params=['bfloat16', 'float32'])
def state_dtype(request):
    """Stored recurrent precision, independent of decode activation precision."""
    return getattr(torch, request.param)


@pytest.fixture
def ark_cuda_defaults():
    """Run layer-contract fixtures on the supported device; references stay independent."""
    if not torch.cuda.is_available():
        pytest.skip("Ark layer execution requires CUDA")
    with torch.device("cuda"):
        yield


@pytest.fixture(params=MODES)
def ark_execution(request, monkeypatch, record_property):
    """Never silently substitute eager execution for compilation or capture."""
    from tests.ark_execution import ArkExecution
    if not torch.cuda.is_available():
        pytest.skip('Ark execution modes require CUDA')
    torch._dynamo.reset()
    execution = ArkExecution(request.param)
    record_property('execution_mode', request.param)
    record_property('fullgraph', execution.fullgraph)
    record_property('requires_compilation', execution.compiled)
    record_property('requires_replay', execution.captured)
    original_replay = torch.cuda.CUDAGraph.replay

    def replay(graph):
        execution.replays += 1
        return original_replay(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, 'replay', replay)
    yield execution
    if execution.calls:
        if execution.compiled:
            assert execution.compilations > 0, 'no compiled graph executed'
        if execution.captured:
            assert execution.replays > 0, 'no CUDA graph replay executed'
    record_property('compiled_graphs', execution.compilations)
    record_property('cuda_graph_replays', execution.replays)
