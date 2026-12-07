"""Exact architecture dispatch and current-device cache normalization."""
import pytest
import torch

import fla.utils as utils


@pytest.fixture(autouse=True)
def clear_device_cache():
    cache = getattr(utils, '_is_hopper_device', None)
    if cache is not None:
        cache.cache_clear()
    yield
    if cache is not None:
        cache.cache_clear()


@pytest.mark.parametrize('capability, expected', [((9, 0), True), ((9, 1), False), ((8, 0), False), ((10, 0), False)])
def test_hopper_requires_exact_capability(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: capability)
    assert utils.is_hopper_device(torch.device('cuda:0')) is expected


def test_unindexed_device_tracks_current_device(monkeypatch):
    current = [0]
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: current[0])
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (9, 0) if device.index == 0 else (10, 0))
    assert utils.is_hopper_device(torch.device('cuda'))
    current[0] = 1
    assert not utils.is_hopper_device(torch.device('cuda'))
    assert utils.is_hopper_device(torch.device('cuda:0'))
    current[0] = 0
    assert utils.is_hopper_device(torch.device('cuda'))


def test_explicit_device_result_is_cached(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (9, 0))
    assert utils.is_hopper_device(torch.device('cuda:0'))
    def unexpected_query(device=None):
        raise AssertionError('cached explicit-device dispatch queried CUDA again')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', unexpected_query)
    monkeypatch.setattr(torch.cuda, 'current_device', unexpected_query)
    assert utils.is_hopper_device(torch.device('cuda:0'))


@pytest.mark.parametrize('fullgraph', [False, True])
def test_hopper_dispatch_compile_and_graph_replay(fullgraph):
    x = torch.zeros(17, device='cuda')
    expected_increment = 1 if torch.cuda.get_device_capability(x.device) == (9, 0) else 2

    def dispatch(value):
        return value + (1 if utils.is_hopper_device(value.device) else 2)

    compiled = torch.compile(dispatch, fullgraph=fullgraph)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            compiled(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = compiled(x)
    for value in (3, -5):
        x.fill_(value)
        graph.replay()
        torch.testing.assert_close(output, torch.full_like(x, value + expected_increment), rtol=0, atol=0)
