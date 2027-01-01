"""Ark logstate decode validation coverage."""

import pytest
import torch
from fla.ops.ark.log_state_recurrence.decode import _fused_decode_step_logstate
from tests.ops import ark_decode_test_helpers as reuse
import os
import subprocess
import sys
from fla.ops.ark.log_state_recurrence.validation import _validate_decode_inputs
from fla.ops.ark.log_state_recurrence.validation import _validate_decode_outputs
import importlib
from fla.ops.ark.log_state_recurrence import validation
from tests.ops import ark_decode_test_helpers as common


@torch.compile(fullgraph=True)
def _decode_input_flags(q_log, k_log, gate, mean0, log0):
    """Fuse content checks; callers retain the individual device assertions."""
    return (
        (torch.isfinite(q_log) | torch.isneginf(q_log)).all(),
        (torch.isfinite(k_log) | torch.isneginf(k_log)).all(),
        (torch.isneginf(gate) | (torch.isfinite(gate) & (gate <= 0.0))).all(),
        torch.isfinite(mean0).all(),
        (torch.isfinite(log0) | torch.isneginf(log0)).all(),
        torch.where(
            torch.isneginf(log0)[..., None],
            mean0 == 0.0,
            torch.ones_like(mean0, dtype=torch.bool),
        ).all(),
    )


@torch.compile(fullgraph=True)
def _decode_output_flags(output, mean1, log1):
    """Fuse content checks; callers retain the individual device assertions."""
    return (
        torch.isfinite(output).all(),
        torch.isfinite(mean1).all(),
        (torch.isfinite(log1) | torch.isneginf(log1)).all(),
        torch.where(
            torch.isneginf(log1)[..., None],
            mean1 == 0.0,
            torch.ones_like(mean1, dtype=torch.bool),
        ).all(),
    )


@pytest.mark.parametrize('strided', [False, True])
@pytest.mark.parametrize('target,value', [
    ('none', 0.0),
    ('q', float('nan')), ('q', float('inf')), ('q', -float('inf')),
    ('k', float('nan')), ('k', float('inf')), ('k', -float('inf')),
    ('gate', 1.0), ('gate', float('nan')), ('gate', -float('inf')),
    ('mean', float('nan')), ('mean', float('inf')),
    ('log', float('inf')), ('log', -float('inf')),
    ('out', float('nan')), ('out', float('inf')),
])
def test_decode_validation_flags(target, value, strided, state_dtype):
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    q = torch.zeros(2, 4, 3, device='cuda')
    k = torch.zeros(2, 2, 3, device='cuda')
    gate = torch.full((2, 2), -0.1, device='cuda')
    mean = torch.ones(2, 2, 3, 10 if strided else 5, device='cuda', dtype=state_dtype)
    if strided:
        mean = mean[..., ::2]
    log_mass = torch.zeros(2, 2, 3, device='cuda', dtype=state_dtype)
    output = torch.ones(2, 4, 5, device='cuda')
    tensors = dict(q=q, k=k, gate=gate, mean=mean, log=log_mass, out=output)
    if target != 'none':
        tensor = tensors[target]
        tensor[(0,) * tensor.ndim] = value

    # Independent Python predicates on copied scalar values also cover the
    # distinction between valid structural -inf and invalid nonfinite data.
    import math
    def finite_or_absent(x):
        return math.isfinite(x) or x == -math.inf
    expected = [
        all(finite_or_absent(x) for x in q.flatten().tolist()),
        all(finite_or_absent(x) for x in k.flatten().tolist()),
        all(not math.isnan(x) and x <= 0 for x in gate.flatten().tolist()),
        all(math.isfinite(x) for x in mean.flatten().tolist()),
        all(finite_or_absent(x) for x in log_mass.flatten().tolist()),
        all(ell != -math.inf or all(x == 0 for x in row)
            for ell, row in zip(log_mass.flatten().tolist(), mean.reshape(-1, 5).tolist())),
    ]
    assert [bool(x) for x in _decode_input_flags(q, k, gate, mean, log_mass)] == expected
    output_expected = [all(math.isfinite(x) for x in output.flatten().tolist()), *expected[3:]]
    assert [bool(x) for x in _decode_output_flags(output, mean, log_mass)] == output_expected


@pytest.mark.parametrize('shape', [(1,20,128,128),(127,20,128,128),(128,20,128,128),(129,20,128,128),(128,16,64,64),(128,16,65,65)])
@pytest.mark.parametrize('strided',[False,True])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float32])
def test_logstate_decode_functional_outputs_and_state_match_oracle(shape,strided,dtype,monkeypatch, state_dtype, precision_policy):
    def call(**args):
        expected_buffer=args['final_state_buffers']
        out,_=_fused_decode_step_logstate(**args)
        return out,expected_buffer
    monkeypatch.setattr(reuse,'fused_decode_step_logstate',call)
    reuse._check_reuse_oracle(*shape,strided,'1+elu',dtype,5,False, state_dtype=state_dtype, precision_policy=precision_policy)


@pytest.mark.parametrize('kind', ['mean', 'log', 'zero'])
@pytest.mark.parametrize('mode', ['eager', 'graph'])
def test_fused_state_validation_rejects_invalid(kind, mode, state_dtype):
    import os
    import subprocess
    import sys
    result = subprocess.run(
        [sys.executable, __file__, "state", kind, mode, str(state_dtype).removeprefix("torch.")],
        capture_output=True, text=True, timeout=120,
        env={**os.environ, 'TRITON_DEBUG': '0', 'DEBUG_MODE': '1'},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'EXPECTED_DEVICE_ASSERT' in result.stdout


def _invalid_state_child():
    import sys
    kind,mode,dtype_name=sys.argv[2:]
    def call(**args):
        original=args['initial_state']
        _fused_decode_step_logstate(**args);torch.cuda.synchronize()
        if kind=='mean':original.mean[0,0,0,0]=float('nan')
        elif kind=='log':original.log_mass[0,0,0]=float('inf')
        elif kind=='zero':original.log_mass[0,0,0]=-float('inf');original.mean[0,0,0,0]=1
        try:
            if mode=='graph':
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):_fused_decode_step_logstate(**args)
                g.replay()
            else:_fused_decode_step_logstate(**args)
            torch.cuda.synchronize()
        except RuntimeError as e:
            if 'device-side assert' not in str(e):raise
            print('EXPECTED_DEVICE_ASSERT',flush=True);raise SystemExit(0)
        raise AssertionError('Invalid state escaped fused validation')
    reuse.fused_decode_step_logstate=call
    reuse._check_reuse_oracle(128,20,128,128,False,'1+elu',torch.bfloat16,5,False,state_dtype=getattr(torch,dtype_name))


@pytest.fixture
def enable_diagnostics(monkeypatch):
    monkeypatch.setenv('DEBUG_MODE', '1')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.usefixtures('enable_diagnostics')
@pytest.mark.parametrize('batch,value_dim', [(0, 5), (2, 0), (1, 1), (2, 5)])
@pytest.mark.parametrize('strided', [False, True])
def test_logstate_decode_accepts_strided_and_empty_inputs_under_cuda_graph_replay(batch, value_dim, strided, state_dtype):
    q = torch.full((batch, 4, 6), float('nan'), device='cuda')[..., ::2]
    q.fill_(-float('inf'))
    k = q[:, ::2]
    gate = torch.full((batch, 4), float('nan'), device='cuda')[:, ::2]
    gate.fill_(-float('inf'))
    mean = torch.full((batch, 2, value_dim * 2, 3), float('nan'), device='cuda', dtype=state_dtype).transpose(-1, -2)[..., ::2]
    mean.zero_()
    log = torch.full((batch, 2, 6), float('nan'), device='cuda', dtype=state_dtype)[..., ::2]
    log.fill_(-float('inf'))
    out = torch.full((batch, 4, value_dim * 2), float('nan'), device='cuda')[..., ::2]
    out.zero_()
    if not strided:
        q, k, gate, mean, log, out = [x.contiguous() for x in (q, k, gate, mean, log, out)]
    def check():
        _validate_decode_inputs(q, k, gate, mean, log)
        _validate_decode_outputs(out, mean, log)
    for _ in range(3):
        check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        check()
    graph.replay()
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.usefixtures('enable_diagnostics')
def test_finite_float64_is_not_downcast_for_validation():
    q = torch.full((1, 2, 3), 1e100, device='cuda', dtype=torch.float64)
    k = q[:, :1]
    gate = torch.full((1, 1), -1e100, device='cuda', dtype=torch.float64)
    mean = torch.full((1, 1, 3, 5), 1e100, device='cuda', dtype=torch.float64)
    out = mean[:, :, 0]
    _validate_decode_inputs(q, k, gate, mean, k)
    _validate_decode_outputs(out, mean, k)
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.usefixtures('enable_diagnostics')
@pytest.mark.parametrize('target', ['q', 'k', 'g', 'm', 'l', 'zero', 'o', 'om', 'ol', 'ozero', 'q_strided'])
@pytest.mark.parametrize('mode', ['eager', 'graph'])
def test_invalid_content_asserts_with_diagnostics_enabled(target, mode, state_dtype):
    result = subprocess.run(
        [sys.executable, __file__, "content", target, mode, str(state_dtype).removeprefix("torch.")], capture_output=True, text=True,
        env={**os.environ, 'TRITON_DEBUG': '0', 'DEBUG_MODE': '1'}, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'EXPECTED_DEVICE_ASSERT' in result.stdout


def _invalid_child(target, mode, state_dtype):
    state_dtype = getattr(torch, state_dtype)
    q = torch.zeros(1, 2, 3, device='cuda')
    k = torch.zeros(1, 1, 3, device='cuda')
    gate = torch.zeros(1, 1, device='cuda')
    mean = torch.zeros(1, 1, 3, 5, device='cuda', dtype=state_dtype)
    log = torch.zeros(1, 1, 3, device='cuda', dtype=state_dtype)
    out = torch.zeros(1, 2, 5, device='cuda')
    if target == 'q_strided':
        q = torch.zeros(1, 2, 6, device='cuda')[..., ::2]
        q[0, 0, 1] = float('nan')
    elif target in ('zero', 'ozero'):
        log[0, 0, 0] = -float('inf')
        mean[0, 0, 0, 0] = 1
    else:
        tensor = dict(q=q, k=k, g=gate, m=mean, l=log, o=out, om=mean, ol=log)[target]
        tensor[(0,) * tensor.ndim] = 1 if target == 'g' else float('nan')
    def check():
        if target.startswith('o'):
            _validate_decode_outputs(out, mean, log)
        else:
            _validate_decode_inputs(q, k, gate, mean, log)
    try:
        if mode == 'graph':
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                check()
            graph.replay()
        else:
            check()
        torch.cuda.synchronize()
    except RuntimeError as exc:
        if 'device-side assert' not in str(exc):
            raise
        print('EXPECTED_DEVICE_ASSERT', flush=True)
    else:
        raise AssertionError('Invalid content escaped validation')


def test_decode_validation_disabled_by_default(monkeypatch):
    monkeypatch.setenv('DEBUG_MODE', '0')
    # No tensor inspection or GPU launch is allowed in this mode.
    validation._validate_decode_inputs(None, None, None, None, None)
    validation._validate_decode_outputs(None, None, None)


@pytest.mark.parametrize('debug', [False, True])
@pytest.mark.parametrize('graph', [False, True])
@torch.inference_mode()
def test_decode_validation_launches(debug, graph, precision_policy, monkeypatch, state_dtype):
    monkeypatch.setenv('DEBUG_MODE', '1' if debug else '0')
    # DEBUG_MODE, not the global Triton setting, controls these passes.
    monkeypatch.setenv('TRITON_DEBUG', '0' if debug else '1')
    launches = []

    class TrackedKernel:
        def __init__(self, kernel, name):
            self.kernel, self.name = kernel, name

        def __getitem__(self, grid):
            launch = self.kernel[grid]

            def run(*args, **kwargs):
                launches.append(self.name)
                return launch(*args, **kwargs)
            return run

    for name in ('_validate_decode_inputs_kernel', '_validate_decode_outputs_kernel'):
        monkeypatch.setattr(validation, name, TrackedKernel(getattr(validation, name), name))
    shape, dtype = (1, 4, 17, 19), torch.bfloat16
    expected_launches = ['_validate_decode_inputs_kernel', '_validate_decode_outputs_kernel'] if debug else []
    module = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')
    decode_step = module._fused_decode_step_logstate
    feature_dtypes = []

    def checked_step(**kwargs):
        launches.clear()
        result = decode_step(**kwargs)
        assert launches == expected_launches
        feature_dtypes.append(kwargs["q_feature_log"].dtype)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(module, "_fused_decode_step_logstate", checked_step)
        common.check_actual_policy('common', shape, dtype, precision_policy, monkeypatch, state_dtype=state_dtype)
    assert feature_dtypes == [torch.float32, torch.bfloat16]
    if graph:
        args, _, reference, baseline = common.CACHE[(shape, dtype, state_dtype)]
        decode = importlib.import_module('fla.ops.ark.log_state_recurrence.decode')._fused_decode_step_logstate
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            decode(**args)
        stream.synchronize()
        torch.cuda.current_stream().wait_stream(stream)
        launches.clear()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured, stream=stream):
            output, _ = decode(**args)
        for _ in range(3):
            captured.replay()
        torch.cuda.synchronize()
        assert launches == expected_launches
        precision_policy.assert_close(output[:, 0].double(), reference, kind='forward', baseline=baseline.double())


if __name__ == '__main__':
    if sys.argv[1] == 'state':
        _invalid_state_child()
    elif sys.argv[1] == 'content':
        _invalid_child(*sys.argv[2:])
    else:
        raise ValueError(f"Unknown validation child: {sys.argv[1]}")


@pytest.mark.parametrize("layout", ["outputs", "shifted", "cross", "input", "expanded_mean", "expanded_log"])
@pytest.mark.parametrize("compiled", [False, True])
def test_decode_rejects_overlapping_destinations(layout, compiled):
    from fla.ops.ark.log_state_recurrence.decode import prepare_log_decode_state
    from fla.ops.ark.state import LogArkState

    shape = (1, 2, 4, 8)
    storage = torch.zeros(65)
    initial = LogArkState(storage[:-1].view(shape), torch.zeros(shape[:-1]))
    value = torch.zeros(shape)
    mean, log = torch.empty(shape), torch.empty(shape[:-1])
    if layout == "outputs":
        log = mean[..., 0]
    elif layout == "shifted":
        mean = storage[1:].view(shape)
    elif layout == "cross":
        log = initial.mean[..., 1]
    elif layout == "input":
        mean = value
    elif layout == "expanded_mean":
        mean = mean[..., :1].expand_as(mean)
    else:
        log = log[..., :1].expand_as(log)

    def prepare(mean, log):
        return prepare_log_decode_state(
            initial, LogArkState(mean, log), inplace_state=False,
            log_mass_scratch=None, inputs=(value,), expected_shape=shape,
        ).destination

    if compiled:
        prepare = torch.compile(prepare, fullgraph=True, backend="eager")
    with pytest.raises((ValueError, RuntimeError), match="overlap"):
        prepare(mean, log)


def test_decode_accepts_disjoint_output_views():
    from fla.ops.ark.log_state_recurrence.decode import prepare_log_decode_state
    from fla.ops.ark.state import LogArkState

    arena = torch.empty(2, 4, 2)
    initial = LogArkState(arena[:, :, 0].view(1, 1, 2, 4), torch.zeros(1, 1, 2))
    final = LogArkState(arena[:, :, 1].view(1, 1, 2, 4), torch.empty(1, 1, 2))
    state = prepare_log_decode_state(
        initial, final, inplace_state=False, log_mass_scratch=None,
        inputs=(), expected_shape=initial.mean.shape,
    )
    assert state.destination.mean is final.mean
    assert state.destination.log_mass is final.log_mass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("target", ["same", "shifted", "scratch"])
def test_decode_rejects_dlpack_overlap(target):
    from fla.ops.ark.log_state_recurrence.decode import prepare_log_decode_state
    from fla.ops.ark.state import LogArkState

    storage = torch.zeros(65, device="cuda")
    mean = storage[:-1].view(1, 2, 4, 8)
    log = torch.zeros(mean.shape[:-1], device="cuda")
    inplace = target == "scratch"
    start = int(target == "shifted")
    alias = torch.from_dlpack(storage[start:start + mean.numel()]).view_as(mean)
    with pytest.raises(ValueError, match="overlap"):
        prepare_log_decode_state(
            LogArkState(mean, log), None if inplace else LogArkState(alias, log.clone()),
            inplace_state=inplace, log_mass_scratch=torch.from_dlpack(log) if inplace else None,
            inputs=(), expected_shape=mean.shape,
        )
