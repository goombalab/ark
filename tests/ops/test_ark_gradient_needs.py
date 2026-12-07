"""Gradient selection must retain its input-to-output mapping across adapters."""
from types import SimpleNamespace

import pytest
import torch

from fla.ops.ark import attention
from fla.ops.ark.log_state_recurrence import chunk as matrix
from fla.ops.ark.packed_forgetting_attention import packed_causal as pc


FIELDS = ('q', 'k', 'v', 'indices', 'position', 'log_cum', 'valid', 'counts',
          'q_log', 'k_log', 'value', 'gate', 'route')
DIFFERENTIABLE = {'q', 'k', 'v', 'log_cum', 'q_log', 'k_log', 'value', 'gate'}


@pytest.mark.parametrize('requested', [None, *FIELDS, 'all'])
@pytest.mark.parametrize('fake', [False, True])
def test_joint_gradient_requests_keep_named_mapping(monkeypatch, requested, fake):
    enabled = set(FIELDS) if requested == 'all' else ({requested} if requested else set())
    needs = attention.GradientNeeds(**{name: name in enabled for name in FIELDS})
    assert tuple(needs) == tuple(name in enabled for name in FIELDS)
    tensors = {name: torch.full((1, 1, 1, 1), float(i + 1)) for i, name in enumerate(FIELDS)}
    packed = bool(enabled & {'q', 'k', 'v', 'log_cum'})
    preparation = object()
    sparse = SimpleNamespace(q=tensors['q'], prepare=lambda: preparation)
    monkeypatch.setattr(pc.BackwardState, 'from_tensors', classmethod(lambda cls, it: sparse))
    monkeypatch.setattr(matrix.BackwardState, 'from_tensors', classmethod(lambda cls, it: object()))

    def recurrent(state, *args, needs, **kwargs):
        assert isinstance(needs, matrix.GradientNeeds)
        for name in ('q_log', 'k_log', 'value', 'gate'):
            assert getattr(needs, name) == (name in enabled)
        assert needs.attention_mean == (packed and not fake)
        assert needs.attention_log == (packed and not fake)
        if not fake:
            assert kwargs['packed_rows'] is (preparation if packed else None)
        return matrix.Gradients(*(tensors.get(name) if getattr(needs, name) else None
                                  for name in matrix.Gradients._fields))

    def sparse_backward(*args, **kwargs):
        if fake:
            sparse_needs = args[1]
            assert isinstance(sparse_needs, pc.GradientNeeds)
            return pc.Gradients(*(tensors[name] if getattr(sparse_needs, name) else None
                                  for name in pc.Gradients._fields))
        assert packed and kwargs['prepared'] is preparation
        return pc.Gradients(*(tensors[name] for name in pc.Gradients._fields))

    monkeypatch.setattr(matrix, 'backward_fake' if fake else 'backward', recurrent)
    monkeypatch.setattr(pc, 'backward_fake' if fake else 'backward', sparse_backward)
    call = attention._joint_backward_fake if fake else attention._joint_backward
    # Lists are permitted only at the serialized custom-op boundary.
    result = call([], tensors['q'], 1.0, None, False, list(needs))
    for name, value in zip(FIELDS, result):
        if name in enabled & DIFFERENTIABLE:
            assert value is tensors[name]
        else:
            assert value is None
