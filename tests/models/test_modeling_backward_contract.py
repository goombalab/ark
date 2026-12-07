"""The shared model test must detect broken backward, including without varlen."""
from types import SimpleNamespace

import pytest
import torch

from . import test_modeling_base as shared


@pytest.mark.parametrize('varlen,defect', [
    (False, None), (True, None),
    (False, 'missing'), (True, 'missing'),
    (False, 'nonfinite'), (True, 'nonfinite'),
    (True, 'missing_varlen'), (True, 'nonfinite_varlen'),
])
def test_shared_backward_checks_gradients(monkeypatch, varlen, defect):
    class ToyConfig:
        pass

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(7, 4)
            self.scale = torch.nn.Parameter(torch.ones(4))
            if defect == 'nonfinite':
                self.scale.register_hook(lambda grad: grad * float('nan'))

        @property
        def base_model(self):
            return self

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, ids, **kwargs):
            variable = kwargs.get('cu_seqlens') is not None
            broken = defect == 'missing' or (variable and defect == 'missing_varlen')
            scale = self.scale.detach() if broken else self.scale
            if variable and defect == 'nonfinite_varlen':
                scale = scale.clone()
                scale.register_hook(lambda grad: grad * float('nan'))
            return SimpleNamespace(hidden_states=(self.embedding(ids) * scale,))

    model = Model()
    monkeypatch.setattr(shared, 'device', 'cpu')
    monkeypatch.setattr(shared, 'MODELING_UNSUPPORTED_VARLEN', [] if varlen else ['ToyConfig'])
    monkeypatch.setattr(shared, 'create_model_and_config',
                        lambda *args, **kwargs: (model, SimpleNamespace(vocab_size=7, hidden_size=4)))
    if defect:
        with pytest.raises(AssertionError, match='missing fixed gradient|nonfinite .* gradient|gradient connectivity differs'):
            shared.run_test_model_forward_backward(1, 2, 3, 1, 4, ToyConfig, False, torch.float32)
    else:
        shared.run_test_model_forward_backward(1, 2, 3, 1, 4, ToyConfig, False, torch.float32)
        assert model.scale.grad is not None
