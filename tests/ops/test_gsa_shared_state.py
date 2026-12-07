"""State-presence contracts for GSA's shared recurrent kernel launches."""

import pytest
import torch
import torch.nn.functional as F

from fla.ops.gsa import fused_recurrent_gsa
from fla.ops.gsa.naive import naive_recurrent_gsa
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ("state_kind", "varlen"),
    [("none", False), ("empty_pair", False), ("present", False), ("none", True), ("present", True)],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_gsa_shared_state_presence(state_kind, varlen, reverse):
    torch.manual_seed(193)
    lengths = [5, 8] if varlen else [13]
    boundaries = [0, *torch.tensor(lengths).cumsum(0).tolist()]
    q, k, v = [torch.randn(1, 13, 2, 17, device=device).requires_grad_() for _ in range(3)]
    s = torch.randn(1, 13, 2, 11, device=device).requires_grad_()
    g = F.logsigmoid(torch.randn_like(s)).detach().requires_grad_()
    states = None
    if state_kind == "present":
        states = (
            torch.randn(len(lengths), 2, 17, 11, device=device).requires_grad_(),
            torch.randn(len(lengths), 2, 11, 17, device=device).requires_grad_(),
        )
    inputs = (q, k, v, s, g, *(states or ()))
    refs, ref_states = [], []
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        operands = [tensor[:, start:end] for tensor in inputs[:5]]
        if reverse:
            operands = [tensor.flip(1) for tensor in operands]
        result, final = naive_recurrent_gsa(
            *operands,
            initial_state=tuple(state[index:index + 1] for state in states) if states else None,
            output_final_state=True,
        )
        refs.append(result.flip(1) if reverse else result)
        ref_states.append(final)
    reference = torch.cat(refs, dim=1)
    reference_states = tuple(torch.cat([state[index] for state in ref_states]) for index in range(2))
    initial_state = (None, None) if state_kind == "empty_pair" else states
    actual, actual_states = fused_recurrent_gsa(
        q, k, v, s, g, initial_state=initial_state, output_final_state=True,
        reverse=reverse,
        cu_seqlens=torch.tensor(boundaries, dtype=torch.int32, device=device) if varlen else None,
    )
    cotangents = [torch.randn_like(tensor) for tensor in (reference, *reference_states)]
    reference_gradients = torch.autograd.grad((reference, *reference_states), inputs, cotangents)
    actual_gradients = torch.autograd.grad((actual, *actual_states), inputs, cotangents)
    for name, expected, observed in zip(
        ("output", "key_state", "value_state", "dq", "dk", "dv", "ds", "dg", "dhk", "dhv"),
        (reference, *reference_states, *reference_gradients),
        (actual, *actual_states, *actual_gradients),
    ):
        assert_close(name, expected, observed, 0.005)
