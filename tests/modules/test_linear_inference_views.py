"""Prepared inference views follow the Linear owner's storage lifecycle."""
import copy

import pytest
import torch
import torch.nn.functional as F

from fla.modules.linear import Linear, Projection, split_packed_outputs


@pytest.mark.parametrize("transition", ["update", "copy_load", "assign_load",
                                        "convert", "deepcopy", "replace"])
@torch.inference_mode()
def test_inference_views_follow_live_parameters(transition, precision_policy):
    torch.manual_seed(1139)
    model = Linear({"a": Projection(16, 3), "b": Projection(16, 5)},
                   device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn(2, 17, 16, device="cuda", dtype=torch.bfloat16)
    # Populate all execution caches before changing the owning state.
    model(x)
    original_addresses = tuple(p.data_ptr() for p in model.parameters())
    original_keys = tuple(model.state_dict())
    if transition == "update":
        for parameter in model.parameters():
            parameter.add_(.03125)
    elif transition in ("copy_load", "assign_load"):
        state = {name: value.clone() + .03125 for name, value in model.state_dict().items()}
        model.load_state_dict(state, assign=transition == "assign_load")
    elif transition == "convert":
        model = model.float().bfloat16()
    elif transition == "deepcopy":
        model = copy.deepcopy(model)
    else:
        model.a.weight = torch.nn.Parameter(model.a.weight.clone() + .03125)
    assert tuple(model.state_dict()) == original_keys
    if transition in ("update", "copy_load"):
        assert tuple(p.data_ptr() for p in model.parameters()) == original_addresses
    for change in (.015625, -.03125):
        x.add_(change)
        actual = model(x)
        for name, child in model.named_children():
            reference = F.linear(x.double(), child.weight.double())
            native = F.linear(x, child.weight)
            precision_policy.assert_close(actual[name].double(), reference,
                                          baseline=native.double(), kind="forward")
            assert child.weight.dtype == torch.bfloat16


def test_output_split_preserves_tensor_override_protocol():
    calls = []

    class SplitOverride(torch.Tensor):
        @classmethod
        def __torch_function__(cls, function, types, args=(), kwargs=None):
            if function is torch.Tensor.split:
                dim = args[2] if len(args) > 2 else (kwargs or {})["dim"]
                calls.append((args[1], dim))
                return "native-split-override"
            return super().__torch_function__(function, types, args, kwargs)

    y = torch.arange(16).reshape(2, 8).as_subclass(SplitOverride)
    assert split_packed_outputs(y, (3, 5), ()) == "native-split-override"
    assert calls == [((3, 5), -1)]


def test_output_split_preserves_torch_function_mode_protocol():
    calls = []

    class SplitMode(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, function, types, args=(), kwargs=None):
            if function is torch.Tensor.split:
                calls.append((args[1], (kwargs or {}).get("dim", -1)))
                return "native-mode-split-override"
            return function(*args, **(kwargs or {}))

    y = torch.arange(16).reshape(2, 8)
    with SplitMode():
        assert split_packed_outputs(y, (3, 5), ()) == "native-mode-split-override"
    assert calls == [((3, 5), -1)]
