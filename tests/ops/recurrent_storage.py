"""Compare recurrent arithmetic separately from BF16 storage quantization."""
import torch


def state_comparison_value(actual, reference):
    """Return the point in the stored value's rounding interval nearest the oracle.

    Comparing this point with the unrounded reference measures arithmetic error
    beyond unavoidable storage rounding. FP32 comparisons remain unchanged.
    Nonfinite stored values remain nonfinite so invalid results cannot be hidden.
    """
    value = actual.double()
    if actual.dtype != torch.bfloat16:
        return value
    previous = torch.nextafter(actual, torch.full_like(actual, -torch.inf)).double()
    following = torch.nextafter(actual, torch.full_like(actual, torch.inf)).double()
    # Extrapolate the last finite spacing at the overflow boundary.
    lower = torch.where(torch.isfinite(previous), (previous + value) / 2,
                        value - (following - value) / 2)
    upper = torch.where(torch.isfinite(following), (value + following) / 2,
                        value + (value - previous) / 2)
    nearest = torch.maximum(lower, torch.minimum(upper, reference))
    return torch.where(torch.isfinite(value), nearest, value)


def to_state_dtype(state, dtype):
    return type(state)(*(value.to(dtype) for value in state))
