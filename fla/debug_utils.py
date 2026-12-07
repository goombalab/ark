import logging
import os

import torch

logger = logging.getLogger(__name__)

def debug_enabled() -> bool:
    """Enable expensive numerical diagnostics with DEBUG_MODE=1."""
    return os.getenv("DEBUG_MODE", "0") == "1"


if debug_enabled():
    _red, _reset = "\033[91m", "\033[0m"
    logger.info(f"{_red}DEBUG_MODE=1: finite (nan/inf/-inf) checks are enabled.{_reset}")


def tensor_stats(t):
    if t is None:
        return "None"
    if not isinstance(t, torch.Tensor):
        return f"type={type(t)}"
    if t.numel() == 0:
        return f"shape={tuple(t.shape)} dtype={t.dtype} empty"
    tf = t.float() if t.is_floating_point() else t
    try:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    except Exception:
        rank = 0
    is_float = t.is_floating_point()
    nan_any = torch.isnan(tf).any().item() if is_float else False
    posinf_any = torch.isposinf(tf).any().item() if is_float else False
    neginf_any = torch.isneginf(tf).any().item() if is_float else False
    absmax = tf.abs().nan_to_num().max().item() if is_float else "na"
    mean = tf.nanmean().item() if is_float else "na"
    std = tf.nan_to_num().std().item() if is_float else "na"
    return (
        f"rank={rank} shape={tuple(t.shape)} dtype={t.dtype} device={t.device} "
        f"req_grad={t.requires_grad} "
        f"nan={nan_any} posinf={posinf_any} neginf={neginf_any} "
       f"absmax={absmax} mean={mean} std={std}"
    )


def log_tensor(function_name, name, t, kind="trace"):
    if not debug_enabled():
        return
    logger.info(f"{function_name} {kind}: {name} :: {tensor_stats(t)}")


def assert_finite(function_name, name, t, allow_neg_inf=False, kind="input"):
    if not debug_enabled():
        return
    if t is None or (isinstance(t, torch.Tensor) and not t.is_floating_point()):
        return
    if not isinstance(t, torch.Tensor) or t.numel() == 0:
        return
    msg_prefix = f"{function_name} {kind}: {name}"
    if torch.isnan(t).any():
        raise AssertionError(f"{msg_prefix} has nan :: {tensor_stats(t)}")
    if torch.isposinf(t).any():
        raise AssertionError(f"{msg_prefix} has inf :: {tensor_stats(t)}")
    if not allow_neg_inf and torch.isneginf(t).any():
        raise AssertionError(f"{msg_prefix} has -inf :: {tensor_stats(t)}")


def make_grad_hook(function_name: str, name: str):
    """Return a backward hook that runs assert_finite on the gradient. No-op unless DEBUG_MODE=1."""

    def hook(grad):
        assert_finite(function_name, name, grad, kind="grad")
        return grad

    return hook

