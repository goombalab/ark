"""Test-owned auxiliary dispatch observation and numerical isolation."""

from contextlib import ExitStack, contextmanager
from unittest.mock import Mock, patch

import torch


@contextmanager
def auxiliary_dispatch_spy():
    """Count eager custom-op calls without changing production diagnostics."""
    calls = Mock()
    with ExitStack() as stack:
        for name in ("fused_aux_v2_fwd", "fused_aux_log_v2_fwd",
                     "fused_aux_v2_aggregate", "fused_aux_log_v2_aggregate"):
            spy = stack.enter_context(
                patch.object(
                    torch.ops.ark,
                    name,
                    wraps=getattr(torch.ops.ark, name),
                )
            )
            calls.attach_mock(spy, name)
        yield calls


def auxiliary_dispatch_count(spy):
    return len(spy.mock_calls)


@contextmanager
def isolated_auxiliary_diagnostics(failures, *, cuda_devices):
    """Preserve numerical settings/RNG and assert only this test's records."""
    failure_start = len(failures)
    old_precision = torch.get_float32_matmul_precision()
    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            yield
    finally:
        recorded = failures[failure_start:]
        del failures[failure_start:]
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
        assert not recorded, "\n".join(recorded)
