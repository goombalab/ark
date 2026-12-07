"""Exercise the current matrix VJP's partial-gradient addresses above int32."""
import pytest
import torch

from fla.ops.ark.log_state_recurrence.chunk_bwd_kernels import (
    chunk_log_state_bwd_kernel_reduce_dqk,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_matrix_partial_gradient_offsets_past_two_billion_elements():
    # Matrix VJP partials have four key/query tiles per token. The fifth
    # batch starts at 2**31 FP32 elements, independently of element byte size.
    b, t, h, d = 5, 65536, 16, 128
    per_batch = t * h * d
    assert 4 * per_batch * 4 == 2**31
    required = (b * per_batch * 4 + 3 * b * per_batch) * 4
    if torch.cuda.mem_get_info()[0] < required + 4 * 1024**3:
        pytest.skip("requires the matrix-VJP workspaces plus 4 GiB of free memory")

    # Read-only aliasing is intentional: QP and KP have identical layout.
    partial = torch.empty((b, t // 64, h, 16, 16, d), device="cuda")
    feature = 1.0 + 2.0 * (torch.arange(d, device="cuda") % 2)
    for batch in range(b):
        partial[batch].copy_(feature * (batch + 1))
    q = torch.zeros((b, t, h, d), device="cuda")
    dq = torch.empty_like(q)
    dk = torch.empty_like(q)
    qr, block = 2, 256
    qblocks = b * t * h // qr
    chunk_log_state_bwd_kernel_reduce_dqk[
        (qblocks + b * per_batch // block,)
    ](
        partial, q, None, False, partial, q, None, dq, dk,
        t, h, h, d, b, block, d, qr,
        num_warps=4, enable_fp_fusion=False,
    )
    # Nonconstant feature cotangents keep the query projection nonzero, so
    # both QP and KP address wrapping is observable. Query/key gradients
    # sum their causally eligible tiles; every batch has a distinct factor.
    # These integer-valued results are exactly representable in FP32. Address
    # correctness must be exact under every --precision policy.
    for batch in range(b):
        for token in (0, 15, 16, 31, 32, 47, 48, t - 1):
            expected_q = (token % 64 // 16 + 1) * (batch + 1) * (feature - 2.0)
            expected_k = (4 - token % 64 // 16) * (batch + 1) * feature
            torch.testing.assert_close(
                dq[batch, token], expected_q.expand(h, d), rtol=0, atol=0,
            )
            torch.testing.assert_close(
                dk[batch, token], expected_k.expand(h, d), rtol=0, atol=0,
            )
