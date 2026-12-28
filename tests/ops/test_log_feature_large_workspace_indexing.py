"""Exercise the current matrix VJP's partial-gradient addresses above int32."""
import pytest
import torch

from fla.ops.ark.log_state_recurrence.chunk_bwd_kernels import (
    chunk_log_state_bwd_kernel_reduce_dqk,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_matrix_partial_gradient_offsets_past_two_billion_elements():
    # QBOUND and KP now hold one reduced feature vector per token.
    # The fifth batch starts at 2**31 elements in each buffer.
    b, t, h, d = 5, 262144, 16, 128
    per_batch = t * h * d
    assert 4 * per_batch == 2**31
    required = 5 * b * per_batch * 4
    if torch.cuda.mem_get_info()[0] < required + 4 * 1024**3:
        pytest.skip("requires the matrix-VJP workspaces plus 4 GiB of free memory")

    q = torch.zeros((b, t, h, d), device="cuda")
    qbound, kp = torch.empty_like(q), torch.empty_like(q)
    feature = 1.0 + 2.0 * (torch.arange(d, device="cuda") % 2)
    # Supply the same causal tile sums that the former kernel reduced itself.
    tile = torch.arange(t, device="cuda") % 64 // 16
    for batch in range(b):
        values = feature * (batch + 1)
        qbound[batch].copy_((tile + 1)[:, None, None] * values)
        kp[batch].copy_((4 - tile)[:, None, None] * values)
    dq = torch.empty_like(q)
    dk = torch.empty_like(q)
    qr, block = 2, 256
    qblocks = b * t * h // qr
    chunk_log_state_bwd_kernel_reduce_dqk[
        (qblocks + b * per_batch // block,)
    ](
        q, None, False, kp, qbound, None, dq, dk,
        t, h, h, d, b, block, d, qr,
        num_warps=4, enable_fp_fusion=False,
    )
    # Nonconstant feature cotangents keep the query projection nonzero, so
    # both QBOUND and KP address wrapping is observable. Query/key gradients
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


def test_auxiliary_query_partial_writes_across_int32_boundary(precision_policy):
    from fla.ops.ark.auxiliary.positive_feature_log_dot import _exp_aux_log_bwd_q_partial_kernel

    # For short sequences each token owns a separate partial. Launch just
    # token zero for every row, including the first row beyond signed int32.
    tokens, width = 32, 256
    boundary = 2**31
    stride = tokens * width
    rows = boundary // stride + 1
    # Reserve the negative offset too. A wrapped write must hit a guard
    # inside our own allocation, never another tensor or unmapped memory.
    # Only tile zero runs. Put the two outputs in adjacent, disjoint tile
    # slots of the same allocation to halve the required guard storage.
    storage = torch.empty(2 * boundary + 2 * width, device="cuda", dtype=torch.float32)
    buffers = storage.unfold(0, 2 * boundary + width, width)
    guard = buffers[:, :width].fill_(-1)
    partial, upper = buffers[:, boundary:]
    for row in (0, rows - 2, rows - 1):
        buffers[:, boundary + row * stride:boundary + row * stride + width].fill_(-1)

    # The auxiliary log-dot VJP receives FP32 materialized logs and scalar
    # cotangents. Equal BF16 preactivations give an exactly uniform softmax.
    raw = torch.zeros((1, 1, 1, 1, width), device="cuda", dtype=torch.bfloat16)
    logs = raw.float()
    q = raw.expand(rows, -1, -1, -1, -1)
    q_log = logs.expand_as(q)
    k_log = logs.expand(rows, tokens, -1, -1, -1)
    dy = torch.ones((), device="cuda", dtype=torch.float32).expand(rows, 1, tokens, 1, 1)
    _exp_aux_log_bwd_q_partial_kernel[(rows, 1)](
        q, *q.stride(), q_log, k_log, dy, partial, upper,
        *q_log.stride(), *k_log.stride(), *dy.stride(), tokens, 1, 1,
        D=width, Q=1, FEATURE_CODE=0, K_GROUPS=1, NT=tokens, BLOCK_T=1, BLOCK_D=width,
        num_warps=8,
    )
    reference = torch.full_like(logs.flatten(), 1 / width)
    baseline = (logs + logs).flatten().softmax(0)
    torch.testing.assert_close(guard, torch.full_like(guard, -1), atol=0, rtol=0)
    for row in (0, rows - 2, rows - 1):
        start = row * stride
        actual = partial[start:start + width]
        precision_policy.assert_close(actual, reference, baseline=baseline, kind="backward")
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        torch.testing.assert_close(upper[start:start + width], torch.zeros_like(actual), atol=0, rtol=0)
