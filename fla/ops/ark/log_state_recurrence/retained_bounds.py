"""Bounds for omitting numerically inactive retained attention work in decode."""

import torch
import triton
import triton.language as tl

from fla.utils import host_next_power_of_2, is_hopper_device


# These limits bound the MMA score error and keep even a full-head weighted
# value sum finite. The norm floor covers squaring tiny BF16 inputs in FP32.
MAX_HEAD_DIM = 256
MAX_LIVE_SLOTS = 2**20
MAX_VALUE = tl.constexpr(2.**100)
MAX_LOG_DECAY = tl.constexpr(2.**20)
MAX_KEY_NORM = tl.constexpr(2.**17)
MAX_QUERY_NORM = tl.constexpr(2.**16)
NORM_FLOOR = tl.constexpr(2.**-55)

# The certificate adds work to prefill, cache append and each scan partition.
# Reserve it for histories with enough allocated rows to amortize that work.
MIN_RETAINED_SCAN_CAPACITY = 4096


@triton.jit(do_not_specialize=["T"])
def _prefill_bound(K, V, Log, Counts, Partial, T, H: tl.constexpr, K_SIZE: tl.constexpr,
                   V_SIZE: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
                   BLOCK: tl.constexpr, PARTS: tl.constexpr):
    bh = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    batch, head = bh // H, bh % H
    length = tl.load(Counts + bh)
    k_cols = tl.arange(0, BLOCK_K)
    v_cols = tl.arange(0, BLOCK_V)
    maximum = tl.full((), 0., tl.float32)
    for tile in range(part, tl.cdiv(length, BLOCK), PARTS):
        slots = tile * BLOCK + tl.arange(0, BLOCK)
        valid = slots < length
        rows = ((batch * T + slots.to(tl.int64)) * H + head)
        key = tl.load(K + rows[:, None] * K_SIZE + k_cols[None, :],
                      valid[:, None] & (k_cols[None, :] < K_SIZE), 0).to(tl.float32)
        value = tl.load(V + rows[:, None] * V_SIZE + v_cols[None, :],
                        valid[:, None] & (v_cols[None, :] < V_SIZE), 0).to(tl.float32)
        decay = tl.load(Log + rows, valid, 0.)
        previous = tl.load(Log + rows - H, valid & (slots > 0), 0.)
        key_norm = tl.maximum(NORM_FLOOR, 2. * tl.sqrt(tl.sum(key * key, 1)), propagate_nan=tl.PropagateNan.ALL)
        # With at most 2**20 live slots, this value limit keeps every
        # max-shifted FP32 partial sum finite before it is merged.
        finite_values = tl.min((tl.abs(value) <= MAX_VALUE).to(tl.int32), 1) != 0
        safe = (key_norm < MAX_KEY_NORM) & finite_values & (tl.abs(decay) < MAX_LOG_DECAY)
        ordered = (slots == 0) | (decay <= previous)
        bound = tl.where(valid, tl.where(safe & ordered, key_norm, float("inf")), 0.)
        maximum = tl.maximum(maximum, tl.max(bound, 0))
    tl.store(Partial + bh * PARTS + part, maximum)


def prefill_retained_bound(key, value, decay, lengths):
    """Certify the live packed prefix. An infinite bound disables omission."""
    batch, capacity, heads, key_dim = key.shape
    value_dim = value.shape[-1]
    if (
        not key.is_cuda or not is_hopper_device(key.device)
        or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16
        or not all(tensor.is_contiguous() for tensor in (key, value, decay, lengths))
        or not 0 < key_dim <= MAX_HEAD_DIM or not 0 < value_dim <= MAX_HEAD_DIM
        or not MIN_RETAINED_SCAN_CAPACITY <= capacity <= MAX_LIVE_SLOTS
    ):
        return None
    parts = 32
    partial = torch.empty((batch, heads, parts), device=key.device, dtype=torch.float32)
    _prefill_bound[(batch * heads, parts)](
        key, value, decay, lengths, partial, capacity, heads, key_dim, value_dim,
        host_next_power_of_2(key_dim), host_next_power_of_2(value_dim),
        BLOCK=32, PARTS=parts, num_warps=4,
    )
    return partial.amax(dim=-1)
