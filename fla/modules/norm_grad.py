"""Finalize normalization parameter gradients in FP32 with one output cast."""
import torch
import triton
import triton.language as tl


@triton.jit
def _norm_grad_finalize(W, B, DW, DB, R: tl.constexpr, D: tl.constexpr,
                        BR: tl.constexpr, BD: tl.constexpr,
                        HAS_W: tl.constexpr, HAS_B: tl.constexpr):
    group = tl.program_id(1)
    rows = tl.arange(0, BR)
    cols = tl.program_id(0) * BD + tl.arange(0, BD)
    offsets = (group.to(tl.int64) * R + rows[:, None]) * D + cols[None, :]
    valid = (rows[:, None] < R) & (cols[None, :] < D)
    output = group.to(tl.int64) * D + cols
    if HAS_W:
        values = tl.load(W + offsets, valid, other=0).to(tl.float32)
        tl.store(DW + output, tl.sum(values, axis=0), cols < D)
    if HAS_B:
        values = tl.load(B + offsets, valid, other=0).to(tl.float32)
        tl.store(DB + output, tl.sum(values, axis=0), cols < D)


def finalize_norm_grads(dw, db, weight, bias, groups=1):
    """Reduce contiguous [groups * partials, width] buffers, preserving FP32 sums."""
    source = dw if dw is not None else db
    if source is None:
        return None, None
    rows, width = source.shape
    partials = rows // groups
    out_w = torch.empty(weight.shape, device=weight.device, dtype=weight.dtype) if dw is not None else None
    out_b = torch.empty(bias.shape, device=bias.device, dtype=bias.dtype) if db is not None else None
    _norm_grad_finalize[(triton.cdiv(width, 16), groups)](
        dw, db, out_w, out_b, partials, width,
        triton.next_power_of_2(partials), 16, dw is not None, db is not None,
        num_warps=4,
    )
    return out_w, out_b
