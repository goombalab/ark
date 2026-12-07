"""Shared hard routing for prefill, decode, and auxiliary budgets."""
import math

import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice
from fla.utils import host_cdiv


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%% Routing threshold %%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def logit_threshold(probability: float) -> float:
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("router threshold must be in [0, 1]")
    if probability == 0.0:
        return -math.inf
    if probability == 1.0:
        return math.inf
    return math.log(probability) - math.log1p(-probability)


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%% Routing computation %%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

@triton.jit(do_not_specialize=["N"])
def _routing_masks_from_logits_forward_kernel(
    X,
    S,
    M,
    L,
    N,
    HK: tl.constexpr,
    HS: tl.constexpr,
    TH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, other=0).to(tl.float32)
    if S is not None:
        tl.store(S + i, tl.div_rn(1.0, (1.0 + libdevice.exp(-x))), i < N)
    selected = x > TH
    tl.store(M + i, selected, i < N)
    for g in range(HS // HK):
        tl.store(L + (i // HK) * HS + (i % HK) * (HS // HK) + g, ~selected, i < N)


def _routing_masks_from_logits_forward(logits, threshold, hs, return_scores=True):
    logits = logits.contiguous()
    assert logits.is_contiguous() and hs % logits.shape[-1] == 0
    scores = torch.empty_like(logits, dtype=torch.float32) if return_scores else None
    mask = torch.empty_like(logits, dtype=torch.bool)
    linear = torch.empty(
        (*logits.shape[:-1], hs, 1), device=logits.device, dtype=torch.bool
    )
    if logits.numel():
        _routing_masks_from_logits_forward_kernel[(host_cdiv(logits.numel(), 256),)](
            logits,
            scores,
            mask,
            linear,
            logits.numel(),
            logits.shape[-1],
            hs,
            logit_threshold(threshold),
            256,
            enable_fp_fusion=False,
        )
    return scores, mask, linear


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%% Routing autograd and interface %%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

class _RoutingMasksFromLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, threshold, heads):
        scores, mask, linear = _routing_masks_from_logits_forward(logits, threshold, heads)
        ctx.save_for_backward(scores)
        ctx.mark_non_differentiable(mask, linear)
        return scores, mask, linear

    @staticmethod
    def backward(ctx, ds, dm, dl):
        (scores,) = ctx.saved_tensors
        return (
            None if ds is None else torch.ops.aten.sigmoid_backward(ds, scores),
            None,
            None,
        )


def routing_masks_from_logits(logits, threshold, heads, *, return_scores=True):
    """Return optional sigmoid scores, packed mask, and expanded recurrent mask.

    Masks compare logits directly with the probability threshold in logit space.
    With ``return_scores=False``, the first result is None; no sigmoid is needed.
    """
    if not return_scores:
        return _routing_masks_from_logits_forward(logits, threshold, heads, return_scores=False)
    return _RoutingMasksFromLogits.apply(logits, threshold, heads)


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%% Router statistics %%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

@triton.jit(do_not_specialize=["T"])
def _update_router_stats_kernel(
    Logits, IsSoftmax, Stats, HeadStats, Step, T,
    Heads: tl.constexpr, RowBlock: tl.constexpr, HeadBlock: tl.constexpr,
):
    rows = tl.arange(0, RowBlock)
    heads = tl.arange(0, HeadBlock)
    count = tl.full((RowBlock, HeadBlock), 0, tl.int32)
    prob = tl.full((RowBlock, HeadBlock), 0, tl.float32)
    for start in range(0, T, RowBlock):
        row = rows + start
        valid = (row[:, None] < T) & (heads[None, :] < Heads)
        offsets = row.to(tl.int64)[:, None] * Heads + heads[None, :]
        is_softmax = tl.load(IsSoftmax + offsets, valid, other=True)
        logits = tl.load(Logits + offsets, valid, other=0).to(tl.float32)
        count += tl.where(valid & ~is_softmax, 1, 0)
        prob += tl.where(valid, tl.div_rn(1.0, 1.0 + libdevice.exp(logits)), 0.0)
    head_count = tl.sum(count, 0)
    total = tl.sum(head_count, 0).to(tl.float32)
    total_prob = tl.sum(tl.sum(prob, 0), 0)
    rows_seen = tl.maximum(T, 1).to(tl.float32)
    full_count = rows_seen * Heads
    step = tl.load(Step) + 1
    alpha = tl.div_rn(1.0, step.to(tl.float32))

    head = tl.div_rn(head_count.to(tl.float32), rows_seen)
    previous_head = tl.load(HeadStats + heads, heads < Heads, other=0.0)
    tl.store(HeadStats + heads, previous_head + alpha * (head - previous_head), heads < Heads)
    linear = tl.div_rn(total, full_count)
    previous_linear = tl.load(Stats)
    tl.store(Stats, previous_linear + alpha * (linear - previous_linear))
    probability = tl.div_rn(total_prob, full_count)
    previous_prob = tl.load(Stats + 1)
    tl.store(Stats + 1, previous_prob + alpha * (probability - previous_prob))
    tl.store(Step, step)


class RouterStats(nn.Module):
    def __init__(self, num_kv_heads: int, enabled: bool = True):
        super().__init__()
        self.num_kv_heads = num_kv_heads
        self.enabled = bool(enabled)
        self.register_buffer("stats", torch.zeros(2, dtype=torch.float32), persistent=True)
        self.register_buffer(
            "head_linear_frac",
            torch.zeros(num_kv_heads, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer("step", torch.zeros(1, dtype=torch.long), persistent=True)

    @torch.no_grad()
    def _update_running_average(self, buf: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        value = value.detach().to(dtype=buf.dtype)
        self.step.add_(1)
        alpha = torch.reciprocal(self.step.to(dtype=buf.dtype))
        buf.lerp_(value, alpha)
        return alpha


    @torch.no_grad()
    def update_from_logits(self, logits, is_softmax):
        if not self.enabled:
            return
        if (logits.is_cuda and is_softmax.device == self.stats.device == logits.device
                and self.stats.dtype == self.head_linear_frac.dtype == torch.float32
                and logits.shape == is_softmax.shape and logits.shape[-1] == self.num_kv_heads
                and logits.is_contiguous() and is_softmax.is_contiguous()):
            _update_router_stats_kernel[(1,)](
                logits, is_softmax, self.stats, self.head_linear_frac, self.step,
                logits.numel() // self.num_kv_heads,
                self.num_kv_heads, 256, triton.next_power_of_2(self.num_kv_heads),
                num_warps=4, enable_fp_fusion=False,
            )
            return
        linear = (~is_softmax).float()
        if linear.numel():
            values = torch.stack((linear.mean(), torch.sigmoid(-logits.float()).mean()))
            per_head = linear.mean(dim=(0, 1))
        else:
            values = self.stats.new_zeros(2)
            per_head = self.head_linear_frac.new_zeros(self.num_kv_heads)
        alpha = self._update_running_average(self.stats, values)
        self.head_linear_frac.lerp_(
            per_head.to(dtype=self.head_linear_frac.dtype),
            alpha.to(dtype=self.head_linear_frac.dtype),
        )

    @torch.no_grad()
    def reset(self) -> None:
        self.stats.zero_()
        self.head_linear_frac.zero_()
        self.step.zero_()

    @torch.no_grad()
    def get_stats(self, all_reduce: bool = True) -> dict[str, torch.Tensor]:
        if not self.enabled:
            return {}
        out = self.stats.clone()
        if all_reduce and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            torch.distributed.all_reduce(out, op=torch.distributed.ReduceOp.SUM)
            out.div_(float(world_size))
        return {
            "router/fraction_linear": out[0],
            "router/mean_probability": out[1],
        }

    @torch.no_grad()
    def get_head_compression_stats(self, all_reduce: bool = True) -> dict[str, torch.Tensor]:
        if not self.enabled:
            return {}
        out = self.head_linear_frac.clone()
        if all_reduce and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            torch.distributed.all_reduce(out, op=torch.distributed.ReduceOp.SUM)
            out.div_(float(world_size))
        head_blend_ratio = 2.0 * torch.minimum(out, 1.0 - out)
        return {
            "router/head_fraction_linear": out,
            "router/avg_blend_ratio": head_blend_ratio.mean(),
            "router/max_blend_ratio": head_blend_ratio.max(),
        }
