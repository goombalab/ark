"""Shared retained-KV scatter and cache-metadata producer, with a GPU VJP."""

import torch
from .pack_kv import _may_overlap, _overlapping_layout, _pack_kv_bwd_op, pack_retained_kv
from .prefill_metadata import _metadata_bwd_op



def _validate_destinations(outputs):
    if any(_overlapping_layout(x) for x in outputs) or any(
        _may_overlap(x, y) for i, x in enumerate(outputs) for y in outputs[i + 1:]
    ):
        raise ValueError("prefill cache destinations must be disjoint")


@torch.library.custom_op("ark::validate_prefill_destinations", mutates_args=())
def _validate_prefill_destinations(outputs: list[torch.Tensor]) -> torch.Tensor:
    _validate_destinations(outputs)
    # A CPU assertion token keeps this host-side validation in compiled graphs.
    return torch.ones((), dtype=torch.bool, device="cpu")


@_validate_prefill_destinations.register_fake
def _validate_prefill_destinations_fake(outputs):
    return torch.empty((), dtype=torch.bool, device="cpu")


@torch.library.custom_op("ark::pack_prefill_cache_into", mutates_args=("outputs",))
def _pack_prefill_cache_into(
    k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, log: torch.Tensor,
    outputs: list[torch.Tensor], retained_empty: bool,
) -> None:
    pack_prefill_cache(
        k, v, mask, log, *outputs[:9], retained_empty=retained_empty,
        causal_counts=outputs[9] if len(outputs) == 10 else None,
    )


@_pack_prefill_cache_into.register_fake
def _pack_prefill_cache_into_fake(k, v, mask, log, outputs, retained_empty):
    return None


class _Pack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v, mask, log, query_heads, empty, count_heads):
        b, t, h, _ = k.shape
        kc = torch.empty_like(k)
        vc = torch.empty_like(v)
        index = torch.empty((b, t, h), device=k.device, dtype=torch.int64)
        counts = torch.empty((b, h), device=k.device, dtype=torch.int32)
        lo = torch.empty_like(log)
        last = torch.empty((b, log.shape[-1]), device=log.device, dtype=log.dtype)
        lk = torch.empty((b, t, h), device=log.device, dtype=torch.float32)
        qp = torch.empty((b,) if query_heads == 0 else (b, query_heads), device=log.device, dtype=torch.int64)
        pos = torch.empty((b,), device=k.device, dtype=torch.int64)
        causal_counts = torch.empty((b,t,count_heads), device=k.device, dtype=torch.int32) if count_heads else None
        pack_retained_kv(
            k, v, mask, kc, vc, index, counts, empty, (log, lo, last, lk, qp, pos), causal_counts
        )
        ctx.save_for_backward(index)
        ctx.t = t
        ctx.hq = log.shape[-1]
        ctx.dtype = log.dtype
        ctx.empty = empty
        ctx.mark_non_differentiable(index, counts, qp, pos, *(() if causal_counts is None else (causal_counts,)))
        ctx.set_materialize_grads(False)
        return kc, vc, index, counts, lo, last, lk, qp, pos, causal_counts

    @staticmethod
    def backward(ctx, gk, gv, gi, gc, gl, ga, glk, gq, gp, ge):
        (index,) = ctx.saved_tensors
        needs_k = ctx.needs_input_grad[0] and gk is not None
        needs_v = ctx.needs_input_grad[1] and gv is not None
        dk = dv = dl = None
        if needs_k or needs_v:
            dk, dv = _pack_kv_bwd_op(
                gk if needs_k else None, gv if needs_v else None, index, ctx.t
            )
        if ctx.needs_input_grad[3] and any(g is not None for g in (gl, ga, glk)):
            dl = _metadata_bwd_op(
                gl, ga, glk, index, ctx.t, ctx.hq, ctx.dtype, ctx.empty, True
            )
        return dk, dv, None, dl, None, None, None


def pack_prefill_cache(
    k,
    v,
    mask,
    log,
    kc,
    vc,
    index,
    counts,
    lo,
    last,
    lk,
    qp,
    pos,
    *,
    retained_empty=False,
    causal_counts=None,
):
    if not k.is_cuda or any(x.device != k.device for x in (v, mask, log, kc, vc, index, counts, lo, last, lk, qp, pos)):
        raise ValueError("Prefill packing requires all tensors on the same CUDA device")
    if torch.compiler.is_compiling() and not torch.is_grad_enabled():
        _pack_prefill_cache_inference(
            k, v, mask, log, kc, vc, index, counts, lo, last, lk, qp, pos,
            retained_empty, causal_counts)
        return
    b, t, h, _ = k.shape
    if (
        v.shape[:3] != (b, t, h)
        or mask.shape != (b, t, h)
        or log.shape[:2] != (b, t)
        or log.shape[-1] % h
    ):
        raise ValueError("incompatible prefill packing shapes")
    capacity = index.shape[1]
    if (capacity < t or kc.shape != (b, capacity, h, k.shape[-1])
            or vc.shape != (b, capacity, h, v.shape[-1])
            or index.shape != (b, capacity, h)
            or counts.shape != (b, h)):
        raise ValueError("prefill cache destinations must cover every packed token")
    outputs = (kc, vc, index, counts, lo, last, lk, qp, pos)
    if causal_counts is not None:
        if (causal_counts.shape not in ((b,t,h), (b,t,qp.shape[1] if qp.ndim == 2 else h))
                or causal_counts.dtype != torch.int32
                or causal_counts.device != k.device
                or not causal_counts.is_contiguous()):
            raise ValueError("causal counts must be contiguous int32 [B,T,Hkv] or [B,T,Hq] on the input device")
        outputs += (causal_counts,)
    inputs = (k, v, mask, log)
    differentiable = torch.is_grad_enabled() and any(
        x.requires_grad for x in (*inputs, *outputs)
    )
    if torch.compiler.is_compiling():
        if not differentiable:
            _pack_prefill_cache_into(k, v, mask, log, list(outputs), retained_empty)
            return
        torch._assert_async(_validate_prefill_destinations(list(outputs)),
                            "prefill cache destinations must be disjoint")
    # Form arena-prefix views inside the compiled runtime boundary, so
    # Inductor cannot mis-rebase nonzero layer offsets into empty slices.
    kc, vc, index = (out[:, :t] for out in (kc, vc, index))
    outputs = (kc, vc, index, *outputs[3:])
    if not torch.compiler.is_compiling():
        _validate_destinations(outputs)
    if differentiable or any(_may_overlap(x, y) for x in inputs for y in outputs):
        packed = _Pack.apply(k, v, mask, log, qp.shape[1] if qp.ndim == 2 else 0, retained_empty, 0 if causal_counts is None else causal_counts.shape[-1])
        for dst, src in zip(outputs, packed):
            if dst.ndim >= 3:
                dst[:, :t].copy_(src)
            else:
                dst.copy_(src)
    else:
        pack_retained_kv(
            k,
            v,
            mask,
            kc,
            vc,
            index,
            counts,
            retained_empty,
            (log, lo, last, lk, qp, pos),
            causal_counts,
        )


@torch.library.custom_op(
    "ark::pack_prefill_cache_inference",
    mutates_args=("kc", "vc", "index", "counts", "lo", "last", "lk", "qp", "pos", "causal_counts"),
)
def _pack_prefill_cache_inference(
    k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, log: torch.Tensor,
    kc: torch.Tensor, vc: torch.Tensor, index: torch.Tensor, counts: torch.Tensor,
    lo: torch.Tensor, last: torch.Tensor, lk: torch.Tensor, qp: torch.Tensor,
    pos: torch.Tensor, retained_empty: bool, causal_counts: torch.Tensor | None,
) -> None:
    # Preserve the same runtime overlap validation/staging as eager execution;
    # storage-alias queries themselves cannot be represented in a Dynamo graph.
    pack_prefill_cache(k, v, mask, log, kc, vc, index, counts, lo, last, lk, qp, pos,
                       retained_empty=retained_empty, causal_counts=causal_counts)


@_pack_prefill_cache_inference.register_fake
def _pack_prefill_cache_inference_fake(
    k, v, mask, log, kc, vc, index, counts, lo, last, lk, qp, pos,
    retained_empty, causal_counts,
):
    return None
