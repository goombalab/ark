# -*- coding: utf-8 -*-
# Copyright (c) 2024, Songlin Yang, Yu Zhang

from typing import Optional, Tuple

import torch

from fla.ops.common.fused_recurrent import fused_recurrent, fused_recurrent_fwd


def fused_recurrent_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: Optional[torch.Tensor] = None,
    gv: Optional[torch.Tensor] = None,
    scale: Optional[int] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    reverse: bool = False,
    cu_seqlens: Optional[torch.LongTensor] = None,
    inplace_state: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`. Batch and token strides are
            supported when heads and features form dense rows (strides K, 1);
            other Q layouts retain their contiguous materialization.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        gk (torch.Tensor):
            Forget gates of shape `[B, T, H, K]`.
        gv (torch.Tensor):
            Forget gates of shape `[B, T, H, V]` applied to values.
        scale (Optional[float]):
            Scale factor for the attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, K, V]`. Default: `False`.
        inplace_state (bool):
            Update a contiguous FP32 initial state directly for one-token,
            no-grad fixed-batch inference. Requires output_final_state=True.
            A failed update requires discarding/resetting the cache.
        reverse (Optional[bool]):
            If `True`, process the state passing in reverse order. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gla import fused_recurrent_gla
        # inputs with equal lengths
        >>> B, T, H, K, V = 4, 2048, 4, 512, 512
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = torch.randn(B, T, H, K, device='cuda')
        >>> v = torch.randn(B, T, H, V, device='cuda')
        >>> g = F.logsigmoid(torch.randn(B, T, H, K, device='cuda'))
        >>> h0 = torch.randn(B, H, K, V, device='cuda')
        >>> o, ht = fused_recurrent_gla(
            q, k, v, g,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, g = map(lambda x: rearrange(x, 'b t h d -> 1 (b t) h d'), (q, k, v, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, ht_var = fused_recurrent_gla(
            q, k, v, g,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
        >>> assert o.allclose(o_var.view(o.shape))
    """
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}."
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if inplace_state:
        if torch.is_grad_enabled():
            raise ValueError("inplace_state requires disabled autograd")
        if q.ndim != 4 or k.shape != q.shape or v.ndim != 4 or v.shape[:3] != q.shape[:3]:
            raise ValueError("inplace_state requires matching [B,1,H,D] inputs")
        if q.shape[1] != 1 or cu_seqlens is not None or reverse or not output_final_state:
            raise ValueError("inplace_state supports forward fixed-batch single-token decode with final state")
        expected = (q.shape[0], q.shape[2], q.shape[3], v.shape[3])
        if initial_state is None or initial_state.shape != expected or initial_state.dtype != torch.float32:
            raise ValueError("inplace_state requires an FP32 [B,H,K,V] initial state")
        if not initial_state.is_contiguous() or not initial_state.is_cuda or initial_state.device != q.device:
            raise ValueError("inplace_state requires contiguous state on the input CUDA device")
        for tensor, shape in ((q, q.shape), (k, q.shape), (v, v.shape), (gk, q.shape), (gv, v.shape)):
            if tensor is None:
                continue
            if tensor.shape != shape or tensor.device != q.device or not tensor.is_floating_point():
                raise ValueError("inplace_state inputs must have matching shapes and CUDA devices")
            if torch._C._overlaps(initial_state, tensor):
                raise ValueError("inplace_state must not overlap token inputs")
        with torch.cuda.device(q.device):
            o, final_state = fused_recurrent_fwd(
                q=q if q.stride(-1) == 1 and q.stride(-2) == q.shape[-1] else q.contiguous(), k=k.contiguous(), v=v.contiguous(),
                gk=gk.contiguous() if gk is not None else None,
                gv=gv.contiguous() if gv is not None else None,
                scale=scale, initial_state=initial_state, output_final_state=True,
                inplace_state=True,
            )
        return o.to(q.dtype), final_state
    o, final_state = fused_recurrent(
        q=q,
        k=k,
        v=v,
        g=None,
        gk=gk,
        gv=gv,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        reverse=reverse,
        cu_seqlens=cu_seqlens,
    )
    return o, final_state
