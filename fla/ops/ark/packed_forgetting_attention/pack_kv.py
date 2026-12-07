# -*- coding: utf-8 -*-
"""Pack retained keys and values into causal order.

Allocating and in-place CUDA packing share the integer scan and scatter
below. The allocating op provides autograd, and the in-place op checks
destination aliasing before writing to cache storage.
"""
import math
from typing import Tuple

import torch
from torch.utils._python_dispatch import is_in_torch_dispatch_mode
import triton
import triton.language as tl

from fla.debug_utils import debug_enabled
from fla.utils import host_cdiv, host_next_power_of_2

# Shared CUDA packing and destination checks

@triton.jit(do_not_specialize=["T", "S0", "N"])
def _scan_blocks(x, ranks, totals, T, H: tl.constexpr,
                 S0, S1: tl.constexpr, S2: tl.constexpr,
                 N, BT: tl.constexpr):
    block = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    b, h = bh // H, bh % H
    t = block * BT + tl.arange(0, BT).to(tl.int64)
    item = tl.load(x + b*S0 + t*S1 + h*S2, t < T, other=0).to(tl.int32)
    rank = tl.cumsum(item, 0)
    tl.store(ranks + (b*T+t)*H+h, rank, t < T)
    total = tl.sum(item, 0)
    tl.store(totals + (b*N+block)*H+h, total)


@triton.jit(do_not_specialize=["T", "N"])
def _add_offsets(ranks, totals, T, H: tl.constexpr,
                 N, BT: tl.constexpr):
    block = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    b, h = bh // H, bh % H
    t = block*BT + tl.arange(0, BT).to(tl.int64)
    off = tl.load(totals+(b*N+block-1)*H+h, block > 0, other=0)
    ptr = ranks+(b*T+t)*H+h
    rank = tl.load(ptr, t < T, other=0)
    tl.store(ptr, rank+off, t < T)


def _local_scan(x):
    b,t,h=x.shape
    scan_tokens = min(t, 512)
    bt = 512 if scan_tokens > 256 else host_next_power_of_2(scan_tokens)
    n = host_cdiv(t, bt)
    ranks=torch.empty((b,t,h),device=x.device,dtype=torch.int32)
    totals=torch.empty((b,n,h),device=x.device,dtype=torch.int32)
    _scan_blocks[(n,b*h)](x,ranks,totals,t,h,*x.stride(),n,bt,num_warps=4)
    return ranks,totals,bt


def _inclusive_scan(x):
    ranks,totals,bt=_local_scan(x)
    if totals.shape[1]>1:
        offsets=_inclusive_scan(totals)
        _add_offsets[(totals.shape[1],x.shape[0]*x.shape[2])](
            ranks,offsets,x.shape[1],x.shape[2],totals.shape[1],bt,num_warps=4)
    return ranks


@triton.jit(do_not_specialize=[
    "T", "TK", "CHUNKS", "MS0", "IS0", "LS0", "L0", "J0",
])
def _scatter_packed(K,V,M,R,C,KO,VO,I,NV,
                    T,TK,H:tl.constexpr,
                    D:tl.constexpr,DV:tl.constexpr,CHUNKS,SCAN_BT:tl.constexpr,
                    KS0,KS1:tl.constexpr,KS2:tl.constexpr,KS3:tl.constexpr,
                    VS0,VS1:tl.constexpr,VS2:tl.constexpr,VS3:tl.constexpr,
                    MS0,MS1:tl.constexpr,MS2:tl.constexpr,
                    OS0,OS1:tl.constexpr,OS2:tl.constexpr,OS3:tl.constexpr,
                    WS0,WS1:tl.constexpr,WS2:tl.constexpr,WS3:tl.constexpr,
                    IS0,IS1:tl.constexpr,IS2:tl.constexpr,
                    NS0:tl.constexpr,NS1:tl.constexpr,
                    BT:tl.constexpr,BD:tl.constexpr,BV:tl.constexpr,EMPTY:tl.constexpr,LC=None,LO=None,LA=None,LK=None,QPOS=None,POS=None,HQ:tl.constexpr=0,HL:tl.constexpr=0,LS0=0,LS1:tl.constexpr=0,LS2:tl.constexpr=0,L0=0,L1:tl.constexpr=0,L2:tl.constexpr=0,A0:tl.constexpr=0,A1:tl.constexpr=0,J0=0,J1:tl.constexpr=0,J2:tl.constexpr=0,Q0:tl.constexpr=0,Q1:tl.constexpr=0,P0:tl.constexpr=0,END=None,HC:tl.constexpr=0):
    bh=tl.program_id(1).to(tl.int64);b,h=bh//H,bh%H
    t=tl.program_id(0)*BT+tl.arange(0,BT).to(tl.int64)
    valid=t<T
    selected=tl.load(M+b*MS0+t*MS1+h*MS2,valid,other=0).to(tl.int1)
    if EMPTY:
        # The caller's mathematical absence claim is checked on the device.
        tl.device_assert(~selected, "retained-empty packing received selected tokens")
        total=0
        prefix=tl.full((BT,),0,tl.int32)
        dst=tl.full((BT,),0,tl.int64)
        retained=tl.full((BT,),False,tl.int1)
    else:
        total=tl.load(C+(b*CHUNKS+CHUNKS-1)*H+h)
        local=tl.load(R+(b*T+t)*H+h,valid if END is not None else valid & selected,other=0)
        chunk=t//SCAN_BT
        offset=tl.load(C+(b*CHUNKS+chunk-1)*H+h,(valid if END is not None else valid & selected) & (chunk>0),other=0)
        prefix=local+offset
        dst=(local+offset-1).to(tl.int64)
        retained=valid & selected
    if tl.program_id(0)==0:
        tl.store(NV+b*NS0+h*NS1,total)
    # Retained destinations are [0,total); zero-fill owners are [total,TK).
    # Those sets are disjoint, even across different programs.
    padding=(t>=total)&(t<TK)
    tl.store(I+b*IS0+dst*IS1+h*IS2,t,retained)
    tl.store(I+b*IS0+t*IS1+h*IS2,-1,padding)
    for start_d in range(0,D,BD):
        d=start_d+tl.arange(0,BD).to(tl.int64)
        kv=tl.load(K+b*KS0+t[:,None]*KS1+h*KS2+d[None,:]*KS3,
                   retained[:,None] & (d[None,:]<D),other=0)
        tl.store(KO+b*OS0+dst[:,None]*OS1+h*OS2+d[None,:]*OS3,
                 kv,retained[:,None] & (d[None,:]<D))
        tl.store(KO+b*OS0+t[:,None]*OS1+h*OS2+d[None,:]*OS3,
                 0,padding[:,None] & (d[None,:]<D))
    for start_v in range(0,DV,BV):
        v=start_v+tl.arange(0,BV).to(tl.int64)
        vv=tl.load(V+b*VS0+t[:,None]*VS1+h*VS2+v[None,:]*VS3,
                   retained[:,None] & (v[None,:]<DV),other=0)
        tl.store(VO+b*WS0+dst[:,None]*WS1+h*WS2+v[None,:]*WS3,
                 vv,retained[:,None] & (v[None,:]<DV))
        tl.store(VO+b*WS0+t[:,None]*WS1+h*WS2+v[None,:]*WS3,
                 0,padding[:,None] & (v[None,:]<DV))

    if END is not None:
        for cg in range(HC//H):
            tl.store(END+(b*T+t)*HC+h*(HC//H)+cg,prefix,valid)

    if LC is not None:
        # Each original token owns its retained metadata destination, as for K/V.
        logkey=tl.load(LC+b*LS0+t*LS1+(h*(HL//H))*LS2,retained,other=0.).to(tl.float32)
        tl.store(LK+b*J0+dst*J1+h*J2,logkey,retained)
        tl.store(LK+b*J0+t*J1+h*J2,0.,padding)
        if HQ == 1 and h == 0 and tl.program_id(0) == 0:
            tl.store(QPOS+b*Q0,T-1)
        for g in range(HQ//H):
            qh=h*(HQ//H)+g
            if tl.program_id(0)==0 and HQ != 1:
                tl.store(QPOS+b*Q0+qh*Q1,T-1)
            if HL == HQ:
                logvalue=tl.load(LC+b*LS0+t*LS1+qh*LS2,t<T,other=0.)
                tl.store(LO+b*L0+t*L1+qh*L2,logvalue,t<T)
                if tl.program_id(0)==0:
                    last=tl.load(LC+b*LS0+(T-1)*LS1+qh*LS2)
                    tl.store(LA+b*A0+qh*A1,last)
        if HL == H and HQ != H:
            logvalue=tl.load(LC+b*LS0+t*LS1+h*LS2,t<T,other=0.)
            tl.store(LO+b*L0+t*L1+h*L2,logvalue,t<T)
            if tl.program_id(0)==0:
                last=tl.load(LC+b*LS0+(T-1)*LS1+h*LS2)
                tl.store(LA+b*A0+h*A1,last)
        if (tl.program_id(0)==0)&(h==0):tl.store(POS+b*P0,T)


def pack_retained_kv(K,V,mask,Kc,Vc,key_idx,n_valid,retained_empty=False,metadata=None,causal_counts=None):
    """Pack a hard boolean [B,T,H] mask, writing every output element."""
    b,t,h,d=K.shape;dv=V.shape[-1];tk=key_idx.shape[1]
    if t>2147483647:
        raise ValueError('retained-KV counts must fit int32')
    if causal_counts is not None:
        if causal_counts.shape not in ((b,t,h), (b,t,(metadata[4].shape[1] if metadata is not None and metadata[4].ndim == 2 else h))) or causal_counts.dtype != torch.int32 or causal_counts.device != K.device or not causal_counts.is_contiguous():
            raise ValueError("causal counts must be contiguous int32 [B,T,Hkv] or [B,T,Hq] on the input device")
    if b==0 or h==0:return
    if t==0:
        Kc.zero_();Vc.zero_();key_idx.fill_(-1);n_valid.zero_()
        if metadata is not None:
            _,_,last,logk,qpos,pos=metadata
            last.zero_();logk[:,:tk].zero_();qpos.fill_(-1);pos.zero_()
        return
    if retained_empty:
        ranks=totals=mask  # Unused pointers; no scan scratch is allocated.
        bt=1; chunks=1
    else:
        ranks,totals,bt=_local_scan(mask)
        if totals.shape[1]>1:totals=_inclusive_scan(totals)
        chunks=totals.shape[1]
    # Bind every optional argument explicitly: Dynamo's Triton wrapper must
    # receive the full signature, including defaults unused by this layout.
    meta = dict(LC=None, LO=None, LA=None, LK=None, QPOS=None, POS=None,
                HQ=0, HL=0, LS0=0, LS1=0, LS2=0, L0=0, L1=0, L2=0,
                A0=0, A1=0, J0=0, J1=0, J2=0, Q0=0, Q1=0, P0=0,
                END=causal_counts, HC=0 if causal_counts is None else causal_counts.shape[-1])
    if metadata is not None:
        log,log_out,last,logk,qpos,pos=metadata
        if log.shape[-1] not in (h, (qpos.shape[1] if qpos.ndim == 2 else 1)):
            raise ValueError("decay heads must match KV or query heads")
        meta.update(LC=log,LO=log_out,LA=last,LK=logk,QPOS=qpos,POS=pos,
                  HQ=(qpos.shape[1] if qpos.ndim == 2 else 1),HL=log.shape[-1])
        for names,tensor in [(('LS0','LS1','LS2'),log),(('L0','L1','L2'),log_out),(('A0','A1'),last),(('J0','J1','J2'),logk),(('Q0','Q1'),qpos),(('P0',),pos)]:
            meta.update(zip(names,tensor.stride()))
    _scatter_packed[(host_cdiv(tk, 16), b * h)](
        K,V,mask,ranks,totals,Kc,Vc,key_idx,n_valid,t,tk,h,d,dv,chunks,bt,
        *K.stride(),*V.stride(),*mask.stride(),*Kc.stride(),*Vc.stride(),
        *key_idx.stride(),*n_valid.stride(),16,max(1,min(128,host_next_power_of_2(d))),
        max(1,min(128,host_next_power_of_2(dv))),retained_empty,num_warps=4,debug=debug_enabled(),**meta)


def _overlapping_layout(x):
    # A sufficient non-overlap proof, including slices of larger cache buffers.
    extent = 1
    for stride, size in sorted(zip(x.stride(), x.shape)):
        if size <= 1:
            continue
        if stride < extent:
            return True
        extent += (size - 1) * stride
    return False


def _may_overlap(x, y):
    """Prove disjoint byte ranges even when views share an allocation."""
    if not torch._C._is_alias_of(x, y) or not x.numel() or not y.numel():
        return False
    def bounds(t):
        lo = hi = t.storage_offset()
        for size, stride in zip(t.shape, t.stride()):
            extent = (size - 1) * stride
            lo += min(0, extent)
            hi += max(0, extent)
        return lo * t.element_size(), (hi + 1) * t.element_size()
    xlo, xhi = bounds(x)
    ylo, yhi = bounds(y)
    if xlo >= yhi or ylo >= xhi:
        return False
    # Interleaved views (e.g. even and odd columns) can have overlapping
    # bounding ranges but disjoint byte residues modulo their common stride.
    step = math.gcd(*(stride * tensor.element_size()
                      for tensor in (x, y)
                      for size, stride in zip(tensor.shape, tensor.stride()) if size > 1))
    if step >= max(x.element_size(), y.element_size()):
        delta = (xlo - ylo) % step
        if delta >= y.element_size() and delta + x.element_size() <= step:
            return False
    return True


@torch.library.custom_op("ark::pack_retained_kv_into", mutates_args=("Kc", "Vc", "key_idx", "n_valid"))
def pack_retained_kv_into(
    K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor,
    Kc: torch.Tensor, Vc: torch.Tensor, key_idx: torch.Tensor,
    n_valid: torch.Tensor,
    retained_empty: bool = False,
) -> None:
    """Opaque cache mutation for compile/graph capture; no autograd contract."""
    _pack_retained_kv_into_checked(K, V, mask, Kc, Vc, key_idx, n_valid, retained_empty)


@torch.compiler.disable(reason="Storage-overlap inspection has no traceable PyTorch operator")
def _packing_has_overlap(K, V, mask, Kc, Vc, key_idx, n_valid, *, outputs_only=False):
    outputs = (Kc, Vc, key_idx, n_valid)
    inputs = (K, V, mask)
    aliased = not outputs_only and any(_may_overlap(x, y) for x in inputs for y in outputs)
    aliased |= any(_may_overlap(x, y) for i, x in enumerate(outputs) for y in outputs[i+1:])
    return aliased or any(_overlapping_layout(x) for x in outputs)


def _pack_retained_kv_into_checked(K, V, mask, Kc, Vc, key_idx, n_valid, retained_empty=False):
    """Shared layout/alias checks and packing for eager and opaque dispatch."""
    if _packing_has_overlap(K, V, mask, Kc, Vc, key_idx, n_valid):
        if _packing_has_overlap(K, V, mask, Kc, Vc, key_idx, n_valid, outputs_only=True):
            # Conflicting destinations cannot independently hold all outputs.
            # Preserve their existing behavior; staging only resolves overlap
            # between a source and an otherwise disjoint destination.
            _compress_kv_eager(K, V, mask, Kc, Vc, key_idx, n_valid)
            return
        outputs = (Kc, Vc, key_idx, n_valid)
        staged = tuple(torch.empty_like(x) for x in outputs)
        pack_retained_kv(K, V, mask, *staged, retained_empty)
        for destination, source in zip(outputs, staged):
            destination.copy_(source)
    else:
        pack_retained_kv(K, V, mask, Kc, Vc, key_idx, n_valid, retained_empty)


@pack_retained_kv_into.register_fake
def _pack_retained_kv_into_fake(K, V, mask, Kc, Vc, key_idx, n_valid, retained_empty=False):
    return None


# Allocating CUDA packing

def _launch_fused_pack_kv(
    K: torch.Tensor,
    V: torch.Tensor,
    isexp: torch.Tensor,
    retained_empty: bool = False,
    capacity: int = -1,
    return_causal_counts: bool = False,
) -> tuple[torch.Tensor, ...]:
    # Public layout: (B, T, H, D); output capacity covers the source.
    B, T, H, D = K.shape
    Dv = V.shape[-1]
    assert V.shape[:3] == (B, T, H), \
        f"V must be (B, T, H, Dv)=({B}, {T}, {H}, *), got {tuple(V.shape)}"
    assert isexp.shape == (B, T, H), \
        f"isexp must be (B, T, H)=({B}, {T}, {H}), got {tuple(isexp.shape)}"
    device = K.device
    capacity = T if capacity < 0 else capacity
    if capacity < T:
        raise ValueError("packing capacity must cover the source sequence")

    # The shared packing core writes both retained entries and all padding.
    key_idx = torch.empty((B, capacity, H), device=device, dtype=torch.long)
    Kc = K.new_empty((B, capacity, H, D))
    Vc = V.new_empty((B, capacity, H, Dv))
    n_valid = torch.empty((B, H), device=device, dtype=torch.int32)
    causal_counts = torch.empty((B, T, H), device=device, dtype=torch.int32) if return_causal_counts else None
    pack_retained_kv(K, V, isexp.bool(), Kc, Vc, key_idx, n_valid, retained_empty, causal_counts=causal_counts)
    result = (Kc, Vc, key_idx, n_valid)
    return (*result, causal_counts) if return_causal_counts else result



########################################################
# Backward Triton kernel
########################################################

@triton.jit(do_not_specialize=[
    "T", "TK", "packed_rows", "stride_gkcb", "stride_gvcb", "stride_kib", "stride_gkb",
    "stride_gvb",
])
def _pack_kv_bwd_scatter_kernel(
    grad_kc,
    grad_vc,
    key_idx,
    grad_k,
    grad_v,
    packed_rows,
    T,
    TK,
    REVERSE: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    stride_gkcb,
    stride_gkct: tl.constexpr,
    stride_gkch: tl.constexpr,
    stride_gkcd: tl.constexpr,
    stride_gvcb,
    stride_gvct: tl.constexpr,
    stride_gvch: tl.constexpr,
    stride_gvcd: tl.constexpr,
    stride_kib,
    stride_kit: tl.constexpr,
    stride_kih: tl.constexpr,
    stride_gkb,
    stride_gkt: tl.constexpr,
    stride_gkh: tl.constexpr,
    stride_gkd: tl.constexpr,
    stride_gvb,
    stride_gvt: tl.constexpr,
    stride_gvh: tl.constexpr,
    stride_gvd: tl.constexpr,
    BLOCK: tl.constexpr,
    causal_counts=None,
):
    """Write valid packed K/V gradients directly to their source rows."""

    packed_row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    lane = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    packed_present = packed_row < packed_rows
    h = packed_row % H
    packed_row //= H
    if causal_counts is not None:
        # Counts are inclusive ranks from the same forward pack. A rank
        # increment identifies a retained source row; all other rows own zero.
        source_t = packed_row % T
        b = packed_row // T
        row = (b * T + source_t) * H + h
        count = tl.load(causal_counts + row, packed_present, other=0)
        previous = tl.load(causal_counts + row - H,
                           packed_present & (source_t > 0), other=0)
        valid = packed_present & (count > previous)
        read_t = (count - 1).to(tl.int64)
        write_t = source_t
        write_valid = packed_present
    else:
        packed_t = packed_row % TK
        b = packed_row // TK
        source = tl.load(
            key_idx + b * stride_kib + packed_t * stride_kit + h * stride_kih,
            mask=packed_present,
            other=-1,
        ).to(tl.int64)
        valid = packed_present & (source >= 0) & (source < T)
        read_t = source if REVERSE else packed_t
        write_t = packed_t if REVERSE else source
        write_valid = packed_present if REVERSE else valid

    if grad_kc is not None:
        k_value = tl.load(
            grad_kc
            + b * stride_gkcb
            + read_t * stride_gkct
            + h * stride_gkch
            + lane * stride_gkcd,
            mask=valid & (lane < D),
            other=0.0,
        )
        tl.store(
            grad_k
            + b * stride_gkb
            + write_t * stride_gkt
            + h * stride_gkh
            + lane * stride_gkd,
            k_value,
            mask=write_valid & (lane < D),
        )
    if grad_vc is not None:
        v_value = tl.load(
            grad_vc
            + b * stride_gvcb
            + read_t * stride_gvct
            + h * stride_gvch
            + lane * stride_gvcd,
            mask=valid & (lane < DV),
            other=0.0,
        )
        tl.store(
            grad_v
            + b * stride_gvb
            + write_t * stride_gvt
            + h * stride_gvh
            + lane * stride_gvd,
            v_value,
            mask=write_valid & (lane < DV),
        )


def _launch_fused_unpack_kv(
    grad_kc: torch.Tensor | None,
    grad_vc: torch.Tensor | None,
    key_idx: torch.Tensor,
    T: int,
    transpose: bool = False,
    causal_counts: torch.Tensor | None = None,
) -> Tuple[torch.Tensor | None, torch.Tensor | None]:
    """Unpack requested K/V gradients; absent peers allocate and launch no work."""

    if grad_kc is None and grad_vc is None:
        return None, None
    source = grad_kc if grad_kc is not None else grad_vc
    B, input_time, H = source.shape[:3]
    D = grad_kc.shape[-1] if grad_kc is not None else 0
    Dv = grad_vc.shape[-1] if grad_vc is not None else 0
    Tk = key_idx.shape[1]
    if any(x is not None and x.shape[:3] != (B, input_time, H) for x in (grad_kc, grad_vc)):
        raise ValueError("packed K/V gradients must share [B,Tk,H]")
    if key_idx.shape != (B, Tk, H):
        raise ValueError("key_idx must match packed gradient rows")
    if input_time != (T if transpose else Tk):
        raise ValueError("gradient time dimension does not match the index map")
    if causal_counts is not None:
        if transpose or Tk < T or causal_counts.shape != (B, T, H) or causal_counts.dtype != torch.int32 or not causal_counts.is_contiguous() or causal_counts.device != source.device:
            raise ValueError("causal counts require contiguous int32 [B,T,H] for forward unpacking")
    output_time = Tk if transpose else T
    def allocate(x, width):
        if x is None:
            return None
        new = x.new_empty if transpose or causal_counts is not None else x.new_zeros
        return new((B, output_time, H, width))
    grad_k, grad_v = allocate(grad_kc, D), allocate(grad_vc, Dv)
    stride = lambda x, dim: x.stride(dim) if x is not None else 0
    if Tk == 0 or B == 0 or H == 0 or (D == 0 and Dv == 0):
        return grad_k, grad_v

    block = 64
    tiles = max(host_cdiv(D, block), host_cdiv(Dv, block))
    rows = B * (T if causal_counts is not None else Tk) * H
    _pack_kv_bwd_scatter_kernel[(rows, tiles)](
        grad_kc,
        grad_vc,
        key_idx,
        grad_k,
        grad_v,
        rows,
        causal_counts=causal_counts,
        T=T,
        TK=Tk,
        REVERSE=transpose,
        H=H,
        D=D,
        DV=Dv,
        stride_gkcb=stride(grad_kc, 0),
        stride_gkct=stride(grad_kc, 1),
        stride_gkch=stride(grad_kc, 2),
        stride_gkcd=stride(grad_kc, 3),
        stride_gvcb=stride(grad_vc, 0),
        stride_gvct=stride(grad_vc, 1),
        stride_gvch=stride(grad_vc, 2),
        stride_gvcd=stride(grad_vc, 3),
        stride_kib=key_idx.stride(0),
        stride_kit=key_idx.stride(1),
        stride_kih=key_idx.stride(2),
        stride_gkb=stride(grad_k, 0),
        stride_gkt=stride(grad_k, 1),
        stride_gkh=stride(grad_k, 2),
        stride_gkd=stride(grad_k, 3),
        stride_gvb=stride(grad_v, 0),
        stride_gvt=stride(grad_v, 1),
        stride_gvh=stride(grad_v, 2),
        stride_gvd=stride(grad_v, 3),
        BLOCK=block,
        num_warps=4,
    )
    return grad_k, grad_v


########################################################
# torch.library custom op (opaque to dynamo, autograd via key_idx scatter)
########################################################

@torch.library.custom_op("ark::pack_kv_fwd", mutates_args=())
def _pack_kv_fwd_op(
    k: torch.Tensor,
    v: torch.Tensor,
    isexp: torch.Tensor,
    retained_empty: bool = False,
    capacity: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_fused_pack_kv(k, v, isexp, retained_empty, capacity)


@_pack_kv_fwd_op.register_fake
def _pack_kv_fwd_fake(k, v, isexp, retained_empty=False, capacity=-1):
    B, T, H, D = k.shape
    Dv = v.shape[-1]
    T = T if capacity < 0 else capacity
    Kc = k.new_empty((B, T, H, D))
    Vc = v.new_empty((B, T, H, Dv))
    key_idx = k.new_empty((B, T, H), dtype=torch.long)
    n_valid = k.new_empty((B, H), dtype=torch.int32)
    return Kc, Vc, key_idx, n_valid


@torch.library.custom_op(
    "ark::pack_kv_bwd", mutates_args=(),
    schema="(Tensor? grad_kc, Tensor? grad_vc, Tensor key_idx, SymInt T, bool transpose=False, Tensor? causal_counts=None) -> (Tensor?, Tensor?)",
)
def _pack_kv_bwd_op(
    grad_kc: torch.Tensor | None,
    grad_vc: torch.Tensor | None,
    key_idx: torch.Tensor,
    T: int,
    transpose: bool = False,
    causal_counts: torch.Tensor | None = None,
) -> Tuple[torch.Tensor | None, torch.Tensor | None]:
    return _launch_fused_unpack_kv(grad_kc, grad_vc, key_idx, T, transpose, causal_counts)


@_pack_kv_bwd_op.register_fake
def _pack_kv_bwd_fake(grad_kc, grad_vc, key_idx, T, transpose=False, causal_counts=None):
    output_time = key_idx.shape[1] if transpose else T
    return tuple(
        x.new_empty((x.shape[0], output_time, x.shape[2], x.shape[3])) if x is not None else None
        for x in (grad_kc, grad_vc)
    )


def _pack_kv_setup_context(ctx, inputs, output):
    k, _, _, _, _ = inputs
    key_idx = output[2]
    ctx.save_for_backward(key_idx, output[4] if len(output) == 5 else None)
    ctx.T = k.shape[1]
    ctx.set_materialize_grads(False)


def _pack_kv_backward(ctx, grad_Kc, grad_Vc, grad_key_idx, grad_n_valid, grad_causal_counts=None):
    key_idx, counts = ctx.saved_tensors
    grad_Kc = grad_Kc if ctx.needs_input_grad[0] else None
    grad_Vc = grad_Vc if ctx.needs_input_grad[1] else None
    if grad_Kc is None and grad_Vc is None:
        return None, None, None, None, None
    unpack = (
        torch.ops.ark.pack_kv_bwd
        if torch.is_grad_enabled() or torch.compiler.is_compiling() or is_in_torch_dispatch_mode()
        else _launch_fused_unpack_kv
    )
    grad_K, grad_V = unpack(
        grad_Kc,
        grad_Vc,
        key_idx,
        ctx.T,
        False,
        counts,
    )
    return (
        grad_K,
        grad_V,
        None,
        None,
        None,
    )


torch.library.register_autograd(
    "ark::pack_kv_fwd", _pack_kv_backward, setup_context=_pack_kv_setup_context
)


def _pack_kv_counts_op(
    k: torch.Tensor, v: torch.Tensor, isexp: torch.Tensor,
    retained_empty: bool = False, capacity: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_fused_pack_kv(k, v, isexp, retained_empty, capacity, True)


torch.library.define(
    "ark::pack_kv_counts", torch.library.infer_schema(_pack_kv_counts_op, mutates_args=()),
    tags=(torch.Tag.pt2_compliant_tag,),
)
torch.library.impl("ark::pack_kv_counts", "default", _pack_kv_counts_op)


@torch.library.register_fake("ark::pack_kv_counts")
def _pack_kv_counts_fake(k, v, isexp, retained_empty=False, capacity=-1):
    return (*_pack_kv_fwd_fake(k, v, isexp, retained_empty, capacity),
            k.new_empty(k.shape[:3], dtype=torch.int32))


torch.library.register_autograd(
    "ark::pack_kv_counts", _pack_kv_backward, setup_context=_pack_kv_setup_context
)


def _unpack_setup_context(ctx, inputs, output):
    _, _, index, t, transpose, _ = inputs
    ctx.save_for_backward(index)
    ctx.t, ctx.transpose = t, transpose
    ctx.set_materialize_grads(False)


def _unpack_backward(ctx, grad_k, grad_v):
    if grad_k is None and grad_v is None:
        return None, None, None, None, None, None
    (index,) = ctx.saved_tensors
    grad_k = grad_k if ctx.needs_input_grad[0] else None
    grad_v = grad_v if ctx.needs_input_grad[1] else None
    dk, dv = torch.ops.ark.pack_kv_bwd(grad_k, grad_v, index, ctx.t, not ctx.transpose)
    return dk, dv, None, None, None, None



torch.library.register_autograd("ark::pack_kv_bwd", _unpack_backward, setup_context=_unpack_setup_context)


def fused_pack_kv(
    K: torch.Tensor,
    V: torch.Tensor,
    isexp: torch.Tensor,
    retained_empty: bool = False,
    capacity: int = -1,
    *,
    return_causal_counts: bool = False,
) -> tuple[torch.Tensor, ...]:
    """
    Fused KV pack: bitwise drop-in for ``compress_kv(K, V, isexp, shrink=False)``.

    Args:
        K:      (B, T, H, D)   dense key tensor (CUDA)
        V:      (B, T, H, Dv)  dense value tensor (CUDA)
        isexp:  (B, T, H)      bool-like mask: true = include this timestep
        retained_empty: producer-proven absence; checked by the shared scatter
        capacity: output time dimension >= T, or -1 to use T
        return_causal_counts: append inclusive int32 [B,T,H] routing counts
            for dense queries at source positions; no gradients are needed.

    Returns:
        Kc:       (B, capacity, H, D)   packed keys (padding rows exactly 0)
        Vc:       (B, capacity, H, Dv)  packed values (padding rows exactly 0)
        key_idx:  (B, capacity, H)      int64 source timestep per row, -1 for padding
        n_valid:  (B, H)         int32 count of valid packed rows per head

    Kc/Vc are differentiable w.r.t. K/V; key_idx/n_valid are not.
    """
    assert K.is_cuda and V.is_cuda and isexp.is_cuda, \
        "fused_pack_kv requires CUDA tensors"
    op = torch.ops.ark.pack_kv_counts if return_causal_counts else torch.ops.ark.pack_kv_fwd
    return op(K, V, isexp, retained_empty, capacity)


def _can_fuse_pack(*tensors: torch.Tensor) -> bool:
    """The packing producer is CUDA-only; generic tensor inputs use eager packing."""
    return all(tensor.is_cuda for tensor in tensors)


def compress_kv_into(
    K: torch.Tensor,
    V: torch.Tensor,
    isexp: torch.Tensor,
    Kc: torch.Tensor,
    Vc: torch.Tensor,
    key_idx: torch.Tensor,
    n_valid: torch.Tensor,
    *,
    retained_empty: bool = False,
) -> None:
    """
    In-place KV compression into preallocated buffers.

    Args:
        K:       (B, T, H, D)
        V:       (B, T, H, Dv)
        isexp:   (B, T, H) bool-like mask
        Kc:      (B, Tk, H, D)    output
        Vc:      (B, Tk, H, Dv)   output
        key_idx: (B, Tk, H) long  output
        n_valid: (B, H) int32     output
        retained_empty: a producer-proven empty hard route; the shared CUDA
            scatter checks this claim and omits only the unnecessary scan.
    """
    B, T, H, D = K.shape
    Dv = V.size(-1)
    Tk = key_idx.shape[1]

    if Kc.shape != (B, Tk, H, D):
        raise RuntimeError(f"Kc shape mismatch: got {Kc.shape}, expected {(B, Tk, H, D)}")
    if Vc.shape != (B, Tk, H, Dv):
        raise RuntimeError(f"Vc shape mismatch: got {Vc.shape}, expected {(B, Tk, H, Dv)}")
    if n_valid.shape != (B, H):
        raise RuntimeError(f"n_valid shape mismatch: got {n_valid.shape}, expected {(B, H)}")
    # compile-safe overflow guard: shape-only
    if Tk < T:
        raise RuntimeError(f"compress_kv_into overflow: Tk={Tk}, T={T}")

    m = isexp.bool()
    payloads = (K, V, Kc, Vc)
    if (
        _can_fuse_pack(*payloads, m, key_idx, n_valid)
        and all(x.device == K.device for x in (*payloads, m, key_idx, n_valid))
        and not any(x.is_complex() for x in payloads)
        and key_idx.dtype == torch.int64 and n_valid.dtype in (torch.int32, torch.int64)
        and V.shape[:3] == (B, T, H) and m.shape == (B, T, H)
        and key_idx.shape == (B, Tk, H)
    ):
        if torch.is_grad_enabled() and any(x.requires_grad for x in payloads):
            if _packing_has_overlap(K, V, m, Kc, Vc, key_idx, n_valid, outputs_only=True):
                return _compress_kv_eager(K, V, m, Kc, Vc, key_idx, n_valid)
            # Autograd requires functional outputs. Reuse the same packing
            # core and its registered GPU backward, then bind cache writes
            # through copy_ so destination views and untouched owners retain
            # their existing PyTorch mutation/gradient semantics.
            packed_k, packed_v, packed_idx, counts = fused_pack_kv(
                K, V, m, retained_empty=retained_empty, capacity=Tk
            )
            Kc.copy_(packed_k)
            Vc.copy_(packed_v)
            key_idx.copy_(packed_idx)
            n_valid.copy_(counts)
            return
        if not torch.compiler.is_compiling() and torch.is_inference_mode_enabled():
            _pack_retained_kv_into_checked(K, V, m, Kc, Vc, key_idx, n_valid, retained_empty)
        else:
            pack_retained_kv_into(K, V, m, Kc, Vc, key_idx, n_valid, retained_empty)
        return
    _compress_kv_eager(K, V, m, Kc, Vc, key_idx, n_valid)


def _compress_kv_eager(K, V, mask, Kc=None, Vc=None, key_idx=None, n_valid=None, *, shrink=False):
    """Shared tensor fallback for allocating and in-place packing."""
    batch, time, heads, key_dim = K.shape
    value_dim = V.shape[-1]
    ranks = mask.cumsum(1, dtype=torch.int32)
    counts = ranks[:, -1] if time else ranks.new_zeros((batch, heads))
    allocating = key_idx is None
    if allocating:
        capacity = int(ranks.max().item()) if shrink and time else time
        key_idx = torch.full((batch, capacity, heads), -1, device=K.device, dtype=torch.long)
    else:
        capacity = key_idx.shape[1]
        n_valid.copy_(counts)
        # Preserve the write order for caller-provided destinations that alias.
        key_idx.fill_(-1)
        Kc.zero_()
        Vc.zero_()

    if time and capacity:
        key_idx.scatter_reduce_(
            1,
            (ranks - 1).clamp_min(0).long(),
            torch.arange(time, device=K.device, dtype=key_idx.dtype)
            .view(1, time, 1).expand(batch, time, heads).masked_fill(~mask, -1),
            reduce="amax",
            include_self=True,
        )
        indices = key_idx.clamp_min(0)[..., None]
        keys = K.gather(1, indices.expand(batch, capacity, heads, key_dim)).masked_fill(key_idx[..., None] < 0, 0)
        if not allocating:
            Kc.copy_(keys)
        values = V.gather(1, indices.expand(batch, capacity, heads, value_dim)).masked_fill(key_idx[..., None] < 0, 0)
        if not allocating:
            Vc.copy_(values)
    elif allocating:
        keys = K.new_zeros((batch, capacity, heads, key_dim))
        values = V.new_zeros((batch, capacity, heads, value_dim))

    if allocating:
        return keys, values, key_idx, counts, ranks


def compress_kv(K: torch.Tensor, V: torch.Tensor, isexp: torch.Tensor, shrink: bool = False, *, return_causal_counts: bool = False):
    """
    Pack dense keys/values along time into head-wise contiguous rows (FOX / softmax slots).

    For each head, only timesteps where ``isexp`` is true are kept; they are written in
    causal order into the first ``n_valid[b, h]`` rows. Each output row stores the K/V
    from its source timestep; ``key_idx`` holds that source index in ``[0, T - 1]``, or
    ``-1`` for unused padding rows.

    Args:
        K:      (B, T, H, D)   dense key tensor
        V:      (B, T, H, Dv)  dense value tensor
        isexp:  (B, T, H)      per-position mask: true = include this timestep in the pack
        return_causal_counts: append inclusive int32 [B,T,H] counts for queries
            at the original dense positions (not shifted query positions).
        shrink: if true, allocate ``Tk`` = max packed count over the batch; else ``Tk = T``

    Returns:
        Kc:       (B, Tk, H, D)   packed keys
        Vc:       (B, Tk, H, Dv)  packed values
        key_idx:  (B, Tk, H)      source timestep per row, or ``-1`` if padded
        n_valid:  (B, H)          number of valid packed rows per head
    """
    if (
        shrink is False
        and _can_fuse_pack(K, V, isexp)
    ):
        return fused_pack_kv(K, V, isexp, return_causal_counts=return_causal_counts)

    result = _compress_kv_eager(K, V, isexp.bool(), shrink=shrink)
    return result if return_causal_counts else result[:4]
