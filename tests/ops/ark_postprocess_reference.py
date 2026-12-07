"""Frozen main (6b34f48a4) postprocessing arithmetic for numerical regressions.

These independent kernels preserve the pre-refactor comparison, including its
rounding; production dispatch and implementation live under fla.ops.utils.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from fla.ops.ark.routing import logit_threshold

@triton.jit
def decode_decay_routing_kernel(
    F,
    R,
    G,
    SM,
    LIN,
    B: tl.constexpr,
    HS: tl.constexpr,
    HK: tl.constexpr,
    FS: tl.constexpr,
    RS: tl.constexpr,
    DIV: tl.constexpr,
    THRESH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    f = tl.load(F + (i // HS) * FS[0] + (i % HS) * FS[1], i < B * HS, other=0).to(tl.float32)
    g = (tl.minimum(f, 0.0) - libdevice.log1p(libdevice.exp(-tl.abs(f)))) / DIV
    tl.store(G + i, g, i < B * HS)
    r = tl.load(R + (i // HK) * RS[0] + (i % HK) * RS[1], i < B * HK, other=0).to(tl.float32)
    tl.store(SM + i, r > THRESH, i < B * HK)
    ri = (i // HS) * HK + (i % HS) // (HS // HK)
    raw = tl.load(R + (ri // HK) * RS[0] + (ri % HK) * RS[1], i < B * HS, other=0).to(tl.float32)
    tl.store(LIN + i, ~(raw > THRESH), i < B * HS)


def decode_decay_routing(
    raw: torch.Tensor,
    router: torch.Tensor,
    div: float,
    threshold: float,
    hs: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b = raw.shape[0]
    hk = router.shape[-1]
    gate = torch.empty(raw.shape, device=raw.device, dtype=torch.float32)
    sm = torch.empty(router.shape, device=router.device, dtype=torch.bool)
    linear = torch.empty((b, 1, hs, 1), device=router.device, dtype=torch.bool)
    if b == 0:
        return gate, sm, linear
    f = raw[:, 0]
    r = router[:, 0]
    decode_decay_routing_kernel[(triton.cdiv(b * max(hs, hk), 128),)](
        f, r, gate, sm, linear, b, hs, hk, f.stride(), r.stride(), div, logit_threshold(threshold), 128
    )
    return gate, sm, linear

