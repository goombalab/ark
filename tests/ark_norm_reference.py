"""Independent eager normalization oracle and native-storage FA baseline."""
import torch
from fla.modules.layernorm import RMSNorm


def norm_reference(inputs, modules, *, fp64=False, log_features=False, fp32_first_two=False):
    def leaf(x):
        return x.detach().to(torch.float64 if fp64 else x.dtype).clone().requires_grad_()
    xs = [leaf(x) for x in inputs]
    ws = [leaf(m.weight) for m in modules]
    bs = [None if m.bias is None else leaf(m.bias) for m in modules]
    ys = []
    for i, (x, w, b, module) in enumerate(zip(xs, ws, bs, modules)):
        work = x.double() if fp64 else x.float()
        # Scaling before squaring keeps the FP32 baseline finite at 1e20.
        if not isinstance(module, RMSNorm):
            # Center around one exact input before reduction: a large constant
            # row must not acquire variance from summing its common offset.
            work = work - work[..., :1].detach()
            work = work - work.mean(-1, keepdim=True)
        scale = work.detach().abs().amax(-1, keepdim=True).clamp_min(1.0)
        z = work / scale
        y = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + (module.eps / scale) / scale)
        y = y * w.to(work.dtype)
        if b is not None:
            y = y + b.to(work.dtype)
        output_dtype = work.dtype if fp64 or (fp32_first_two and i < 2) else x.dtype
        ys.append(y.to(output_dtype))
    if log_features:
        # At zero the derivative is 1. Avoid differentiating clamp_min at its boundary.
        ys += [torch.where(y > 0, torch.log1p(y.clamp_min(0)), y) for y in ys[:2]]
    return tuple(ys), (*xs, *ws, *(b for b in bs if b is not None))
