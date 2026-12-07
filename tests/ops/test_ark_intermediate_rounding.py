"""BF16 storage must not force rounding of internal FP32 cotangents."""
import pytest
import torch
from fla.modules.layernorm import _grouped_log_feature_grad_kernel as _log_norm_grad


@pytest.mark.parametrize("mode", ["exp", "1+elu", "relu"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_feature_cotangents_cancel_before_storage_cast(mode, dtype, precision_policy):
    y = torch.ones(64, device="cuda", dtype=dtype)
    # The log-feature VJP is 1 + 2**-12; its low bits must survive
    # subtraction of the direct normalized-output cotangent.
    jacobian = 0.5 if mode == "1+elu" else 1.0
    dl = torch.full((64,), (1 + 2**-12) / jacobian, device="cuda")
    dy = -torch.ones_like(y)
    out = torch.empty_like(y)
    _log_norm_grad[(1,)](y, dl, dy, out, y.numel(), mode, 128)
    reference = dl.double() * jacobian + dy.double()
    rounded_baseline = ((dl * jacobian).to(dtype).float() + dy.float()).to(dtype)
    precision_policy.assert_close(out.double(), reference, kind="backward",
                                  baseline=rounded_baseline.double())
    assert torch.count_nonzero(out) == out.numel()


@pytest.mark.parametrize("implementation", ["prefill", "grouped"])
@pytest.mark.parametrize("mode", ["exp", "1+elu"])
def test_normalization_preserves_internal_cotangent(implementation, mode, precision_policy):
    from fla.modules import RMSNorm
    from fla.modules.layernorm import grouped_norms as norms
    from fla.ops.ark.qk_normalization import qk_norm
    torch.manual_seed(42)
    xs = tuple(torch.randn(2, 3, 2, 64, device="cuda", dtype=torch.bfloat16).requires_grad_()
               for _ in range(4))
    modules = tuple(RMSNorm(64).cuda() for _ in xs)
    if implementation == "prefill":
        values = qk_norm(xs, modules, feature_map="log_exp" if mode == "exp" else "log_1plus_elu")
        ys, logs = values[:4], values[4:]
    else:
        ys, logs = norms(xs, modules, log_mode=mode)
    y = ys[0].detach().float()
    jac = torch.where(y >= 0, 1 / (1 + y), 1) if mode == "1+elu" else torch.ones_like(y)
    gl = (1 + 2**-12) / jac
    direct = -torch.ones_like(ys[0])
    actual = torch.autograd.grad((ys[0], logs[0]), (xs[0], modules[0].weight), (direct, gl))
    ox = xs[0].detach().double().requires_grad_()
    ow = modules[0].weight.detach().double().requires_grad_()
    normalized = ox * torch.rsqrt(ox.square().mean(-1, keepdim=True) + modules[0].eps) * ow
    # Forward log features consume the stored normalized values, but their
    # internal cotangents have no BF16 storage requirement.
    oj = torch.where(y.double() >= 0, 1 / (1 + y.double()), 1) if mode == "1+elu" else torch.ones_like(y.double())
    cotangent = direct.double() + gl.double() * oj
    expected = torch.autograd.grad(normalized, (ox, ow), cotangent, retain_graph=True)
    # Compare against the BF16 intermediate-rounding path this regression
    # guards against. Recurrent normalized outputs now stay FP32, so their
    # dtype must not silently turn this baseline into an FP64-oracle VJP.
    rounded = (direct.to(xs[0].dtype) + (gl * jac).to(xs[0].dtype)).double()
    baseline = torch.autograd.grad(normalized, (ox, ow), rounded)
    for a, e, b in zip(actual, expected, baseline):
        precision_policy.assert_close(a.double(), e, kind="backward", baseline=b)
        assert torch.count_nonzero(a) > 0
