"""Grouped matrix backward uses the selected numerical precision policy."""
import pytest
import torch
from fla.ops.ark.log_state_recurrence.chunk_bwd_kernels import _finalize_value_gradient
from fla.utils import host_cdiv
from tests.ops.test_logstate_prefill_contract import matrix_blend_vjp
from tests.ops.test_ark_matrix_training import test_matrix_prefill_forward_and_gradients_match_oracle as _check_matrix

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

# New numerical tests must use --precision via precision_policy; do not
# hardcode a looser policy or run both policies inside a selected-policy test.
@pytest.mark.parametrize("T,HQ,HS,D,V,mode", [
    (64, 3, 1, 7, 9, "normal"),
    (129, 10, 2, 31, 33, "reset"),
    (256, 20, 4, 128, 128, "normal"),
    (129, 5, 1, 16, 16, "extreme"),
    (129, 5, 1, 16, 16, "constant"),
    (129, 5, 1, 16, 16, "absent"),
    (129, 5, 1, 16, 16, "empty"),
    (193, 8, 1, 31, 33, "normal"),
    # Final gradient assembly crosses chunk/head layouts and reset masks.
    (255, 15, 3, 7, 31, "reset"),
    (257, 15, 3, 31, 33, "extreme"),
    (129, 5, 1, 17, 9, "constant"),
    (65, 5, 1, 7, 9, "empty"),
])
@pytest.mark.parametrize("value_dtype", [torch.bfloat16, torch.float32])
def test_grouped_matrix_gradients(T,HQ,HS,D,V,mode,value_dtype,precision_policy):
    _check_matrix(T,HQ,HS,D,V,mode,precision_policy,value_dtype=value_dtype)


@pytest.mark.parametrize("T,HQ,HS,D", [(65, 9, 3, 33), (63, 4, 2, 128), (64, 4, 2, 128)])
@pytest.mark.parametrize("value_dtype,tall_dtype", [
    (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32),
    (torch.float32, torch.bfloat16), (torch.float32, torch.float32),
])
def test_matrix_gradient_final_stores(T, HQ, HS, D, value_dtype, tall_dtype, precision_policy):
    # Probe the actual backward stores across partial tiles and grouped heads.
    # Keep overflow, subnormal values, and BF16 rounding visible.
    B = 2
    torch.manual_seed(121)
    dv = torch.randn(B, T, HS, D, device="cuda")
    dt = torch.randn(B, T, HQ, D, device="cuda")
    probes = torch.tensor([0., 1.e-38, -1.e-38, 1.e-8, -1., 1.e20], device="cuda")
    dv[..., :6] = probes
    dt[..., :6] = probes
    exponent = torch.tensor([-120, -50, 0, 50, 120, 1], device="cuda", dtype=torch.int32)[:B * HS]
    stored_dv = torch.empty_like(dv, dtype=value_dtype)
    block = 256
    _finalize_value_gradient[(host_cdiv(stored_dv.numel(), block),)](
        dv, None, exponent, stored_dv, stored_dv.numel(), T, HS, D,
        block, num_warps=4,
    )

    # A missing linear branch gives attention weight 1. Equal branch masses
    # give weight 0.5. At weight 1 the FP32 maximum can overflow BF16 storage.
    dt[..., 0] = torch.finfo(dt.dtype).max
    attention_log = torch.zeros_like(dt[..., 0])
    linear_mass = torch.zeros_like(attention_log)
    linear_mass[:, 1::2] = 1.0
    _, attention_grad, _ = matrix_blend_vjp(
        attention_log, torch.zeros_like(attention_log), linear_mass, dt, 1.0,
        need_linear=False, need_log=False,
        value_exponent=torch.zeros_like(exponent),
    )
    stored_attention_grad = attention_grad.to(tall_dtype)
    value_factor = torch.ldexp(torch.ones(B, HS, device="cuda"), exponent.reshape(B, HS))
    attention_weight = (1 + linear_mass).reciprocal()
    for got, source, factor, dtype in (
        (stored_dv, dv, value_factor[:, None, :, None], value_dtype),
        (stored_attention_grad, dt, attention_weight[..., None], tall_dtype),
    ):
        baseline = (source * factor).to(dtype)
        reference = source.double() * factor.double()
        assert got.dtype == dtype
        assert torch.equal(torch.isinf(got), torch.isinf(baseline))
        # Final storage conversion must preserve the original rounding exactly;
        # this supplements, rather than replaces, the selected-policy oracle.
        assert torch.equal(got, baseline)
        finite = torch.isfinite(got)
        precision_policy.assert_close(
            got[finite].double(), reference[finite],
            baseline=baseline[finite].double(), kind="backward",
        )
