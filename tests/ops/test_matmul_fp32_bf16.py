"""Contracts of the projection gradient products."""
import pytest
import torch

from fla.ops.utils.matmul import matmul_fp32_bf16


@pytest.mark.parametrize("shape", [(0, 17, 33), (1, 0, 17), (1, 17, 1), (17, 65, 33), (129, 127, 65)])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("add_existing", [False, True])
def test_projection_layouts_match_bitwise(shape, strided, add_existing):
    m, k, n = shape
    torch.manual_seed(410)
    left = torch.randn((k, m) if strided else (m, k), device="cuda")
    if strided:
        left = left.t()
    right = torch.randn(n, k, device="cuda", dtype=torch.bfloat16).t()
    existing = torch.randn(m, n, device="cuda") if add_existing else None
    expected = matmul_fp32_bf16(left.contiguous(), right.contiguous())
    if existing is not None:
        expected = existing + expected
    actual = matmul_fp32_bf16(left, right, existing=existing)
    assert actual.dtype == torch.float32
    assert actual.is_contiguous()
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_tf32_rounding_on_transposed_gradient():
    # TF32 spacing at one is 2**-10. Include both ties-to-even directions.
    left = torch.tensor([[1., 1. + 2**-11, 1. + 3 * 2**-11, 1. + 2**-10],
                         [2., 2., 2., 2.]], device="cuda")
    right = torch.eye(2, device="cuda", dtype=torch.bfloat16)
    expected = left.clone()
    expected[0, 1] = 1.
    expected[0, 2] = 1. + 2**-9
    assert torch.equal(matmul_fp32_bf16(left.t(), right), expected.t())


def test_linear_uses_tf32_input_and_bf16_weight_products():
    from fla.modules import linear

    torch.manual_seed(412)
    gradient = torch.randn(2048, 2048, device="cuda")
    x = torch.randn(2048, 33, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(2048, 17, device="cuda", dtype=torch.bfloat16)
    dx, dw = linear._fp32_gradient_products(
        gradient, x, weight, True, True, higher_order=False,
    )
    assert torch.equal(dx, matmul_fp32_bf16(gradient, weight))
    assert torch.equal(dw, torch.mm(gradient.bfloat16().t(), x, out_dtype=torch.float32))
    assert dx.shape == (2048, 17)
    assert dw.shape == (2048, 33)


@pytest.mark.parametrize('invalid', ['inner_dimension', 'left_dtype', 'right_dtype',
                                     'left_rank', 'right_rank', 'existing_shape',
                                     'existing_stride', 'existing_dtype', 'device'])
def test_matmul_rejects_invalid_contract(invalid):
    left = torch.ones(2, 3, device='cuda', dtype=torch.float32)
    right = torch.ones(3, 4, device='cuda', dtype=torch.bfloat16)
    existing = None
    if invalid == 'inner_dimension':
        right = torch.ones(4, 4, device='cuda', dtype=torch.bfloat16)
    elif invalid == 'left_dtype':
        left = left.bfloat16()
    elif invalid == 'right_dtype':
        right = right.float()
    elif invalid == 'left_rank':
        left = left.unsqueeze(0)
    elif invalid == 'right_rank':
        right = right.unsqueeze(0)
    elif invalid == 'existing_shape':
        existing = torch.zeros(3, 4, device='cuda')
    elif invalid == 'existing_stride':
        existing = torch.zeros(4, 2, device='cuda').t()
    elif invalid == 'existing_dtype':
        existing = torch.zeros(2, 4, device='cuda', dtype=torch.bfloat16)
    elif invalid == 'device':
        left = left.cpu()
    with pytest.raises(ValueError, match='matmul_fp32_bf16'):
        matmul_fp32_bf16(left, right, existing=existing)


def test_matmul_accepts_contiguous_batched_existing_output():
    left = torch.ones(6, 3, device='cuda')
    right = torch.ones(3, 4, device='cuda', dtype=torch.bfloat16)
    existing = torch.arange(24, device='cuda', dtype=torch.float32).reshape(2, 3, 4)
    actual = matmul_fp32_bf16(left, right, existing=existing)
    torch.testing.assert_close(actual, existing.reshape(6, 4) + 3, rtol=0, atol=0)
