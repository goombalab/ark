"""Contracts of the shared compensated matmul owner."""
import pytest
import torch

from fla.ops.utils.matmul import matmul_fp32_bf16, prepare_fp32_bf16_parts


@pytest.mark.parametrize("shape", [(0, 17, 33), (1, 0, 17), (1, 17, 1), (17, 65, 33), (129, 127, 65)])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("add_existing", [False, True])
def test_precomputed_parts_match_lazy_product_bitwise(shape, strided, add_existing):
    m, k, n = shape
    torch.manual_seed(410)
    left = torch.randn((k, m) if strided else (m, k), device="cuda")
    if strided:
        left = left.t()
    right = torch.randn(n, k, device="cuda", dtype=torch.bfloat16).t()
    existing = torch.randn(m, n, device="cuda") if add_existing else None
    parts = prepare_fp32_bf16_parts(left)
    expected = matmul_fp32_bf16(left, right, existing=existing)
    actual = matmul_fp32_bf16(left, right, parts, existing)
    assert actual.dtype == torch.float32
    assert actual.is_contiguous()
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_reuse_parts_transpose_without_materializing():
    torch.manual_seed(411)
    left = torch.randn(17, 65, device="cuda")
    right = torch.randn(17, 33, device="cuda", dtype=torch.bfloat16)
    parts = prepare_fp32_bf16_parts(left)
    transposed = parts.transpose(1, 2)
    assert transposed.untyped_storage().data_ptr() == parts.untyped_storage().data_ptr()
    actual = matmul_fp32_bf16(left.t(), right, transposed)
    expected = matmul_fp32_bf16(left.t(), right)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_linear_reuses_one_preparation_for_both_products(monkeypatch):
    from fla.modules import linear

    torch.manual_seed(412)
    gradient = torch.randn(2048, 2048, device="cuda")
    x = torch.randn(2048, 33, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(2048, 17, device="cuda", dtype=torch.bfloat16)
    prepare = linear.prepare_fp32_bf16_parts
    multiply = linear.matmul_fp32_bf16
    preparations, products = [], []

    def record_preparation(value):
        parts = prepare(value)
        preparations.append(parts)
        return parts

    def record_product(left, right, parts=None, existing=None):
        products.append(parts)
        return multiply(left, right, parts, existing)

    monkeypatch.setattr(linear, "prepare_fp32_bf16_parts", record_preparation)
    monkeypatch.setattr(linear, "matmul_fp32_bf16", record_product)
    dx, dw = linear._fp32_gradient_products(
        gradient, x, weight, True, True, higher_order=False,
    )
    if torch.cuda.get_device_capability(gradient.device) == (9, 0):
        assert len(preparations) == 1
        assert products[0] is preparations[0]
        assert products[1].untyped_storage().data_ptr() == preparations[0].untyped_storage().data_ptr()
        assert products[1].stride() == preparations[0].transpose(1, 2).stride()
    else:
        assert preparations == []
        assert products == [None, None]
    assert dx.shape == (2048, 17)
    assert dw.shape == (2048, 33)


@pytest.mark.parametrize('invalid', ['inner_dimension', 'left_dtype', 'right_dtype',
                                     'parts_shape', 'parts_dtype', 'existing_shape',
                                     'existing_stride', 'existing_dtype', 'device'])
def test_matmul_rejects_invalid_contract(invalid):
    left = torch.ones(2, 3, device='cuda', dtype=torch.float32)
    right = torch.ones(3, 4, device='cuda', dtype=torch.bfloat16)
    parts = existing = None
    if invalid == 'inner_dimension':
        right = torch.ones(4, 4, device='cuda', dtype=torch.bfloat16)
    elif invalid == 'left_dtype':
        left = left.bfloat16()
    elif invalid == 'right_dtype':
        right = right.float()
    elif invalid == 'parts_shape':
        parts = torch.zeros(4, 2, 3, device='cuda', dtype=torch.bfloat16)
    elif invalid == 'parts_dtype':
        parts = torch.zeros(3, 2, 3, device='cuda', dtype=torch.float32)
    elif invalid == 'existing_shape':
        existing = torch.zeros(3, 4, device='cuda')
    elif invalid == 'existing_stride':
        existing = torch.zeros(4, 2, device='cuda').t()
    elif invalid == 'existing_dtype':
        existing = torch.zeros(2, 4, device='cuda', dtype=torch.bfloat16)
    elif invalid == 'device':
        left = left.cpu()
    with pytest.raises(ValueError, match='matmul_fp32_bf16'):
        matmul_fp32_bf16(left, right, parts, existing)


def test_matmul_accepts_contiguous_batched_existing_output():
    left = torch.ones(6, 3, device='cuda')
    right = torch.ones(3, 4, device='cuda', dtype=torch.bfloat16)
    existing = torch.arange(24, device='cuda', dtype=torch.float32).reshape(2, 3, 4)
    actual = matmul_fp32_bf16(left, right, existing=existing)
    torch.testing.assert_close(actual, existing.reshape(6, 4) + 3, rtol=0, atol=0)
