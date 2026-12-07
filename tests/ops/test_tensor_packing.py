"""Bitwise contracts for shared padded tensor packing and Linear binders."""
import pytest
import torch
import triton

from fla.modules.linear import PackedProjectionLayout, pack_linear_gradients, pack_linear_weights
from fla.ops.utils import pack as packing

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def assert_bits(actual, expected):
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))


def operands(shape, dtype, strided=False):
    # Include sign-sensitive zero, finite extrema and conversion boundaries.
    width = shape[-1]
    value = torch.randn((*shape[:-1], width * (2 if strided else 1)), device="cuda", dtype=dtype)
    if strided:
        value = value[..., ::2]
    if value.numel():
        value[..., 0] = -0.0
        if width > 1:
            value[..., 1] = torch.finfo(torch.bfloat16).max
        if width > 2:
            value[..., 2] = -torch.finfo(torch.bfloat16).max
        if width > 8:
            value[..., 3] = torch.finfo(torch.bfloat16).tiny / 128
            value[..., 4] = -torch.finfo(torch.bfloat16).tiny / 128
            value[..., 5] = torch.finfo(dtype).max
            value[..., 6] = float("nan")
            value[..., 7] = float("inf")
            value[..., 8] = -float("inf")
    return value


@pytest.mark.parametrize("packing_axis", [0, 1])
@pytest.mark.parametrize("bias_input,bias_output", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("strided", [False, True, None])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_shared_packing_bias_is_independent_of_axis(packing_axis, bias_input, bias_output, strided, dtype):
    widths, pads = (3, 17), (8, 24)
    rows, features, tokens = 6, 19, 3
    inputs = tuple(operands((w, features) if packing_axis == 0 else (2, tokens, w), dtype, strided)
                   for w in widths)
    strides = None if strided is None else tuple((0, *v.stride()) if packing_axis == 0 else v.stride() for v in inputs)
    biases = (operands((widths[0],), dtype), None) if bias_input else None
    shape = (sum(pads), features) if packing_axis == 0 else (rows, sum(pads))
    actual = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    packed_bias = torch.empty(sum(pads), device="cuda", dtype=torch.bfloat16) if bias_output else None
    sizes = [p * features if packing_axis == 0 else rows * p for p in pads]
    packing.pack_tensors_kernel[(sum(triton.cdiv(size, 1024) for size in sizes),)](
        inputs, actual, widths, pads, strides, rows, shape[1], tokens, 1024,
        packing_axis=packing_axis, biases=biases, bias_output=packed_bias,
    )
    expected = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
    expected_bias = torch.zeros(sum(pads), device="cuda", dtype=torch.bfloat16)
    offset = 0
    for i, (value, width, pad) in enumerate(zip(inputs, widths, pads)):
        if packing_axis == 0:
            expected[offset:offset + width].copy_(value)
        else:
            expected[:, offset:offset + width].copy_(value.reshape(rows, width))
        if biases is not None and biases[i] is not None:
            expected_bias[offset:offset + width].copy_(biases[i])
        offset += pad
    assert_bits(actual, expected)
    if packed_bias is not None:
        assert_bits(packed_bias, expected_bias)


@pytest.mark.parametrize("features", [17, 127, 1024])
@pytest.mark.parametrize("bias_mask", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_linear_weight_packing_all_padding_bits(features, bias_mask, dtype):
    widths, pads = (3, 17), (8, 24)
    weights = tuple(operands((w, features), dtype) for w in widths)
    params = list(weights)
    ids = []
    for i, width in enumerate(widths):
        if bias_mask & (1 << i):
            ids.append(len(params))
            params.append(operands((width,), dtype))
        else:
            ids.append(None)
    layout = PackedProjectionLayout(widths, pads, tuple(ids), None, False)
    x = torch.empty(2, 3, features, device="cuda", dtype=dtype)
    actual, bias = pack_linear_weights(tuple(params), layout, x)
    expected = torch.zeros(sum(pads), features, device="cuda", dtype=torch.bfloat16)
    expected_bias = torch.zeros(sum(pads), device="cuda", dtype=torch.bfloat16)
    offset = 0
    for weight, width, pad, index in zip(weights, widths, pads, ids):
        expected[offset:offset + width].copy_(weight)
        if index is not None:
            expected_bias[offset:offset + width].copy_(params[index])
        offset += pad
    assert_bits(actual, expected)
    assert_bits(bias, expected_bias)


@pytest.mark.parametrize("batch,tokens", [(2, 1), (2, 17), (1, 257)])
@pytest.mark.parametrize("striding", ["contiguous", "columns", "tokens", "batch"])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_linear_gradient_packing_missing_and_strided_bits(batch, tokens, striding, missing, dtype):
    widths, pads = (3, 17), (8, 24)
    gradients = []
    for i, width in enumerate(widths):
        if missing and i == 1:
            gradients.append(None)
            continue
        value = operands((batch * (2 if striding == "batch" else 1),
                          tokens * (2 if striding == "tokens" else 1), width),
                         dtype, striding == "columns")
        if striding == "tokens":
            value = value[:, ::2]
        if striding == "batch":
            value = value[::2]
        gradients.append(value)
    shape = (batch, tokens, 19)
    x = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    actual = pack_linear_gradients(tuple(gradients), widths, pads, shape, x)
    expected = torch.zeros(batch * tokens, sum(pads), device="cuda", dtype=torch.bfloat16)
    offset = 0
    for value, width, pad in zip(gradients, widths, pads):
        if value is not None:
            expected[:, offset:offset + width].copy_(value.reshape(-1, width))
        offset += pad
    assert_bits(actual, expected)


def test_gradient_packing_repeated_on_independent_streams():
    widths, pads = (3, 17), (8, 24)
    x = torch.randn(2, 17, 19, device="cuda")
    gradient = torch.randn(2, 17, 34, device="cuda")[..., ::2]
    gradients = (None, gradient)
    expected = torch.zeros(34, sum(pads), device="cuda", dtype=torch.bfloat16)
    expected[:, pads[0]:pads[0] + widths[1]].copy_(gradient.reshape(34, 17))
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    results = []
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                results.append(pack_linear_gradients(gradients, widths, pads, x.shape, x))
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    for actual in results:
        assert_bits(actual, expected)


@pytest.mark.parametrize('packing_axis', [0, 1])
def test_empty_packing_rejects_nonempty_bias_output(packing_axis):
    from triton.compiler.errors import CompileTimeAssertionFailure

    value = torch.empty((3, 0) if packing_axis == 0 else (0, 1, 3), device='cuda')
    output = torch.empty((8, 0) if packing_axis == 0 else (0, 8),
                         device='cuda', dtype=torch.bfloat16)
    bias = torch.ones(3, device='cuda')
    bias_output = torch.full((8,), 77., device='cuda', dtype=torch.bfloat16)
    with pytest.raises(CompileTimeAssertionFailure, match='bias packing requires'):
        packing.pack_tensors_kernel[(0,)](
            (value,), output, (3,), (8,), None, 0,
            0 if packing_axis == 0 else 8, 1, 1024, packing_axis,
            biases=(bias,), bias_output=bias_output,
        )
