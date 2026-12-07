"""Check that changing logical sequence length reuses warmed Triton kernels."""

import pytest
import torch
from triton.runtime.jit import JITFunction

from fla.ops.ark.packed_forgetting_attention.pack_kv import compress_kv
from fla.ops.ark.routing import routing_masks_from_logits


@pytest.fixture
def compilation_misses(monkeypatch):
    misses = []
    compile_kernel = JITFunction._do_compile

    def record_miss(kernel, *args, **kwargs):
        if kernel.fn.__module__.startswith("fla."):
            misses.append((kernel.fn.__module__, kernel.fn.__name__))
        return compile_kernel(kernel, *args, **kwargs)

    # Observe the actual in-memory cache misses without serializing compiler
    # metadata. In particular, layouts passed to Gluon are not JSON objects.
    monkeypatch.setattr(JITFunction, "_do_compile", record_miss)
    return misses


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_routing_and_kv_packing_reuse_kernels(compilation_misses):
    misses = compilation_misses
    # Both lengths use two 512-token scan tiles and the same recursive scan.
    for length in (769, 773):
        logits = torch.ones((2, length, 3), device="cuda", dtype=torch.bfloat16)
        logits[:, 1::2].neg_()
        values = torch.ones((2, length, 3, 16), device="cuda", dtype=torch.bfloat16)
        _, retained, _ = routing_masks_from_logits(logits, 0.5, 3, return_scores=False)
        packed_k, packed_v, positions, count, causal_count = compress_kv(
            values, values, retained, return_causal_counts=True,
        )
        expected_count = (length + 1) // 2
        assert torch.all(count == expected_count)
        assert torch.equal(positions[0, :expected_count, 0], torch.arange(0, length, 2, device="cuda"))
        assert torch.equal(causal_count[0, :, 0], torch.arange(2, length + 2, device="cuda") // 2)
        assert torch.equal(packed_k[:, :expected_count], values[:, :expected_count])
        assert torch.equal(packed_v[:, :expected_count], values[:, :expected_count])
        torch.cuda.synchronize()
        if length == 769:
            misses.clear()

    assert not misses, f"new Triton specializations for the same launch settings: {misses}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_projection_gradient_products_reuse_kernels(compilation_misses):
    from fla.ops.utils.matmul import matmul_fp32_bf16, prepare_fp32_bf16_parts

    for length in (320, 321):
        gradient = torch.ones((length, 64), device="cuda", dtype=torch.float32)
        weight = torch.ones((64, 96), device="cuda", dtype=torch.bfloat16)
        operand = torch.ones((length, 96), device="cuda", dtype=torch.bfloat16)
        parts = prepare_fp32_bf16_parts(gradient)
        dx = matmul_fp32_bf16(gradient, weight, parts, token_axis=0)
        dw = matmul_fp32_bf16(gradient.T, operand, parts.transpose(1, 2), token_axis=1)
        assert torch.all(dx == 64)
        assert torch.all(dw == length)
        torch.cuda.synchronize()
        if length == 320:
            compilation_misses.clear()

    assert not compilation_misses, f"new projection-gradient specializations: {compilation_misses}"


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason="Ark log-state prefill requires SM90")
@pytest.mark.parametrize("mode", ["training", "prefill", "cached_prefill", "decode"])
def test_model_kernel_reuse_across_sequence_lengths(compilation_misses, mode):
    from fla.models.ark.ark_cache import StaticArkCache
    from fla.models.ark.modeling_ark import ArkForCausalLM
    from tests.models.ark_test_helpers import _small_config

    config = _small_config("1+elu")
    config.qk_norm = True
    config.use_output_gate = True
    config.fuse_swiglu = True
    config.alignment_weight = 0.01
    config.fuse_norm = True
    config.fuse_cross_entropy = True
    model = ArkForCausalLM(config).cuda().train(mode == "training")
    if mode != "training":
        model.bfloat16()
    misses = compilation_misses
    # Cross a 64-token padding boundary while retaining the launch settings.
    for length in (320, 321):
        tokens = torch.randint(config.vocab_size, (2, length), device="cuda")
        if mode == "training":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(tokens, labels=tokens, use_cache=False)
                loss = result.loss + result.aux_loss
            loss.backward()
            model.zero_grad(set_to_none=True)
        else:
            with torch.inference_mode():
                cache = None
                if mode in ("cached_prefill", "decode"):
                    capacity = 512 if mode == "cached_prefill" else length + 32
                    cache = StaticArkCache(config, 2, capacity, tokens.device, torch.bfloat16)
                result = model(tokens, use_cache=cache is not None, past_key_values=cache)
                if mode == "decode":
                    misses.clear()
                    result = model(tokens[:, :1], use_cache=True, past_key_values=cache)
                assert result.logits.shape[:2] == (2, 1 if mode == "decode" else length)
        torch.cuda.synchronize()
        if length == 320:
            misses.clear()

    # Target shapes share the launch schedule; keep all second-call misses in
    # the diagnostic, including a kernel absent from the baseline cache hook.
    assert not misses, f"new Triton specializations: {sorted(set(misses))}"


def _check_reuse(misses, operation, lengths, kernels):
    operation(lengths[0])
    torch.cuda.synchronize()
    misses.clear()
    operation(lengths[1])
    torch.cuda.synchronize()
    changed = {name for _, name in misses} & set(kernels)
    assert not changed, f"new Triton specializations at {lengths}: {sorted(changed)}"


def _zeros(shape, dtype=torch.float32):
    return torch.zeros(shape, device="cuda", dtype=dtype)


def _dense_positions(batch, length, heads):
    return torch.arange(length, device="cuda")[None, :, None].expand(batch, length, heads).contiguous()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_prefill_odd_feature_width_reuses_kernel(compilation_misses):
    from fla.ops.ark.packed_forgetting_attention.packed_causal import packed_causal_attention

    @torch.inference_mode()
    def run(length):
        q = _zeros((2, length, 4, 33), torch.bfloat16)
        k = _zeros((2, length, 2, 33), torch.bfloat16)
        v = _zeros((2, length, 2, 17), torch.bfloat16)
        packed_causal_attention(q, k, v, key_idx=_dense_positions(2, length, 2))

    _check_reuse(compilation_misses, run, (320, 321), ("_packed_attention_fwd_kernel",))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("lengths", [(64, 65), (1, 2)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_packed_backward_reuses_length_independent_kernels(compilation_misses, lengths, dtype):
    from fla.ops.ark.packed_forgetting_attention.packed_causal import packed_causal_attention

    def run(capacity):
        q = _zeros((2, 320, 4, 128), dtype).requires_grad_()
        k = _zeros((2, capacity, 2, 128), dtype).requires_grad_()
        v = torch.ones_like(k).requires_grad_()
        decay = _zeros((2, 320, 2)).requires_grad_()
        output, log_mass = packed_causal_attention(
            q, k, v, key_idx=_dense_positions(2, capacity, 2), logf_cumsum=decay,
        )
        (output.sum() + log_mass.sum()).backward()
        assert all(torch.isfinite(x.grad).all() for x in (q, k, v, decay))

    kernels = ["_finalize_fused_backward"]
    if lengths == (1, 2):
        kernels += ["_prepare_backward_rows", "_ark_bwd_dq_dk_dv", "_bwd_forget_gate_scatter_atomic"]
    _check_reuse(compilation_misses, run, lengths, kernels)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_lora_gradient_merge_reuses_split_counts(compilation_misses):
    from fla.modules.linear import _lora_up_backward

    def run(length):
        x = _zeros((1, length, 16), torch.bfloat16)
        grad = _zeros((1, length, 64), torch.bfloat16)
        weight = _zeros((64, 16), torch.bfloat16)
        _lora_up_backward(grad, grad, x, x, weight, weight, (False, False, True, True))

    _check_reuse(compilation_misses, run, (4096, 4097), ("_merge_lora_up_gradients_kernel",))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason="These decode schedules require SM90")
@pytest.mark.parametrize("head_major", [False, True])
def test_decode_reuses_capacity_derived_metadata(compilation_misses, head_major):
    from fla.ops.ark.log_state_recurrence.decode import LogArkState, fused_decode_step_logstate

    heads = 2 if head_major else 4

    @torch.inference_mode()
    def run(capacity):
        q = _zeros((2, 1, 2 * heads, 64), torch.bfloat16)
        k = _zeros((2, 1, heads, 64), torch.bfloat16)
        gate = _zeros((2, 1, heads))
        keys = _zeros((2, capacity, heads, 64), torch.bfloat16)
        index = _dense_positions(2, capacity, heads)
        decay = _zeros((2, capacity, heads))
        if head_major:
            index = index.transpose(1, 2).contiguous().transpose(1, 2)
            decay = decay.transpose(1, 2).contiguous().transpose(1, 2)
        position = torch.full((2,), capacity - 1, device="cuda", dtype=torch.int32)
        live = torch.full((2, heads), capacity, device="cuda", dtype=torch.int32)
        initial = LogArkState(
            _zeros((2, heads, 64, 64)),
            torch.full((2, heads, 64), -torch.inf, device="cuda"),
        )
        fused_decode_step_logstate(
            q.float(), k.float(), k, torch.ones_like(gate, dtype=torch.bool), gate,
            q, keys, keys.clone(), index, position, decay, decay.clone(),
            attention_scale=1., linear_scale=1., initial_state=initial, n_valid=live,
        )

    lengths = (320, 321) if head_major else (1023, 1024)
    kernel = "_grouped_retained_scan" if head_major else "_grouped_recurrent_update_readout"
    _check_reuse(compilation_misses, run, lengths, (kernel,))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_strided_gradient_packing_reuses_batch_stride(compilation_misses):
    from fla.modules.linear import pack_linear_gradients

    def run(length):
        grad = torch.ones((2, length + 2, 17), device="cuda")[:, :length]
        packed = pack_linear_gradients((grad,), (17,), (32,), (2, length, 17), grad)
        assert torch.equal(packed[:, :17], grad.reshape(-1, 17).bfloat16())
        assert torch.count_nonzero(packed[:, 17:]) == 0

    _check_reuse(compilation_misses, run, (30, 31), ("pack_tensors_kernel",))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_strided_decay_reuses_shape_and_strides(compilation_misses):
    from fla.ops.utils.decay import scaled_log_sigmoid

    def run(length):
        x = _zeros((2, length, 17))[..., :4].requires_grad_()
        scaled_log_sigmoid(x, 1.).sum().backward()
        assert torch.all(x.grad == 0.5)

    _check_reuse(
        compilation_misses, run, (320, 321),
        ("log_sigmoid_decay_kernel", "log_sigmoid_decay_bwd_kernel"),
    )
