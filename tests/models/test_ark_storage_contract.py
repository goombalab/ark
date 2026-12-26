"""Model-level storage contract, distinct from operator dtype stress tests."""
import pytest
import torch

from benchmarks.ark_storage_contract import check_weights, check_inference_storage
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.ark_cache import StaticArkCache
from tests.models.ark_test_helpers import storage_contract_model as make_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('feature', ['exp', '1+elu'])
def test_fp32_weights_bf16_autocast_optimizer_step(feature):
    torch.manual_seed(127)
    model = make_model(feature).float().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens = torch.randint(0, 128, (2, 64), device='cuda')
    projected = []
    def observe(module, args, output):
        assert torch.is_autocast_enabled('cuda')
        assert module.storage_dtype == torch.float32
        assert output["q_proj"].dtype == torch.bfloat16
        projected.append(True)
    handle = model.model.layers[0].attn.input_proj.register_forward_hook(observe)
    before = model.model.layers[0].attn.o_proj.get_submodule("output").weight.detach().clone()
    try:
        for _ in range(2):
            check_weights(model, training=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                output = model(input_ids=tokens, labels=tokens, use_cache=False)
                loss = output.loss
                if output.aux_loss is not None:
                    loss = loss + output.aux_loss
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            assert gradients and all(g.dtype == torch.float32 and torch.isfinite(g).all() for g in gradients)
            optimizer.step()
            check_weights(model, training=True)
        assert projected
        assert not torch.equal(before, model.model.layers[0].attn.o_proj.get_submodule("output").weight)
    finally:
        handle.remove()


@pytest.mark.parametrize('feature', ['exp', '1+elu'])
@pytest.mark.parametrize("state_dtype", ["bfloat16", "float32"])
@torch.inference_mode()
def test_bf16_weights_kv_and_configured_recurrent_storage(feature, state_dtype):
    model = make_model(feature, state_dtype).bfloat16().eval()
    cache = StaticArkCache(config=model.config, batch_size=2, max_cache_len=80,
                           device=torch.device('cuda'), dtype=torch.bfloat16)
    for length in (64, 1, 1):
        tokens = torch.randint(0, 128, (2, length), device='cuda')
        output = model(input_ids=tokens, past_key_values=cache, use_cache=True)
        assert torch.isfinite(output.logits).all()
        check_inference_storage(model, cache)


def test_storage_checks_reject_wrong_weight_dtype():
    model = torch.nn.Linear(4, 4).cuda()
    with pytest.raises(ValueError, match='expected stored'):
        check_weights(model, training=False)
    model.bfloat16()
    with pytest.raises(ValueError, match='expected stored'):
        check_weights(model, training=True)


@pytest.mark.parametrize('state_dtype', ['bfloat16', 'float32'])
def test_state_dtype_config_roundtrip(state_dtype):
    config = ArkConfig(recurrent_state_dtype=state_dtype)
    restored = ArkConfig.from_dict(config.to_dict())
    assert restored.recurrent_state_dtype == state_dtype
    assert ArkConfig().recurrent_state_dtype == 'float32'
    with pytest.raises(ValueError, match='recurrent_state_dtype'):
        ArkConfig(recurrent_state_dtype='float16')


@pytest.mark.parametrize('inference_mode', [False, True])
def test_bf16_state_rounds_storage_without_changing_working_precision(inference_mode):
    # The FP32 run starts each decode from the SAME stored values. Compare its
    # output before storage rounding and its final state after BF16 rounding.
    with torch.inference_mode(inference_mode), torch.no_grad():
        torch.manual_seed(215)
        model = make_model('1+elu', 'bfloat16').bfloat16().eval()
        config32 = ArkConfig.from_dict(model.config.to_dict(), recurrent_state_dtype='float32')
        caches = [StaticArkCache(config=c, batch_size=1, max_cache_len=80,
                                device=torch.device('cuda'), dtype=torch.bfloat16)
                  for c in (model.config, config32)]
        for length in (64, 1, 1, 1):
            tokens = torch.randint(0, 128, (1, length), device='cuda')
            outputs = [model(input_ids=tokens, past_key_values=c, use_cache=True).logits for c in caches]
            torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
            for layer16, layer32 in zip(caches[0].states, caches[1].states):
                for stored, full in zip(layer16.recurrent_state, layer32.recurrent_state):
                    assert stored.dtype == torch.bfloat16 and full.dtype == torch.float32
                    torch.testing.assert_close(stored, full.bfloat16(), rtol=0, atol=0)
                    full.copy_(stored)
        check_inference_storage(model, caches[0])


@pytest.mark.parametrize('state_dtype', ['bfloat16', 'float32'])
@pytest.mark.parametrize('cuda_graph', [False, True])
@torch.inference_mode()
def test_generation_benchmark_storage_contract(state_dtype, cuda_graph):
    from benchmarks.ark_benchmark_generation import benchmark_decode_throughput
    model = make_model('1+elu', state_dtype).bfloat16().eval()
    result = benchmark_decode_throughput(
        model, batch_size=1, prompt_len=64, max_gen_len=3, device='cuda',
        warmup_steps=1, use_cuda_graph=cuda_graph,
    )
    assert bool(result['graph_enabled']) == cuda_graph
    assert result['throughput_toks_per_s'] > 0


@pytest.mark.parametrize('feature', ['relu', '1+elu', 'exp'])
@pytest.mark.parametrize("checkpoint_reentrant", [None, False, True])
def test_model_training_preserves_storage_and_sgd_updates_across_execution_modes(feature, checkpoint_reentrant, ark_execution, monkeypatch, precision_policy):
    """Changing inputs, two-microbatch accumulation and complete SGD replay."""
    import copy
    torch.manual_seed(921)
    reference = make_model(feature).float().train()
    candidate = copy.deepcopy(reference)
    if checkpoint_reentrant is not None:
        candidate.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": checkpoint_reentrant},
        )
    # Fix only auxiliary-query sampling, so execution modes see the same
    # objective. Inputs and labels still change on every optimizer step.
    original_randint = torch.randint
    def fixed_aux(low, high, size, **kwargs):
        if len(size) == 3 and size[0] == reference.config.num_hidden_layers:
            return torch.arange(size[-1], device=kwargs['device']).remainder(high).expand(size)
        return original_randint(low, high, size, **kwargs)
    monkeypatch.setattr(torch, 'randint', fixed_aux)

    optimizers = [torch.optim.SGD(m.parameters(), lr=1e-2) for m in (reference, candidate)]
    parameters = [tuple(m.parameters()) for m in (reference, candidate)]
    for params in parameters:
        for p in params:
            p.grad = torch.zeros_like(p)
    initial = {name: value.detach().clone() for name, value in candidate.state_dict().items()}

    def forward(model, x, labels, *, amp=True):
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=amp):
            output = model(inputs_embeds=x, labels=labels, use_cache=False)
            loss = output.loss + (output.aux_loss if output.aux_loss is not None else 0)
        return output.logits, loss

    compiled_forward = ark_execution.compile(lambda x, labels: forward(candidate, x, labels))

    def step(model, optimizer, call, x, labels):
        optimizer.zero_grad(set_to_none=False)
        if x.grad is None:
            x.grad = torch.zeros_like(x)
        else:
            x.grad.zero_()
        records = []
        for micro in range(2):
            logits, loss = call(x[micro], labels[micro])
            (loss / 2).backward()
            records.extend((logits.detach().clone(), loss.detach().clone()))
            # Inspect accumulation after each microbatch, not just the sum.
            records.extend(p.grad.detach().clone() for p in model.parameters())
        records.append(x.grad.detach().clone())
        optimizer.step()
        records.extend(p.detach().clone() for p in model.parameters())
        return tuple(records)

    def restore():
        with torch.no_grad():
            for name, value in candidate.state_dict().items():
                value.copy_(initial[name])
            for p in candidate.parameters():
                p.grad.zero_()

    xs = torch.randn(2, 1, 17, 64, device='cuda', requires_grad=True)
    labels = torch.arange(34, device='cuda').reshape(2, 1, 17) % 128
    run = ark_execution.step(
        lambda x, y: step(candidate, optimizers[1], compiled_forward, x, y),
        (xs, labels), restore=restore,
    )
    before = candidate.model.layers[0].attn.o_proj.get_submodule("output").weight.detach().clone()
    for iteration in range(3):
        x = (xs.detach() * (1 + .1 * iteration) + .01 * iteration).requires_grad_()
        y = (labels + iteration * 7) % 128
        # As in the optimizer suite, use FP32 for the forward and independent
        # attention VJPs on the same BF16 activations for the backward.
        from tests.models.ark_backward_reference import install_attention_vjps

        wide = copy.deepcopy(reference)
        with torch.no_grad():
            outputs = [forward(wide, a, b, amp=False) for a, b in zip(x, y)]
        def gradient_step(*, eager):
            model = copy.deepcopy(reference)
            for param in model.parameters():
                param.grad = torch.zeros_like(param)
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
            with monkeypatch.context() as patch:
                install_attention_vjps(patch, eager=eager)
                return list(step(model, optimizer, lambda a, b: forward(model, a, b),
                                 x.detach().clone().requires_grad_(), y))

        targets = gradient_step(eager=False)
        baseline = gradient_step(eager=True) if precision_policy.requires_baseline("backward") else None
        stride = 2 + len(parameters[0])
        for micro, pair in enumerate(outputs):
            targets[micro * stride:micro * stride + 2] = pair
        expected = step(reference, optimizers[0], lambda a, b: forward(reference, a, b), x, y)
        actual = run(x.detach().clone().requires_grad_(), y)
        assert len(actual) == len(expected)
        # Preserve each original cap, including every post-SGD parameter.
        # Compare each microbatch separately using the model-level gradient metric.
        for start in (0, stride):
            for i in (start, start + 1):
                precision_policy.assert_close(actual[i], targets[i], baseline=expected[i], kind="forward")
        for section in (slice(2, stride), slice(stride + 2, 2 * stride + 1)):
            def gradients(records):
                return torch.cat([t.double().flatten() for t in records[section]])
            precision_policy.assert_close(gradients(actual), gradients(targets),
                                          baseline=gradients(baseline) if baseline is not None else None, kind="backward")
        for a, e in zip(actual, expected):
            assert torch.isfinite(a).all()
            torch.testing.assert_close(a, e, rtol=2e-3, atol=2e-3)
        for model in (reference, candidate):
            check_weights(model, training=True)
            assert all(p.grad.dtype == torch.float32 for p in model.parameters())
    assert not torch.equal(before, candidate.model.layers[0].attn.o_proj.get_submodule("output").weight)
