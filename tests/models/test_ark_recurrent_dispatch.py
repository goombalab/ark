"""Model dispatch for Ark recurrent prefill and cached decode."""

from __future__ import annotations

import pathlib
import pytest
import torch
import fla.ops.ark.attention as attention_module
from fla.layers.ark import Ark
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkForCausalLM
from fla.models.ark.ark_cache import StaticArkCache


_REPO = pathlib.Path(__file__).resolve().parents[2]


_CONF_2B = _REPO / "configs" / "ark_2B_lora64.json"


def _small_supported_config(n_layers=2, state_dtype=torch.float32):
    """A production stable-cache config (2B shape), shrunk in depth."""
    cfg = ArkConfig.from_json_file(str(_CONF_2B))
    cfg.num_hidden_layers = n_layers
    cfg.recurrent_state_dtype = str(state_dtype).removeprefix("torch.")
    return cfg


class _Spy:
    """Count log-state decoder calls during a run."""
    def __init__(self):
        self.stable = 0
        self._orig_stable = attention_module.fused_decode_step_logstate

    def __enter__(self):
        spy = self

        def wrapped_stable(*a, **k):
            spy.stable += 1
            return spy._orig_stable(*a, **k)

        attention_module.fused_decode_step_logstate = wrapped_stable
        return self

    def __exit__(self, *exc):
        attention_module.fused_decode_step_logstate = self._orig_stable


def _build_and_prefill(cfg, B=1, T=64, gen_steps=2, dev="cuda", dt=torch.bfloat16):
    model = ArkForCausalLM(cfg).to(dev, dt).eval()
    n_layers = sum(1 for m in model.modules() if isinstance(m, Ark))
    torch.manual_seed(0)
    ids = torch.randint(0, cfg.vocab_size, (B, T), device=dev)
    cache = StaticArkCache(cfg, batch_size=B, max_cache_len=T + gen_steps + 8, device=dev, dtype=dt)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, return_dict=True)
    return model, out, n_layers


@pytest.mark.skipif(not torch.cuda.is_available(), reason='decode dispatch test needs CUDA')
def test_supported_config_decode_uses_stable_fused_path(state_dtype):
    cfg = _small_supported_config(n_layers=1, state_dtype=state_dtype)
    B, gen_steps = 1, 2
    with torch.inference_mode():
        model, out, n_layers = _build_and_prefill(cfg, B=B, gen_steps=gen_steps)
        pkv = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        sids = torch.empty((B, 1), device="cuda", dtype=torch.long)
        dec = dict(input_ids=sids, past_key_values=pkv, use_cache=True, return_dict=True)
        with _Spy() as spy:
            for step in range(gen_steps):
                sids.copy_(nxt)
                o = model(**dec)
                lg = o.logits[:, -1]
                assert torch.isfinite(lg).all(), f"decode step {step} not finite"
                nxt = lg.argmax(-1, keepdim=True)
    # Every layer and decode step enters the selected log-state decoder.
    assert spy.stable == n_layers * gen_steps, (
        f"expected {n_layers * gen_steps} stable fused calls "
        f"(every layer x step), got {spy.stable}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Ark log-state prefill requires CUDA')
@pytest.mark.parametrize("feature_map", ("relu", "1+elu", "exp"))
@pytest.mark.parametrize("qk_norm", [False, True])
def test_ark_layer_dispatches_log_state_prefill(
    monkeypatch, feature_map, qk_norm
):
    import fla.layers.ark as ark_layer_module

    storage_dtype = torch.float32
    activation_dtype = torch.bfloat16
    original_log_feature_prefill = (
        attention_module.normalized_ark_log_feature_prefill
    )
    original_forward = attention_module._attention_forward
    observed = {}

    def observe_forward(*args, **kwargs):
        q_log, k_log, v = args[8:11]
        observed["dtypes"] = (q_log.dtype, k_log.dtype, v.dtype)
        observed["strict_positive"] = kwargs["strict_positive"]
        if feature_map == "relu":
            observed["relu_has_zero"] = (
                bool(torch.isneginf(q_log).any()), bool(torch.isneginf(k_log).any()),
            )
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(attention_module, "_attention_forward", observe_forward)

    def observe_log_feature_prefill(q_log, k_log, v, *args, **kwargs):
        observed["dtypes"] = (q_log.dtype, k_log.dtype, v.dtype)
        observed["strict_positive"] = kwargs["strict_positive"]
        if feature_map == "relu":
            observed["relu_has_zero"] = (
                bool(torch.isneginf(q_log).any()),
                bool(torch.isneginf(k_log).any()),
            )
        return original_log_feature_prefill(q_log, k_log, v, *args, **kwargs)


    monkeypatch.setattr(
        attention_module,
        "normalized_ark_log_feature_prefill",
        observe_log_feature_prefill,
    )
    layer = ark_layer_module.Ark(
        hidden_size=32,
        num_heads=2,
        num_kv_heads=1,
        num_state_heads=1,
        head_qk_dim=16,
        head_v_dim=16,
        feature_map=feature_map,
        lora_rank_q=0,
        lora_rank_k=0,
        use_output_gate=False,
        norm_eps=1e-5,
        gate_logit_normalizer=1,
        layer_idx=0,
        router_threshold=0.5,
        router_bias=False,
        decay_type="default",
        qk_norm=qk_norm,
        qk_norm_type="rmsnorm",
        num_aux_queries=8,
        use_nope=False,
    ).cuda().to(storage_dtype)

    generator = torch.Generator().manual_seed(22530)
    hidden = torch.randn((1, 128, 32), generator=generator).to(
        device="cuda", dtype=storage_dtype
    ).requires_grad_()
    with torch.autocast("cuda", dtype=activation_dtype):
        output = layer(hidden, use_cache=False)[0]
    output.float().square().mean().backward()

    assert output.dtype == storage_dtype
    # Autocast prefill stores log-features and values in BF16.
    assert observed["dtypes"] == (activation_dtype,) * 3
    assert observed["strict_positive"] is (feature_map != "relu")
    if feature_map == "relu":
        assert observed["relu_has_zero"] == (True, True)
    assert torch.isfinite(output).all()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    parameter_grads = [
        parameter.grad for parameter in layer.parameters() if parameter.grad is not None
    ]
    assert parameter_grads
    assert all(torch.isfinite(gradient).all() for gradient in parameter_grads)
