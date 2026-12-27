# -*- coding: utf-8 -*-
"""Ark attention materialization, dense references, and model output contracts."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

import fla.ops.ark.attention as attention_module
import fla.ops.ark.materialize as materialization_module
from fla.ops.ark.materialize import materialize_mixture_attention
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkModel
from fla.models.ark.ark_cache import StaticArkCache
from tests.models.ark_test_helpers import attention_config as _tiny_config


def _expand_heads(x: torch.Tensor, target_heads: int) -> torch.Tensor:
    """Independent GQA expansion; do not reuse the production helper."""
    assert target_heads % x.shape[2] == 0
    return x.repeat_interleave(target_heads // x.shape[2], dim=2)


def _case(
    *,
    batch: int = 1,
    length: int = 5,
    h_q: int = 4,
    h_kv: int = 2,
    d_qk: int = 3,
    d_lin: int = 5,
    requires_grad: bool = False,
):
    torch.manual_seed(1234)
    decay_steps = -(0.02 + 0.18 * torch.rand(batch, length, h_kv))
    route = torch.rand(batch, length, h_kv) > 0.5
    route[:, 0] = True
    if length > 1:
        route[:, 1] = False

    case = {
        "q": torch.randn(batch, length, h_q, d_qk),
        "k": torch.randn(batch, length, h_kv, d_qk),
        "q_lin": torch.rand(batch, length, h_q, d_lin) + 0.25,
        "k_lin": torch.rand(batch, length, h_kv, d_lin) + 0.25,
        "logf_cumsum": _expand_heads(decay_steps, h_q).cumsum(dim=1),
        "is_softmax": route,
        "scale": d_qk**-0.5,
    }
    if requires_grad:
        for value in case.values():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                value.requires_grad_()
    return case


def _raw_weights(
    *,
    use_nope: bool = False,
    **case,
):
    """Independent unnormalized linear and soft weights, shaped [B,Hq,Q,K]."""
    q, k = case["q"], case["k"]
    q_lin, k_lin = case["q_lin"], case["k_lin"]
    batch, length, h_q, _ = q.shape

    k_q = _expand_heads(k, h_q)
    k_lin_q = _expand_heads(k_lin, h_q)
    route = _expand_heads(case["is_softmax"], h_q).permute(0, 2, 1)
    route = route[:, :, None, :].bool()
    decay = case["logf_cumsum"].permute(0, 2, 1)

    mask = torch.ones(length, length, dtype=torch.bool, device=q.device).tril()
    mask = mask.view(1, 1, length, length)

    linear = torch.einsum(
        "bqhd,bkhd->bhqk", q_lin, k_lin_q
    ) * float(case["scale"])
    linear *= torch.exp(decay[:, :, :, None] - decay[:, :, None, :])
    linear = torch.where(mask & ~route, linear, 0.0)

    soft_logits = torch.einsum(
        "bqhd,bkhd->bhqk", q, k_q
    ) * float(case["scale"])
    if not use_nope:
        soft_logits += decay[:, :, :, None] - decay[:, :, None, :]
    soft = torch.where(mask & route, torch.exp(soft_logits), 0.0)
    assert linear.shape == soft.shape == (batch, h_q, length, length)
    return linear, soft


def _safe_log_mass(mass: torch.Tensor) -> torch.Tensor:
    value = mass.clamp_min(torch.finfo(torch.float32).tiny).log()
    return value.masked_fill(mass == 0, -torch.inf)


def _reference(
    case,
    *,
    use_nope: bool = False,
):
    linear, soft = _raw_weights(
        use_nope=use_nope,
        **case,
    )
    soft_mass = soft.sum(dim=-1, keepdim=True)
    log_norm_soft = (
        _safe_log_mass(soft_mass)
        .squeeze(-1)
        .permute(0, 2, 1)
        .contiguous()
    )

    numerator = linear + soft
    mass = numerator.sum(dim=-1, keepdim=True)
    safe_mass = torch.where(mass > 0, mass, torch.ones_like(mass))
    expected = torch.where(mass > 0, numerator / safe_mass, 0.0)
    return expected, log_norm_soft


def _materialize(
    case,
    *,
    log_norm_soft,
    use_nope: bool = False,
):
    return materialize_mixture_attention(
        case["q"],
        case["k"],
        case["q_lin"],
        case["k_lin"],
        case["logf_cumsum"],
        case["is_softmax"],
        log_norm_soft,
        scale=case["scale"],
        use_nope=use_nope,
    )


def _wide(case):
    return {k: v.detach().double().requires_grad_(v.requires_grad)
            if isinstance(v, torch.Tensor) and v.is_floating_point() else v
            for k, v in case.items()}


def _evaluate(case, *, use_nope: bool = False):
    expected, log_norm_soft = _reference(case, use_nope=use_nope)
    got = _materialize(
        case,
        log_norm_soft=log_norm_soft,
        use_nope=use_nope,
    )
    return got, expected


@pytest.mark.parametrize("nope", [False, True], ids=["forgetting", "nope"])
def test_mixed_gqa_matches_oracle_and_reconstructs_values(precision_policy, nope: bool):
    case = _case()
    got, expected = _evaluate(case, use_nope=nope)
    wide = _wide(case)
    oracle, _ = _reference(wide, use_nope=nope)
    precision_policy.assert_close(got.double(), oracle, baseline=expected, kind="forward")
    torch.testing.assert_close(got, expected, atol=2e-6, rtol=2e-6)

    torch.manual_seed(99)
    value = _expand_heads(torch.randn(1, 5, 2, 7), target_heads=4).float()
    precision_policy.assert_close(
        (got @ value.transpose(1, 2)).double(), oracle @ value.transpose(1, 2).double(),
        baseline=expected @ value.transpose(1, 2), kind="forward",
    )
    torch.testing.assert_close(
        torch.einsum("bhqk,bkhd->bhqd", got, value),
        torch.einsum("bhqk,bkhd->bhqd", expected, value),
        atol=3e-6,
        rtol=3e-6,
    )
    upper = (
        torch.ones(5, 5, dtype=torch.bool)
        .triu(diagonal=1)
        .view(1, 1, 5, 5)
    )
    assert torch.count_nonzero(got.masked_select(upper)) == 0
    torch.testing.assert_close(got.sum(dim=-1), torch.ones_like(got[..., 0]))
    assert torch.all(got >= 0)


@pytest.mark.parametrize("route", [False, True], ids=["linear", "soft"])
def test_single_branch_matches_oracle(precision_policy, route: bool):
    case = _case()
    case["is_softmax"] = torch.full_like(case["is_softmax"], route)
    got, expected = _evaluate(case)
    wide = _wide(case)
    oracle, _ = _reference(wide)
    precision_policy.assert_close(got.double(), oracle, baseline=expected, kind="forward")
    torch.testing.assert_close(got, expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(got.sum(dim=-1), torch.ones_like(got[..., 0]))


def _degenerate_linear_case(q_value: float, k_values) -> dict:
    case = _case(length=3, h_q=1, h_kv=1, d_qk=1, d_lin=1)
    case.update(
        q=torch.zeros(1, 3, 1, 1),
        k=torch.zeros(1, 3, 1, 1),
        logf_cumsum=torch.zeros(1, 3, 1),
        is_softmax=torch.zeros(1, 3, 1, dtype=torch.bool),
        scale=1.0,
    )
    case["q_lin"] = torch.full((1, 3, 1, 1), q_value)
    case["k_lin"] = torch.as_tensor(k_values).reshape(1, 3, 1, 1)
    return case


def test_tiny_positive_linear_mass_is_fully_normalized(precision_policy):
    case = _degenerate_linear_case(1e-4, [1e-4, 1e-4, 1e-4])
    got, expected = _evaluate(case)
    wide = _wide(case)
    oracle, _ = _reference(wide)
    precision_policy.assert_close(got.double(), oracle, baseline=expected, kind="forward")
    torch.testing.assert_close(got, expected, atol=1e-12, rtol=1e-6)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got.sum(dim=-1), torch.ones_like(got[..., 0]))


def test_negative_linear_mass_is_rejected():
    case = _degenerate_linear_case(1.0, [1.0, -2.0, 0.25])
    with pytest.raises(RuntimeError, match="denom_lin >= 0"):
        _evaluate(case)


def test_zero_mass_rows_are_zero_extended():
    case = _degenerate_linear_case(0.0, [0.0, 0.0, 0.0])
    inputs = tuple(case[name].requires_grad_() for name in
                   ("q", "k", "q_lin", "k_lin", "logf_cumsum"))
    log_norm_soft = torch.full(case["q"].shape[:3], -torch.inf, requires_grad=True)
    expected, _ = _reference(case)
    got = _materialize(case, log_norm_soft=log_norm_soft)
    torch.testing.assert_close(got, torch.zeros_like(got), rtol=0, atol=0)
    torch.testing.assert_close(expected, torch.zeros_like(expected), rtol=0, atol=0)
    for gradient in torch.autograd.grad(got.sum(), (*inputs, log_norm_soft)):
        torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)


@pytest.mark.parametrize("routing", ["mixed", "no_soft"])
def test_gradients_match_dense_oracle(precision_policy, routing: str):
    case = _case(requires_grad=True)
    if routing == "no_soft":
        case["is_softmax"] = torch.zeros_like(case["is_softmax"])
    got, expected = _evaluate(case)
    wide = _wide(case)
    oracle, _ = _reference(wide)
    precision_policy.assert_close(got.double(), oracle, baseline=expected, kind="forward")
    torch.testing.assert_close(got, expected, atol=2e-6, rtol=2e-6)

    probe = torch.linspace(-0.7, 1.1, got.numel()).reshape_as(got)
    names = ("q", "k", "q_lin", "k_lin", "logf_cumsum")
    inputs = tuple(case[name] for name in names)
    got_grads = torch.autograd.grad(
        (got * probe).sum(),
        inputs,
        retain_graph=True,
    )
    expected_grads = torch.autograd.grad((expected * probe).sum(), inputs)
    wide_grads = torch.autograd.grad(oracle, tuple(wide[name] for name in names), probe.double())
    for got_grad, expected_grad, target in zip(got_grads, expected_grads, wide_grads):
        precision_policy.assert_close(got_grad.double(), target, baseline=expected_grad, kind="backward")
        assert torch.isfinite(got_grad).all()
        torch.testing.assert_close(
            got_grad,
            expected_grad,
            atol=3e-5,
            rtol=3e-4,
        )
    assert torch.count_nonzero(got_grads[2]) > 0
    assert torch.count_nonzero(got_grads[3]) > 0

@pytest.mark.usefixtures("ark_cuda_defaults")
def test_layer_forward_materializes_requested_attention(monkeypatch, precision_policy):
    layer = ArkModel(_tiny_config()).layers[0].attn.eval()
    with torch.no_grad():
        layer.input_proj.router_proj.weight.zero_()

    def fake_attention(*, Q, V, **kwargs):
        q, v = Q, V
        shape = (*q.shape[:3], v.shape[-1])
        mean = torch.zeros(shape, device=q.device, dtype=q.dtype)
        log_mass = torch.full(q.shape[:3], -torch.inf, device=q.device)
        return mean, log_mass

    def fake_prefill(*, v, **kwargs):
        return torch.zeros(
            v.shape[0],
            v.shape[1],
            layer.num_heads,
            v.shape[-1],
            device=v.device,
            dtype=v.dtype,
        )

    def fake_decay_prefix(logits, normalizer, **kwargs):
        decay = attention_module.log_decay(logits, normalizer, **kwargs)
        return decay, decay.cumsum(dim=1)

    materialize = Mock(wraps=materialize_mixture_attention)
    monkeypatch.setattr(attention_module.pc, "packed_causal_attention", fake_attention)
    monkeypatch.setattr(
        attention_module,
        "normalized_ark_log_feature_prefill",
        fake_prefill,
    )
    monkeypatch.setattr(
        attention_module,
        "materialize_mixture_attention",
        materialize,
    )
    monkeypatch.setattr(
        attention_module,
        "log_decay_prefix",
        fake_decay_prefix,
    )
    monkeypatch.setattr(layer, "use_output_norm", False)
    monkeypatch.setattr(layer, "use_output_gate", False)

    _, attention, _, _ = layer(
        torch.zeros(1, 3, layer.hidden_size),
        output_attentions=True,
        use_cache=False,
    )

    materialize.assert_called_once()
    assert attention.shape == (1, layer.num_heads, 3, 3)
    precision_policy.assert_close(attention.sum(-1), torch.ones_like(attention[..., 0]), kind="state")
    torch.testing.assert_close(
        attention.sum(dim=-1),
        torch.ones_like(attention[..., 0]),
    )


@pytest.mark.usefixtures("ark_cuda_defaults")
def test_max_elements_guard_precedes_quadratic_math(monkeypatch):
    layer = ArkModel(_tiny_config()).layers[0].attn
    hidden = torch.zeros(1, 5, 8)
    monkeypatch.setattr(
        materialization_module,
        "_grouped_query_key_matmul",
        Mock(side_effect=AssertionError("quadratic math ran before the size guard")),
    )
    with pytest.raises(ValueError, match="attention matrix is too large"):
        layer(
            hidden,
            output_attentions=True,
            attention_max_elements=49,
        )


def test_model_output_attentions_contract_and_cache_policy(monkeypatch):
    config = _tiny_config()
    model = ArkModel(config).eval()
    input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])

    def layer_forward(hidden_states, **kwargs):
        batch, length = hidden_states.shape[:2]
        attention = torch.eye(length).view(1, 1, length, length)
        attention = attention.expand(batch, config.num_heads, length, length)
        from fla.models.ark.modeling_ark import ArkBlockOutput
        return ArkBlockOutput(hidden_states, attention, kwargs["past_key_values"], None, None, None)

    forward = Mock(side_effect=layer_forward)
    monkeypatch.setattr(model.layers[0], "forward", forward)
    result = model(
        input_ids=input_ids,
        output_attentions=True,
        use_cache=True,
        return_dict=True,
        attention_max_elements=123,
    )

    assert result.past_key_values is None
    assert result.attentions[0].shape == (2, 2, 3, 3)
    call = forward.call_args.kwargs
    assert call["use_cache"] is False
    assert call["output_attentions"] is True
    assert call["attention_max_elements"] == 123


def test_model_output_attentions_rejects_an_existing_cache():
    config = _tiny_config()
    model = ArkModel(config).eval()
    cache = StaticArkCache(config, 1, 8, torch.device("cpu"), torch.float32)

    with pytest.raises(ValueError, match="does not accept `past_key_values`"):
        model(
            input_ids=torch.tensor([[1, 2]]),
            past_key_values=cache,
            output_attentions=True,
            use_cache=True,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_model_materializes_attention_end_to_end_cuda(precision_policy):
    config = ArkConfig(
        hidden_size=32,
        hidden_ratio=2,
        num_hidden_layers=1,
        num_heads=2,
        num_kv_heads=1,
        num_state_heads=1,
        head_qk_dim=16,
        head_v_dim=16,
        feature_map="exp",
        use_output_gate=False,
        fuse_norm=False,
        fuse_swiglu=False,
        vocab_size=32,
        use_cache=True,
    )
    model = ArkModel(config).cuda().to(torch.bfloat16).eval()
    input_ids = torch.arange(8, device="cuda").view(1, 8)

    with torch.inference_mode():
        reference = model(
            input_ids=input_ids,
            output_attentions=False,
            use_cache=False,
            return_dict=True,
        )
        result = model(
            input_ids=input_ids,
            output_attentions=True,
            use_cache=False,
            return_dict=True,
            attention_max_elements=128,
        )

    attention = result.attentions[0]
    assert result.past_key_values is None
    assert attention.shape == (1, config.num_heads, 8, 8)
    assert torch.isfinite(attention).all()
    assert torch.count_nonzero(attention.triu(diagonal=1)) == 0
    precision_policy.assert_close(attention.sum(-1), torch.ones_like(attention[..., 0]), kind="state")
    torch.testing.assert_close(
        attention.sum(dim=-1),
        torch.ones_like(attention[..., 0]),
        atol=2e-5,
        rtol=2e-5,
    )
    torch.testing.assert_close(
        result.last_hidden_state,
        reference.last_hidden_state,
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("groups", [1, 4, 5])
@pytest.mark.parametrize("use_nope", [False, True])
def test_reporting_shared_kv_decay_matches_expanded_decay(groups, use_nope, precision_policy):
    torch.manual_seed(853)
    batch, length, kv_heads, dim = 2, 17, 2, 16
    q = torch.randn(batch, length, kv_heads * groups, dim, requires_grad=True)
    k = torch.randn(batch, length, kv_heads, dim, requires_grad=True)
    qf = torch.rand_like(q, requires_grad=True)
    kf = torch.rand_like(k, requires_grad=True)
    decay = (-torch.rand(batch, length, kv_heads) * .03).cumsum(1).requires_grad_()
    route = torch.rand(batch, length, kv_heads) > .5
    norm = torch.randn(batch, length, kv_heads * groups, requires_grad=True)
    kwargs = dict(is_softmax=route, log_norm_soft=norm, scale=.25, use_nope=use_nope)
    expanded = materialize_mixture_attention(
        q, k, qf, kf, decay.repeat_interleave(groups, -1), **kwargs,
    )
    shared = materialize_mixture_attention(q, k, qf, kf, decay, **kwargs)
    torch.testing.assert_close(shared, expanded, rtol=0, atol=0)
    upstream = torch.randn_like(shared)
    inputs = (q, k, qf, kf, decay, norm)
    expected_grads = torch.autograd.grad(expanded, inputs, upstream, retain_graph=True)
    actual_grads = torch.autograd.grad(shared, inputs, upstream)
    wide = tuple(x.detach().double().requires_grad_() for x in inputs)
    wq, wk, wqf, wkf, wg, wn = wide
    linear, soft = _raw_weights(
        q=wq, k=wk, q_lin=wqf, k_lin=wkf, logf_cumsum=wg.repeat_interleave(groups, -1),
        is_softmax=route, scale=.25, use_nope=use_nope,
    )
    # This test supplies its own branch log mass independently of QK.
    soft_mass = soft.sum(-1, keepdim=True)
    probabilities = soft / torch.where(soft_mass > 0, soft_mass, 1.)
    retained = wn.transpose(1, 2).unsqueeze(-1).exp()
    oracle = (linear + probabilities * retained) / (linear.sum(-1, keepdim=True) + retained)
    precision_policy.assert_close(shared, oracle, baseline=expanded, kind="forward")
    targets = torch.autograd.grad(oracle, wide, upstream.double())
    for actual, expected, target in zip(actual_grads, expected_grads, targets):
        precision_policy.assert_close(actual, target, baseline=expected, kind="backward")
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
