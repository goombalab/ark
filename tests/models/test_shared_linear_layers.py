"""Attention and GLA use constructed Linear owners across loading and execution."""
import copy

import pytest
import torch
import torch.nn.functional as F

from fla.layers.attn import Attention, flash_attn_func
from fla.layers.gla import GatedLinearAttention
from fla.modules.fused_norm_gate import rms_norm_with_projected_gate
from fla.modules.linear import Linear
from fla.ops.gla import fused_recurrent_gla
from tests.ark_execution_modes import MODES, TrainingExecution
from tests.models.test_ark_inference_execution_modes import InferenceExecution


def layer(kind, packed=True, conv=False):
    kwargs = dict(hidden_size=64, num_heads=4, num_kv_heads=2,
                  layer_idx=0, packed_projections=packed)
    if kind == "attention":
        return Attention(**kwargs, use_rope=False, qkv_bias=True)
    return GatedLinearAttention(**kwargs, use_short_conv=conv,
                                gate_low_rank_dim=7, expand_k=.5, expand_v=1.)


def reference_forward(model, x, kind):
    """Independent FP64 attention/GLA equations for the no-convolution fixture."""
    import torch.nn.functional as F
    values = {name: F.linear(x, child.weight, child.bias)
              for name, child in model.input_proj.named_children()}
    heads, kv = model.num_heads, model.num_kv_heads
    q = values["q_proj"].unflatten(-1, (heads, -1))
    k = values["k_proj"].unflatten(-1, (kv, -1)).repeat_interleave(heads // kv, -2)
    v = values["v_proj"].unflatten(-1, (kv, -1)).repeat_interleave(heads // kv, -2)
    if kind == "attention":
        scores = torch.einsum("bthd,bshd->bhts", q, k) * q.shape[-1] ** -.5
        mask = torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, -torch.inf)
        output = torch.einsum("bhts,bshv->bthv", scores.softmax(-1), v)
    else:
        up = model.gk_proj.get_submodule("output")
        g = F.logsigmoid(F.linear(values["gk_down"], up.weight, up.bias)) / model.gate_logit_normalizer
        g = g.unflatten(-1, (kv, -1)).repeat_interleave(heads // kv, -2)
        state = x.new_zeros(x.shape[0], heads, q.shape[-1], v.shape[-1])
        outputs = []
        for t in range(x.shape[1]):
            state = state * g[:, t].exp()[..., None] + k[:, t, :, :, None] * v[:, t, :, None, :]
            outputs.append(torch.einsum("bhd,bhdv->bhv", q[:, t] * q.shape[-1] ** -.5, state))
        output = torch.stack(outputs, 1)
        norm = model.g_norm_swish_gate
        output = output * torch.rsqrt(output.square().mean(-1, keepdim=True) + norm.eps)
        output = output * norm.weight
        output = output.flatten(-2) * F.silu(values["g_proj"])
    child = model.o_proj.get_submodule("output")
    return F.linear(output.flatten(-2) if kind == "attention" else output, child.weight, child.bias)


@pytest.mark.parametrize("kind", ["attention", "gla"])
@pytest.mark.parametrize("source_packed", [False, True])
@pytest.mark.parametrize("target_packed", [False, True])
def test_native_state_dict(kind, source_packed, target_packed):
    source, target = layer(kind, source_packed), layer(kind, target_packed)
    assert isinstance(source.input_proj, Linear) and isinstance(source.o_proj, Linear)
    assert tuple(source.state_dict()) == tuple(target.state_dict())
    assert "input_proj.q_proj.weight" in source.state_dict()
    for assign in (False, True):
        target.load_state_dict(copy.deepcopy(source.state_dict()), assign=assign)
        for name, value in source.state_dict().items():
            torch.testing.assert_close(value, target.state_dict()[name], rtol=0, atol=0)
        target.float()
        if target_packed:
            assert target.input_proj.get_submodule("q_proj").weight.data_ptr() == target.input_proj._packed_weight.data_ptr()


def _matched_attention(q, k, v):
    # BF16 operands on the baseline. Keep score scaling and softmax in FP32.
    # The FP32 reference passes widened operands through the same equations.
    batch, tokens, heads, dim = q.shape
    groups = heads // k.shape[2]
    q = q.transpose(1, 2).reshape(batch * heads, tokens, dim)
    k = k.repeat_interleave(groups, dim=2).transpose(1, 2).reshape_as(q)
    v = v.repeat_interleave(groups, dim=2).transpose(1, 2).reshape_as(q)
    scores = torch.bmm(q, k.transpose(1, 2)).float() * dim ** -.5
    causal = torch.ones(tokens, tokens, device=q.device, dtype=torch.bool).tril()
    weights = scores.masked_fill(~causal, -torch.inf).softmax(-1).to(v.dtype)
    return torch.bmm(weights, v).view(batch, heads, tokens, dim).transpose(1, 2)


def _matched_gla(q, k, v, log_decay):
    # Express the readout as FP32 elementwise products and a reduction.
    state = q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3], dtype=torch.float32)
    q, k, v = q.float(), k.float(), v.float()
    outputs = []
    for i in range(q.shape[1]):
        state = state * log_decay[:, i].exp()[..., None] + k[:, i, :, :, None] * v[:, i, :, None, :]
        outputs.append(((q[:, i] * q.shape[-1] ** -.5)[..., None] * state).sum(-2))
    return torch.stack(outputs, dim=1)


def _reference_gla(q, k, v, log_decay):
    # Reconstruct causal token-pair weights directly instead of scanning a state.
    # The first decay has no effect because the initial state is zero.
    tokens = q.shape[1]
    prefix = F.pad(log_decay[:, 1:].cumsum(dim=1), (0, 0, 0, 0, 1, 0))
    causal = torch.ones(tokens, tokens, device=q.device, dtype=torch.bool).tril()
    log_scale = (prefix[:, :, None] - prefix[:, None, :]).masked_fill(
        ~causal[None, :, :, None, None], -torch.inf,
    )
    scores = ((q * q.shape[-1] ** -.5)[:, :, None] * k[:, None, :] * log_scale.exp()).sum(-1)
    return torch.einsum("btsh,bshv->bthv", scores, v)


def _check_shared_training_precision(actual, baseline, reference, names, precision_policy, failures):
    for category, outputs, eager, expected, labels in zip(
        ("forward", "backward"), actual, baseline, reference, names, strict=True,
    ):
        for got, base, ref, name in zip(outputs, eager, expected, labels, strict=True):
            assert (got is None) == (base is None) == (ref is None), name
            if got is not None:
                assert got.dtype == base.dtype, name
                try:
                    precision_policy.assert_close(
                        got.double(), ref.double(), baseline=base.double(), kind=category,
                        msg=lambda detail: f"{name}: {detail}",
                    )
                except AssertionError as exc:
                    failures.add(str(exc))


@pytest.mark.parametrize("kind", ["attention", "gla"])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("mode", MODES)
def test_shared_linear_layers_training_across_execution_modes(kind, packed, mode, precision_policy, monkeypatch):
    torch.manual_seed(683)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", False)
    model = layer(kind, packed).cuda().float().train()
    params = dict(model.named_parameters())
    x = torch.randn(2, 17, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    is_gla = kind == "gla"
    projection_names = tuple(model.input_proj.names)

    def operands():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            values = model.input_proj(x)
            q = values["q_proj"].unflatten(-1, (model.num_heads, -1))
            k = values["k_proj"].unflatten(-1, (model.num_kv_heads, -1))
            v = values["v_proj"].unflatten(-1, (model.num_kv_heads, -1))
            if not is_gla:
                return q, k, v
            logits = model.gk_proj(values["gk_down"])["output"].float()
        # The fused recurrent operator takes one FP32 log-decay increment per token.
        log_decay = (F.logsigmoid(logits) / model.gate_logit_normalizer).unflatten(-1, (model.num_kv_heads, -1))
        return q, *(z.repeat_interleave(model.num_kv_groups, dim=2) for z in (k, v, log_decay))

    def kernel(*args):
        if is_gla:
            return (fused_recurrent_gla(*args)[0],)
        assert flash_attn_func is not None
        return (flash_attn_func(*args, causal=True),)

    def operator_oracle(args, upstream, *, reference):
        inputs = tuple((x.float() if reference else x).detach().requires_grad_() for x in args)
        if is_gla:
            output = _reference_gla(*inputs) if reference else _matched_gla(*inputs).to(inputs[2].dtype)
        else:
            output = _matched_attention(*inputs)
        grads = torch.autograd.grad(output, inputs, upstream.to(output.dtype))
        return (output,), grads

    # Fixed buffers remain live across compile and graph replay. All paths see
    # the same BF16 operands, FP32 GLA decay, and BF16 incoming output gradient.
    args = tuple(t.detach().requires_grad_() for t in operands())
    operator_grad = torch.ones_like(args[2]).repeat_interleave(
        model.num_kv_groups if not is_gla else 1, dim=2,
    )
    operator = TrainingExecution(kernel, args, (), mode, output_gradients=(operator_grad,))
    readout = torch.empty_like(operator_grad.flatten(-2)).requires_grad_()
    if is_gla:
        gate_width = model.gk_proj.get_submodule("output").in_features
        gate_down = x.new_empty((*x.shape[:-1], gate_width), requires_grad=True)
        norm_input = torch.empty_like(operator_grad).requires_grad_()
        norm_gate = torch.empty_like(operator_grad).requires_grad_()

    def project(x, readout, *gates):
        values = model.input_proj(x)
        outputs = tuple(values[name] for name in projection_names) + (model.o_proj(readout)["output"],)
        if is_gla:
            down, norm_x, norm_g = gates
            outputs += (model.gk_proj(down)["output"], rms_norm_with_projected_gate(model.g_norm_swish_gate, norm_x, norm_g))
        return outputs

    projection_args = (x, readout, gate_down, norm_input, norm_gate) if is_gla else (x, readout)
    projection_labels = projection_names + ("o_proj",) + (("gk_up", "norm_gate") if is_gla else ())

    def projection_oracle(*, reference):
        inputs = tuple((x.float() if reference else x).detach().requires_grad_() for x in projection_args)
        # Parameter products compare the same BF16 operands. RMSNorm keeps
        # its FP32 weight and computes the elementwise gate in FP32.
        weights = {
            name: (p.detach().clone() if name.startswith("g_norm_swish_gate.") else p.detach().bfloat16().float()).requires_grad_()
            for name, p in params.items()
        }

        def linear(name, inp):
            weight, bias = weights[name + ".weight"], weights.get(name + ".bias")
            return F.linear(inp, weight.to(inp.dtype), None if bias is None else bias.to(inp.dtype))

        inp, o, *gates = inputs
        ys = tuple(linear("input_proj." + name, inp) for name in projection_names)
        ys += (linear("o_proj.output", o),)
        if is_gla:
            down, norm_x, norm_g = gates
            norm = model.g_norm_swish_gate
            weight = weights["g_norm_swish_gate.weight"]
            if reference:
                # An FP32 copy of the eager formula yields a zero FA-like
                # error budget for this FP32 parameter gradient.
                z = F.rms_norm(norm_x.double(), (norm_x.shape[-1],), weight.double(), norm.eps)
                z = z * F.silu(norm_g.double())
            else:
                z = norm_x.float()
                z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + norm.eps)
                z = z * weight * F.silu(norm_g.float())
            ys += (linear("gk_proj.output", down), z.to(norm_x.dtype))
        upstream = tuple(g.to(y.dtype) for g, y in zip(projection_grads, ys, strict=True))
        grads = torch.autograd.grad(ys, (*inputs, *weights.values()), upstream, allow_unused=True)
        return ys, grads

    projection_grads = tuple(
        torch.ones((*x.shape[:-1], width), device=x.device, dtype=torch.bfloat16)
        for width in model.input_proj.widths
    ) + (torch.ones_like(x),)
    if is_gla:
        projection_grads += (torch.ones((*x.shape[:-1], model.key_dim_per_group), device=x.device, dtype=x.dtype),
                             torch.ones_like(operator_grad))
    eager_operator = TrainingExecution(kernel, args, (), "eager", output_gradients=(operator_grad,))

    # Warm capture needs finite initialized activations, including the gates.
    with torch.no_grad():
        for tensor in projection_args[1:]:
            tensor.zero_()
    projection = TrainingExecution(project, projection_args, tuple(params.values()), mode,
                                   output_gradients=projection_grads)
    failures = set()
    for change in (.001, -.002):
        with torch.no_grad():
            x.add_(change)
            for parameter in params.values():
                parameter.add_(change)
            for dst, src in zip(args, operands(), strict=True):
                dst.copy_(src)

        # Reuse the kernel's eager Q/K/V cotangents as fixed projection inputs.
        native_y, native_grads = eager_operator.run()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for name, cotangent in zip(("q_proj", "k_proj", "v_proj"), native_grads, strict=False):
                if is_gla and name != "q_proj":
                    b, t, h, d = cotangent.shape
                    cotangent = cotangent.float().reshape(b, t, model.num_kv_heads, h // model.num_kv_heads, d).sum(-2).bfloat16()
                projection_grads[projection_names.index(name)].copy_(cotangent.flatten(-2))
            o = native_y[0]
            if is_gla:
                projected = model.input_proj(x)
                gate_down.copy_(projected["gk_down"])
                norm_input.copy_(o)
                norm_gate.copy_(projected["g_proj"].unflatten(-1, (model.num_heads, -1)))
                o = rms_norm_with_projected_gate(model.g_norm_swish_gate, norm_input, norm_gate)
            readout.copy_(o.flatten(-2))

        _check_shared_training_precision(
            operator.run(), operator_oracle(args, operator_grad, reference=False),
            operator_oracle(args, operator_grad, reference=True),
            (("operator output",), ("dQ", "dK", "dV", "dLogDecay") if is_gla else ("dQ", "dK", "dV")),
            precision_policy, failures,
        )
        input_names = ("dX", "dReadout", "dGateDown", "dNormInput", "dNormGate")[:len(projection_args)]
        _check_shared_training_precision(
            projection.run(), projection_oracle(reference=False), projection_oracle(reference=True),
            (projection_labels, (*input_names, *params)), precision_policy, failures,
        )
        assert all(parameter.dtype == torch.float32 for parameter in params.values())
    assert not failures, "\n".join(sorted(failures))


@pytest.mark.parametrize("kind", ["attention", "gla"])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("mode", MODES)
@torch.inference_mode()
def test_shared_linear_layers_inference_across_execution_modes(kind, packed, mode, precision_policy):
    torch.manual_seed(684)
    model = layer(kind, packed).cuda().bfloat16().eval()
    x = torch.randn(2, 17, 64, device="cuda", dtype=torch.bfloat16)
    reference = copy.deepcopy(model).double()
    run = InferenceExecution(lambda: model(x)[0], mode)
    pointers = [p.data_ptr() for p in model.parameters()]
    for change in (.001, -.002):
        x.add_(change)
        for parameter in model.parameters():
            parameter.add_(change)
        actual, expected = run.run(), model(x)[0]
        reference.load_state_dict(model.state_dict())
        target = reference_forward(reference, x.double(), kind)
        precision_policy.assert_close(actual.double(), target, baseline=expected.double(), kind="forward")
        assert pointers == [p.data_ptr() for p in model.parameters()]


@pytest.mark.parametrize("conv", [False, True])
@pytest.mark.parametrize("gate", [False, True])
@torch.inference_mode()
def test_gla_decode_state_and_hooks(conv, gate, precision_policy):
    from fla.models.utils import Cache
    torch.manual_seed(685)
    kwargs = dict(hidden_size=64, num_heads=4, num_kv_heads=2, layer_idx=0,
                  use_short_conv=conv, use_output_gate=gate, gate_low_rank_dim=7,
                  expand_k=.5, expand_v=1.)
    packed = GatedLinearAttention(**kwargs, packed_projections=True).cuda().bfloat16().eval()
    ordinary = GatedLinearAttention(**kwargs, packed_projections=False).cuda().bfloat16().eval()
    ordinary.load_state_dict(packed.state_dict())
    calls = []
    for model in (packed, ordinary):
        model.input_proj.get_submodule("q_proj").register_forward_hook(lambda m, a, y: (calls.append(1), y)[1])
    caches = [Cache(), Cache()]
    for tokens in (17, 1, 1):
        x = torch.randn(2, tokens, 64, device="cuda", dtype=torch.bfloat16)
        a = packed(x, past_key_values=caches[0], use_cache=True)[0]
        b = ordinary(x, past_key_values=caches[1], use_cache=True)[0]
        precision_policy.assert_close(a.double(), b.double(), baseline=b.double(), kind="forward")
        assert caches[0].get_seq_length() == caches[1].get_seq_length()
        torch.testing.assert_close(caches[0][0]["recurrent_state"], caches[1][0]["recurrent_state"], rtol=0, atol=0)
    assert len(calls) == 6


@pytest.mark.parametrize("kind", ["transformer", "gla", "hybrid"])
@pytest.mark.parametrize("sharded", [False, True])
def test_pretrained_native_loading(kind, sharded, tmp_path):
    from fla.models.gla.configuration_gla import GLAConfig
    from fla.models.gla.modeling_gla import GLAForCausalLM
    from fla.models.transformer.configuration_transformer import TransformerConfig
    from fla.models.transformer.modeling_transformer import TransformerForCausalLM
    args = dict(hidden_size=64, num_hidden_layers=1, num_heads=4, num_kv_heads=2,
                intermediate_size=128, vocab_size=128)
    if kind == "transformer":
        source = TransformerForCausalLM(TransformerConfig(**args))
    else:
        if kind == "hybrid":
            args["attn"] = dict(layers=[0], num_heads=4, num_kv_heads=2, use_rope=False)
        source = GLAForCausalLM(GLAConfig(**args))
    source.save_pretrained(tmp_path, max_shard_size="30KB" if sharded else "1GB")
    target, info = type(source).from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
    for name, value in source.state_dict().items():
        torch.testing.assert_close(value, target.state_dict()[name], rtol=0, atol=0)
    for module in target.modules():
        if isinstance(module, Linear) and module.pack:
            assert module.get_submodule("q_proj").weight.data_ptr() == module._packed_weight.data_ptr()
