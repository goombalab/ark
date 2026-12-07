"""BF16 model/cache inference: exact storage and numerical execution contracts."""
import copy
import pytest
import torch
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkForCausalLM
from fla.models.ark.ark_cache import StaticArkCache
from tests.ark_execution_modes import MODES
from tests.models.ark_test_helpers import storage_contract_model as make_model
from benchmarks.ark_storage_contract import check_inference_storage

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class InferenceExecution:
    def __init__(self, forward, mode, before_capture_call=None):
        self.compilations = 0
        self.graph = None
        self.forward = forward
        if "compile" in mode:
            torch.compiler.reset()
            from torch._dynamo.backends.registry import lookup_backend
            inductor = lookup_backend("inductor")
            def backend(gm, inputs):
                self.compilations += 1
                return inductor(gm, inputs, config_patches={"triton.cudagraphs": False})
            self.forward = torch.compile(forward, backend=backend, dynamic=False,
                                         fullgraph="fullgraph" in mode)
        if "cudagraph" in mode:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                stable = 0
                for _ in range(10):
                    before = self.compilations
                    if before_capture_call is not None:
                        before_capture_call()
                    self.forward()
                    stable = stable + 1 if before == self.compilations else 0
                    if stable >= 2:
                        break
                else:
                    raise AssertionError("inference compilation did not stabilize")
                before = self.compilations
                self.graph = torch.cuda.CUDAGraph()
                if before_capture_call is not None:
                    before_capture_call()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self.forward()
                assert self.compilations == before
            torch.cuda.current_stream().wait_stream(stream)
        self.mode = mode

    def run(self):
        if self.graph is None:
            output = self.forward()
        else:
            self.graph.replay()
            output = self.output
        if "compile" in self.mode:
            assert self.compilations > 0
        return output.clone()



def projection_reference(model, hidden):
    # Execution-mode parity at identical BF16 model weights/routes. The final
    # projection is evaluated independently in FP64 so baseline-budget has a real
    # rounding baseline, rather than treating eager BF16 logits as exact.
    # This is not a separate whole-model FP64 attention-accuracy audit.
    weight, bias = model.lm_head.weight, model.lm_head.bias
    return torch.nn.functional.linear(
        hidden.double(), weight.double(), None if bias is None else bias.double())


def compare_cache(actual, expected, policy, state_dtype, *, exact=False, recurrent_pointers=None):
    if exact:
        # This contract checks the complete storage buffers, including unused
        # capacity, and the addresses retained by the captured graph.
        for ref, got, addresses in zip(expected.states, actual.states, recurrent_pointers):
            assert [x.data_ptr() for x in got.recurrent_state] == addresses
            for a, e in zip(got.recurrent_state, ref.recurrent_state):
                torch.testing.assert_close(a, e, rtol=0, atol=0)
            for name in ('_k', '_v', '_pos', '_n_valid', '_last_log_cum'):
                torch.testing.assert_close(getattr(got, name), getattr(ref, name), rtol=0, atol=0)
        return
    assert actual.get_seq_length() == expected.get_seq_length()
    for a, e in zip(actual, expected):
        assert a._k.dtype == a._v.dtype == torch.bfloat16
        for name in ("_pos", "_q_pos_start", "_n_valid"):
            assert torch.equal(getattr(a, name), getattr(e, name)), name
        # Compare only semantically live cache slots; unused capacity may retain
        # data from an earlier prompt and is never read by attention.
        count = e._n_valid
        live = torch.arange(e._k.shape[1], device="cuda")[None, :, None] < count[:, None, :]
        assert torch.equal(a._key_idx[live], e._key_idx[live])
        for name in ("_k", "_v"):
            av, ev = getattr(a, name), getattr(e, name)
            mask = live[..., None].expand_as(av)
            policy.assert_close(av[mask], ev[mask], baseline=ev[mask], kind="state")
        for av, ev in zip(a.recurrent_state, e.recurrent_state):
            assert av.dtype == ev.dtype == state_dtype
            kind = "log" if torch.isneginf(ev).any() else "state"
            policy.assert_close(av, ev, baseline=ev, kind=kind)
        length = expected.get_seq_length()
        for name in ("_log_cum", "_last_log_cum"):
            av, ev = getattr(a, name), getattr(e, name)
            if name == "_log_cum":
                av, ev = av[:, :length], ev[:, :length]
            policy.assert_close(av, ev, baseline=ev, kind="state")


@pytest.mark.parametrize("prompt_tokens", [1, 63, 65])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
# Allocate ordinary cache tensors under no_grad. Inference-tensor arenas
# have separate alias/functionalization constraints; this test covers the
# supported differentiability-disabled compile/cache interface.
@torch.no_grad()
def test_model_prefill_decode_matches_oracle_across_execution_modes(mode, state_dtype, prompt_tokens, precision_policy):
    torch.manual_seed(4402)
    config = ArkConfig(
        hidden_size=128, num_hidden_layers=2, num_heads=2, num_kv_heads=1,
        num_state_heads=1, intermediate_size=256, vocab_size=128,
        feature_map="1+elu", qk_norm=True,
        lora_rank_q=4, lora_rank_k=4,
        recurrent_state_dtype=str(state_dtype).removeprefix("torch."),
        use_cache=True,
    )
    model = ArkForCausalLM(config).cuda().bfloat16().eval()
    reference = copy.deepcopy(model)
    cache = StaticArkCache(config, 2, 128, torch.device("cuda"), torch.bfloat16)
    reference_cache = StaticArkCache(config, 2, 128, torch.device("cuda"), torch.bfloat16)
    prompt = torch.zeros(2, prompt_tokens, device="cuda", dtype=torch.long)
    token = torch.zeros(2, 1, device="cuda", dtype=torch.long)

    def prefill():
        cache.reset()
        return model(input_ids=prompt, past_key_values=cache, use_cache=True).logits

    def decode():
        return model(input_ids=token, past_key_values=cache, use_cache=True).logits

    # Warm both phases before capture so compilation and autotuning do not
    # become part of graph replay.
    prefill()
    decode()
    prefill_run = InferenceExecution(prefill, mode)
    prefill_run.run()
    decode_run = InferenceExecution(
        decode, mode,
        # Graph replay manages host bookkeeping separately. Warm/capture the
        # same host-counter specialization; device positions remain dynamic.
        before_capture_call=lambda: setattr(cache, "_seen_tokens", prompt.shape[1]))
    for _ in range(2):
        prompt.random_(0, config.vocab_size)
        got = prefill_run.run()
        if prefill_run.graph is not None:
            # CUDA graphs replay device operations, not Python cache counters.
            cache._seen_tokens = prompt.shape[1]
        reference_cache.reset()
        expected_out = reference(input_ids=prompt, past_key_values=reference_cache,
                                 use_cache=True, output_hidden_states=True)
        expected = expected_out.logits
        oracle = projection_reference(reference, expected_out.hidden_states[-1])
        precision_policy.assert_close(got.double(), oracle.double(), baseline=expected.double(), kind="forward")
        compare_cache(cache, reference_cache, precision_policy, state_dtype)
        for _ in range(3):
            token.random_(0, config.vocab_size)
            got = decode_run.run()
            if decode_run.graph is not None:
                cache.advance(1)
            expected_out = reference(input_ids=token, past_key_values=reference_cache,
                                     use_cache=True, output_hidden_states=True)
            expected = expected_out.logits
            oracle = projection_reference(reference, expected_out.hidden_states[-1])
            precision_policy.assert_close(got.double(), oracle.double(), baseline=expected.double(), kind="forward")
            compare_cache(cache, reference_cache, precision_policy, state_dtype)


@pytest.mark.parametrize('feature', ['relu', '1+elu', 'exp'])
@pytest.mark.parametrize('state_dtype', ['bfloat16', 'float32'])
@torch.inference_mode()
def test_model_prefill_decode_preserves_exact_storage_across_execution_modes(feature, state_dtype, ark_execution):
    """Prefill, changing decode tokens, cache values and owned buffer addresses."""
    import copy
    torch.manual_seed(922)
    reference = make_model(feature, state_dtype).bfloat16().eval()
    candidate = copy.deepcopy(reference)
    caches = [StaticArkCache(m.config, 1, 64, torch.device('cuda'), torch.bfloat16)
              for m in (reference, candidate)]
    prompt = torch.arange(17, device='cuda')[None]
    def forward(model, cache, tokens):
        return model(input_ids=tokens, past_key_values=cache, use_cache=True).logits
    prefill = ark_execution.compile(lambda tokens: forward(candidate, caches[1], tokens))
    expected = forward(reference, caches[0], prompt)
    run_prefill = ark_execution.step(
        prefill, (prompt,), restore=caches[1].reset, restore_after_capture=False,
    )
    actual = run_prefill(prompt)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # A second prompt must overwrite captured prefill results and retained KV.
    prompt = (prompt + 19) % 128
    caches[0].reset()
    if not ark_execution.captured:
        caches[1].reset()
    expected = forward(reference, caches[0], prompt)
    actual = run_prefill(prompt)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Preserve every prefill-owned tensor and Python bookkeeping value while
    # undoing warmup/capture. Do not replace tensors referenced by a graph.
    snapshots = []
    for state in caches[1].states:
        snapshots.append({name: value.clone() if isinstance(value, torch.Tensor) else value
                          for name, value in vars(state).items()
                          if isinstance(value, (torch.Tensor, int, bool, type(None)))})
    seen = caches[1]._seen_tokens
    def restore():
        for state, values in zip(caches[1].states, snapshots):
            for name, value in values.items():
                if isinstance(value, torch.Tensor):
                    getattr(state, name).copy_(value)
                else:
                    setattr(state, name, value)
        caches[1]._seen_tokens = seen

    decode = ark_execution.compile(lambda tokens: forward(candidate, caches[1], tokens))
    token = torch.zeros(1, 1, device='cuda', dtype=torch.long)
    run_decode = ark_execution.step(decode, (token,), restore=restore)
    pointers = [[x.data_ptr() for x in state.recurrent_state] for state in caches[1].states]
    for iteration in range(4):
        token.fill_(31 + iteration * 3)
        expected = forward(reference, caches[0], token)
        actual = run_decode(token)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        compare_cache(caches[1], caches[0], None, state_dtype,
                      exact=True, recurrent_pointers=pointers)
        check_inference_storage(candidate, caches[1])
    assert caches[1].get_seq_length() == caches[0].get_seq_length()
