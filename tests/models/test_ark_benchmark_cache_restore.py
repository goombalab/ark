"""Decode timing trials must start from identical state without replacing storage."""
from types import SimpleNamespace

import pytest
import torch

from benchmarks.ark_compare_throughput import snapshot_decode_cache


def test_benchmark_cache_restore_nested_aliases_and_host_position():
    values = torch.arange(6.0)
    state = SimpleNamespace(k=values, nested={"alias": values, "view": values[2:]},
                            recurrent=(torch.ones(2), torch.zeros(2)))
    cache = SimpleNamespace(states=[state], _seen_tokens=7, _device_sequence_length=False)
    restore = snapshot_decode_cache(cache)
    pointer = values.data_ptr()
    for _ in range(3):
        values.add_(100)
        state.recurrent[0].zero_()
        cache._seen_tokens += 8
        # Graph capture changes how sequence length is read, not the timeline.
        cache._device_sequence_length = True
        restore()
        torch.testing.assert_close(values, torch.arange(6.0), rtol=0, atol=0)
        torch.testing.assert_close(state.recurrent[0], torch.ones(2), rtol=0, atol=0)
        assert values.data_ptr() == pointer
        assert state.nested["alias"] is values
        assert cache._seen_tokens == 7
        assert cache._device_sequence_length is True


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA decode cache")
@torch.inference_mode()
def test_benchmark_decode_trials_repeat_identically(captured):
    from fla.models.ark.configuration_ark import ArkConfig
    from fla.models.ark.modeling_ark import ArkForCausalLM
    from fla.models.ark.ark_cache import StaticArkCache

    torch.manual_seed(97)
    config = ArkConfig(hidden_size=64, hidden_ratio=2, num_hidden_layers=1,
        num_heads=2, num_kv_heads=1, num_state_heads=1, head_qk_dim=16,
        head_v_dim=16, feature_map="1+elu",
        vocab_size=128, fuse_cross_entropy=False, use_cache=True)
    model = ArkForCausalLM(config).cuda().bfloat16().eval()
    cache = StaticArkCache(config, 1, 64, torch.device("cuda"), torch.bfloat16)
    model(input_ids=torch.arange(7, device="cuda")[None], past_key_values=cache, use_cache=True)
    token = torch.ones((1, 1), device="cuda", dtype=torch.long)
    def step():
        return model(input_ids=token, past_key_values=cache, use_cache=True,
                     logits_to_keep=1).logits
    for _ in range(3):
        step()
    graph = None
    if captured:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            step()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = step()
        torch.cuda.current_stream().wait_stream(stream)
        graph.replay()
    torch.cuda.synchronize()
    start = cache.get_seq_length()
    restore = snapshot_decode_cache(cache)
    tensors = [value for state in cache.states for value in vars(state).values()
               if isinstance(value, torch.Tensor)]
    pointers = [value.data_ptr() for value in tensors]
    expected = None
    for _ in range(3):
        restore()
        assert cache.get_seq_length() == start
        for _ in range(8):
            if graph is None:
                output = step()
            else:
                graph.replay()
        torch.cuda.synchronize()
        assert cache.get_seq_length() == start + 8
        assert [value.data_ptr() for value in tensors] == pointers
        if expected is None:
            expected = output.clone()
        else:
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
