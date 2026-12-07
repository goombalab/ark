"""Fresh CUDA context and empty autotune cache for determinism regression tests."""
import sys
import torch
from fla.modules.layernorm import rms_norm
from fla.ops.utils.cumsum import chunk_global_cumsum_scalar
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkForCausalLM
from fla.models.ark.ark_cache import StaticArkCache


@torch.inference_mode()
def model_outputs(width, heads, dim):
    config = ArkConfig(hidden_size=width, hidden_ratio=2, num_hidden_layers=2,
        num_heads=heads, num_kv_heads=4, num_state_heads=4, head_qk_dim=dim,
        head_v_dim=dim, feature_map='1+elu', lora_rank_q=64, lora_rank_k=64, vocab_size=128, use_output_gate=False,
        use_output_norm=False, qk_norm=True, fuse_norm=True, fuse_swiglu=True,
        fuse_cross_entropy=False, alignment_weight=0.)
    model = ArkForCausalLM(config).cuda().bfloat16().eval()
    cache = StaticArkCache(config=config, batch_size=1, max_cache_len=272,
                            device=torch.device('cuda'), dtype=torch.bfloat16)
    ids = torch.randint(0, 128, (1, 257), device='cuda')
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    outputs = {'prefill': out.logits.cpu()}
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    for i in range(4):
        out = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
        outputs[f'decode-{i}'] = out.logits.cpu()
        token = out.logits[:, -1].argmax(-1, keepdim=True)
    def step():
        result = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
        token.copy_(result.logits[:, -1].argmax(-1, keepdim=True))
        return result.logits
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            step()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        logits = step()
    for i in range(4):
        graph.replay()
        outputs[f'graph-{i}'] = logits.cpu().clone()
    return outputs


@torch.inference_mode(False)
@torch.enable_grad()
def normalization_backward_outputs():
    """Exercise both backward kernels, including residual cotangents."""
    torch.manual_seed(82)
    outputs = {}
    for rows, width in ((4096, 64), (4096, 128), (256, 1024), (256, 2560), (3, 8192)):
        for residual in (False, True):
            x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            weight = torch.randn(width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn_like(x)
            args = [x, weight]
            if residual:
                skip = torch.randn_like(x, requires_grad=True)
                args.append(skip)
                y, saved = rms_norm(x, weight, None, residual=skip, prenorm=True)
                grads = torch.autograd.grad((y, saved), args, (dy, torch.randn_like(saved)))
            else:
                y = rms_norm(x, weight, None)
                grads = torch.autograd.grad(y, args, dy)
            key = f"{rows}-{width}-{residual}"
            outputs[f"{key}-out"] = y.detach().cpu()
            for i, grad in enumerate(grads):
                outputs[f"{key}-grad-{i}"] = grad.cpu()
    return outputs


@torch.inference_mode()
def main():
    torch.manual_seed(81)
    outputs = {}
    for width in (513, 1024, 2560, 8192):
        x = torch.randn(8, width, device='cuda', dtype=torch.bfloat16)
        outputs[f'norm-{width}'] = rms_norm(x, torch.ones(width, device='cuda'), None).cpu()
    for length in (127, 129, 4097):
        x = torch.randn(2, length, 4, device='cuda')
        outputs[f'cum-{length}'] = chunk_global_cumsum_scalar(x).cpu()
    # Both benchmark head/hidden widths, with fewer layers and vocabulary
    # entries to keep this an affordable regression test.
    for width, heads, dim in ((1024, 16, 64), (2560, 20, 128)):
        outputs.update({f'{width}-{name}': value for name, value in model_outputs(width, heads, dim).items()})
    torch.save(outputs, sys.argv[1])


if __name__ == '__main__':
    if sys.argv[2:] == ["--normalization-backward-only"]:
        torch.save(normalization_backward_outputs(), sys.argv[1])
    else:
        main()
