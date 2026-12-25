# Ark

**A language model with learned routing between softmax attention and recurrent memory.**

📄 [Paper](https://arxiv.org/abs/2612.06276) · 📝 [Blog](https://goombalab.github.io/blog/2026/ark-part1/) · 🤗 [2B weights](http://huggingface.co/goombalab/ark-2b-1elu-8k)

[Install](#install) · [Generate text](#generate-text) · [Benchmark decode](#benchmark-generation) · [Train](#train-with-flame)

![Router scores as Ark reads an 8K-token needle-in-a-haystack prompt. The needle score rises above the retention threshold.](assets/ark-router-niah.gif)

## How Ark works

Each layer’s router decides which token keys and values to retain for causal softmax attention and which to summarize in a recurrent state. Queries read both branches, and Ark combines their outputs using their normalization weights.

![The Ark model stack and a detailed view of the Ark Block, showing the router, KV cache, recurrent state, and shared readout.](assets/ark-block.png)

*The Ark Block.*

The **packed attention** branch keeps selected keys and values so later queries can attend to them directly. The **recurrent** branch maintains a normalized mean and log mass per feature in a fixed-size state. Ark’s recurrence is adapted from [Flash Linear Attention’s GLA implementation](fla/ops/gla).

## Install

Ark’s log-state prefill requires an NVIDIA Hopper GPU (SM90). For an H100 with CUDA 12.6, run these commands from the repository root in a fresh Python environment. PyTorch 2.14.1 installs Triton 3.8 on Linux.

```bash
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e .
```

## Generate text

Use a trained Ark checkpoint directory containing the model and tokenizer.

```python
import torch
from transformers import AutoTokenizer

from fla.models.ark import ArkForCausalLM

checkpoint = "/path/to/ark-checkpoint"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = ArkForCausalLM.from_pretrained(
    checkpoint, torch_dtype=torch.bfloat16
).to("cuda").eval()
inputs = tokenizer("The next step is", return_tensors="pt").to("cuda")

with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)

new_tokens = output[0, inputs.input_ids.shape[1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
```

`generate()` allocates the static cache from the requested generation length. For direct model calls with caching enabled, pass `max_cache_len` or a preallocated `StaticArkCache`. Allow room for the prompt and generated tokens. Prefill once into an empty cache, then decode one token per call. Reset the cache before reusing it for another request. `output_attentions=True` requires an uncached call.

Ark supports `relu`, `exp`, and `1+elu` feature maps. Set `recurrent_state_dtype` to `"bfloat16"` or `"float32"` (the default) to choose recurrent cache storage.

## Benchmark generation

Run the [Ark generation benchmark](benchmarks/ark_benchmark_generation.py) with the published 2B model or a local directory containing `config.json` and single-file or sharded Safetensors weights. Local Flame checkpoints under `checkpoint/step-*` are also supported.

```bash
python -m benchmarks.ark_benchmark_generation \
  --models goombalab/ark-2b-1elu-8k \
  --device cuda \
  --dtype bfloat16 \
  --prompt_len 256 \
  --max_gen_len 512 \
  --batch_sizes 1,8 \
  --warmup_steps 4
```

This measures cached decode throughput in tokens per second after prefill, using synthetic prompts and CUDA graph replay. Sweep one of prompt length, generation length, or batch size per run. Use `--no_cuda_graph` for eager decode or `--recurrent-state-dtype` to compare BF16 and FP32 recurrent-state storage.

## Model configurations

| Configuration | Layers | Model width | Query / KV heads | Q/K LoRA rank |
|---|---:|---:|---:|---:|
| [Ark 400M](configs/ark_400M_lora0.json) | 24 | 1,024 | 16 / 4 | 0 |
| [Ark 400M with LoRA](configs/ark_400M_lora64.json) | 24 | 1,024 | 16 / 4 | 64 |
| [Ark 2B with LoRA](configs/ark_2B_lora64.json) | 28 | 2,560 | 20 / 4 | 64 |

These are training configs. The generation example takes a trained checkpoint.

## Train with Flame

Install the training dependencies in the same environment. The `train` extra supplies `tyro` for TorchTitan and a version of `datasets` that includes Flame’s `ShufflingConfig`. Keep `FLAME_DIR` set when launching training so the launcher and checkpoint converter can import `custom_models` from the [Flame checkout](https://github.com/fla-org/flame).

```bash
python -m pip install -e '.[train]' setuptools wheel
export FLAME_DIR="$PWD/../flame"
git clone https://github.com/fla-org/flame.git "$FLAME_DIR"
git -C "$FLAME_DIR" checkout 24dea9133e2166da89a563afbdcefb7c55615646
python -m pip install --no-build-isolation \
  git+https://github.com/pytorch/torchtitan.git@0b44d4c "$FLAME_DIR"
```

This example trains [Ark 400M](configs/ark_400M_lora64.json) on the FineWeb-Edu training split using Flame’s default sequence length of 2,048 tokens. The tokenizer matches the model’s 32,000-token vocabulary.

```bash
NGPU=1 bash train.sh \
  --job.dump_folder exp/ark-400m \
  --model.config configs/ark_400M_lora64.json \
  --training.streaming \
  --training.dataset_split train \
  --training.num_workers 1 \
  --training.batch_size 2 \
  --training.steps 20480 \
  --checkpoint.enable_checkpoint \
  --checkpoint.interval 2048 \
  --checkpoint.keep_latest_k 3
```

Set `NGPU` to the number of training GPUs and adjust the per-device batch size for available memory. The example uses one data worker per rank to limit host memory use. Increase `--training.num_workers` if data loading limits throughput and RAM permits.

If you have GPU memory to spare, add `--activation_checkpoint.mode none` to keep activations for backward and avoid recomputing layers. For Ark 400M with 16 sequences of 2,048 tokens per GPU, this used about 57 GiB per GPU on four 80 GiB H100s. This setting leaves checkpoint saves to disk unchanged.

The launcher saves the model config and command-line arguments in the run directory. Flame saves a checkpoint every 2,048 steps and keeps the latest three. After training, the launcher exports a Hugging Face checkpoint for generation or benchmarking. The [configs directory](configs/) also includes Ark 2B and other 400M variants.

## Validation

Run the Ark configuration and cached-generation checks on a CUDA machine.

```bash
python -m pytest -q --precision fixed-budget \
  tests/models/test_ark_configuration.py \
  tests/models/test_ark_cached_decode.py
```

Use `--precision baseline-budget` to run the same checks with baseline-derived error limits. Set `DEBUG_MODE=1` before execution or CUDA graph capture to enable additional numerical checks.

## Code map

| Start here | For |
|---|---|
| [`fla/models/ark/`](fla/models/ark) | Language model, configuration, and cache |
| [`fla/layers/ark.py`](fla/layers/ark.py) | Ark layer and its projections |
| [`fla/ops/ark/`](fla/ops/ark) | Routing, packed attention, and log-state kernels |
| [`benchmarks/`](benchmarks) | Generation and throughput benchmarks |
| [`tests/`](tests) | Numerical and integration checks |

## License and attribution

Ark includes code from [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention). See [LICENSE](LICENSE) and [FLA citation metadata](CITATION.cff).
