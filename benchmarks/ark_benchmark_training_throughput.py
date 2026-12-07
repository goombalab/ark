"""Compare approximately 2B-parameter dense Hybrid Mamba2 and Ark models.

The timed unit is one complete optimizer update: accumulated forward/backward
microbatches, Ark auxiliary loss, DDP gradient synchronization, clipping,
AdamW, scheduler, and gradient clearing.  ``SambaForCausalLM`` supplies the
Hybrid-Mamba2 analogue (Mamba2 and full-attention mixers plus dense MLPs).
Stored weights and gradients are FP32. Accelerator runs forward under BF16 autocast.

The comparison exercises the capabilities available in this repository: complete
models with mixer and dense-MLP blocks. It does not claim numerical equivalence
to a Megatron MoE deployment. Reported routing is the measured fraction, not
the configured target budget.

Model shape and training settings are predefined in the main block. Run with
``accelerate launch benchmarks/ark_benchmark_training_throughput.py``.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


FLA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLA_ROOT))

from benchmarks.ark_storage_contract import check_weights

from fla.layers.attn import Attention  # noqa: E402
from fla.layers.mamba2 import Mamba2  # noqa: E402
from fla.models.ark.configuration_ark import ArkConfig  # noqa: E402
from fla.models.ark.modeling_ark import ArkForCausalLM  # noqa: E402
from fla.models.samba.configuration_samba import SambaConfig  # noqa: E402
from fla.models.samba.modeling_samba import SambaForCausalLM  # noqa: E402


# Standard Samba 1:2 hybrid: every block has its normal dense MLP, while every
# third mixer is full attention and the other mixers are Mamba2.
DEFAULT_HYBRID_ATTENTION_LAYERS = tuple(range(2, 33, 3))


@dataclass(frozen=True)
class VariantSpec:
    model_type: str
    router_threshold: Optional[float] = None

    @property
    def name(self) -> str:
        return self.model_type


@dataclass(frozen=True)
class ModelShape:
    # Match total parameters rather than depth: Ark has 2.038B parameters and
    # the 1:2 attention/Mamba2 hybrid has 2.038B with these dimensions.
    hidden_size: int = 2048
    vocab_size: int = 32000
    ark_layers: int = 36
    ark_num_heads: int = 32
    ark_num_kv_heads: int = 4
    ark_num_state_heads: int = 4
    ark_head_qk_dim: int = 128
    ark_head_v_dim: int = 64
    hybrid_layers: int = 33
    hybrid_attention_layers: tuple[int, ...] = DEFAULT_HYBRID_ATTENTION_LAYERS
    hybrid_attention_heads: int = 16
    hybrid_attention_kv_heads: int = 4
    mamba_head_dim: int = 64
    mamba_groups: int = 8
    mamba_state_size: int = 128
    mamba_expand: int = 2
    mamba_chunk_size: int = 128
    max_sequence_length: int = 8192


@dataclass(frozen=True)
class TrainingSettings:
    micro_batch_size: int = 6
    sequence_length: int = 8192
    accumulation_steps: int = 2
    warmup_updates: int = 2
    measured_updates: int = 5
    learning_rate: float = 0.0
    clip_grad_norm: Optional[float] = 1.0
    compile_model: bool = False
    seed: int = 1234
    feature_map: str = "1+elu"


def build_config(
    variant: VariantSpec,
    shape: ModelShape,
    *,
    feature_map: str = "1+elu",
) -> ArkConfig | SambaConfig:
    common = dict(
        hidden_size=shape.hidden_size,
        vocab_size=shape.vocab_size,
        max_position_embeddings=shape.max_sequence_length,
        use_cache=False,
        tie_word_embeddings=False,
        fuse_cross_entropy=True,
        fuse_norm=True,
        fuse_swiglu=True,
    )
    if variant.model_type == "ark":
        if variant.router_threshold is None:
            raise ValueError("Ark variants require an explicit router_threshold")
        return ArkConfig(
            **common,
            num_hidden_layers=shape.ark_layers,
            num_heads=shape.ark_num_heads,
            num_kv_heads=shape.ark_num_kv_heads,
            num_state_heads=shape.ark_num_state_heads,
            head_qk_dim=shape.ark_head_qk_dim,
            head_v_dim=shape.ark_head_v_dim,
            hidden_ratio=4,
            feature_map=feature_map,
            router_threshold=float(variant.router_threshold),
            qk_norm=True,
            alignment_weight=0.01,
            detach_inputs_for_aux_loss=True,
            initializer_range=0.028,
        )
    if variant.model_type != "hybrid_mamba2":
        raise ValueError(f"unsupported model type: {variant.model_type}")
    return SambaConfig(
        **common,
        num_hidden_layers=shape.hybrid_layers,
        hidden_ratio=4,
        state_size=shape.mamba_state_size,
        expand=shape.mamba_expand,
        head_dim=shape.mamba_head_dim,
        n_groups=shape.mamba_groups,
        conv_kernel=4,
        chunk_size=shape.mamba_chunk_size,
        use_bias=False,
        use_conv_bias=True,
        rms_norm=True,
        residual_in_fp32=False,
        attn={
            "layers": shape.hybrid_attention_layers,
            "num_heads": shape.hybrid_attention_heads,
            "num_kv_heads": shape.hybrid_attention_kv_heads,
            "qkv_bias": False,
            "window_size": None,
            "rope_theta": 10000.0,
            "use_rope": False,
        },
    )


def build_model(config: ArkConfig | SambaConfig) -> torch.nn.Module:
    model = ArkForCausalLM(config) if isinstance(config, ArkConfig) else SambaForCausalLM(config)
    model.train()
    return model


def full_model_layout(model: torch.nn.Module) -> dict[str, int]:
    if isinstance(model, ArkForCausalLM):
        layers = model.model.layers
        ark_mixers = len(layers)
        mamba_mixers = attention_mixers = 0
    elif isinstance(model, SambaForCausalLM):
        layers = model.backbone.layers
        ark_mixers = 0
        mamba_mixers = sum(isinstance(layer.mixer, Mamba2) for layer in layers)
        attention_mixers = sum(isinstance(layer.mixer, Attention) for layer in layers)
    else:
        raise TypeError(f"unsupported model class: {type(model).__name__}")
    return {
        "layers": len(layers),
        "ark_mixers": int(ark_mixers),
        "mamba_mixers": int(mamba_mixers),
        "attention_mixers": int(attention_mixers),
    }


def combine_loss(outputs: Any, accumulation_steps: int = 1) -> torch.Tensor:
    if outputs.loss is None:
        raise RuntimeError("causal LM did not return a training loss")
    loss = outputs.loss
    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is not None:
        loss = loss + aux_loss
    return loss / accumulation_steps


def forward_kwargs(variant: VariantSpec, *, final_microbatch: bool) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"use_cache": False, "return_dict": True}
    if variant.model_type == "ark":
        kwargs["flush_and_update_lambda"] = final_microbatch
    return kwargs


def resolve_accumulation_steps(
    micro_batch_size: int,
    world_size: int,
    *,
    global_batch_size: Optional[int],
    accumulation_steps: int,
) -> int:
    if micro_batch_size <= 0 or world_size <= 0 or accumulation_steps <= 0:
        raise ValueError("batch, world size, and accumulation steps must be positive")
    if global_batch_size is None:
        return accumulation_steps
    per_microbatch = micro_batch_size * world_size
    if global_batch_size % per_microbatch:
        raise ValueError(
            "global_batch_size must be divisible by micro_batch_size * world_size; "
            f"got {global_batch_size} vs {micro_batch_size} * {world_size}"
        )
    resolved = global_batch_size // per_microbatch
    if resolved < 1:
        raise ValueError("global_batch_size is smaller than one distributed microbatch")
    return resolved


def throughput_metrics(
    step_seconds: float,
    *,
    micro_batch_size: int,
    sequence_length: int,
    accumulation_steps: int,
    world_size: int,
) -> dict[str, float | int]:
    global_batch_size = micro_batch_size * accumulation_steps * world_size
    tokens_per_step = global_batch_size * sequence_length
    total_tokens_per_second = tokens_per_step / step_seconds
    return {
        "global_batch_size": global_batch_size,
        "tokens_per_step": tokens_per_step,
        "total_tokens_per_second": total_tokens_per_second,
        "tokens_per_second_per_gpu": total_tokens_per_second / world_size,
    }


def _token_bank(
    config: ArkConfig | SambaConfig,
    *,
    micro_batch_size: int,
    sequence_length: int,
    accumulation_steps: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return tuple(
        torch.randint(
            0,
            config.vocab_size,
            (micro_batch_size, sequence_length),
            device=device,
            generator=generator,
        )
        for _ in range(accumulation_steps)
    )


def _train_update(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    accelerator: Accelerator,
    variant: VariantSpec,
    token_bank: Sequence[torch.Tensor],
    clip_grad_norm: Optional[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    accumulation_steps = len(token_bank)
    main_loss = torch.zeros((), device=accelerator.device)
    aux_loss = torch.zeros((), device=accelerator.device)

    for index, input_ids in enumerate(token_bank):
        final_microbatch = index + 1 == accumulation_steps
        sync_context = nullcontext() if final_microbatch else accelerator.no_sync(model)
        with sync_context:
            outputs = model(
                input_ids=input_ids,
                labels=input_ids,
                **forward_kwargs(variant, final_microbatch=final_microbatch),
            )
            main_loss = main_loss + outputs.loss.detach() / accumulation_steps
            output_aux = getattr(outputs, "aux_loss", None)
            if output_aux is not None:
                aux_loss = aux_loss + output_aux.detach() / accumulation_steps
            accelerator.backward(combine_loss(outputs, accumulation_steps))

    if clip_grad_norm is not None:
        accelerator.clip_grad_norm_(model.parameters(), clip_grad_norm)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return main_loss, aux_loss


def _gather_max(accelerator: Accelerator, value: torch.Tensor) -> float:
    return float(accelerator.gather(value.reshape(1)).max().item())


def _gather_mean(accelerator: Accelerator, value: torch.Tensor) -> float:
    return float(accelerator.gather(value.reshape(1)).float().mean().item())


def _percentile(values: Sequence[float], q: float) -> float:
    return float(torch.tensor(values, dtype=torch.float64).quantile(q).item())


def benchmark_variant(
    *,
    variant: VariantSpec,
    shape: ModelShape,
    micro_batch_size: int,
    sequence_length: int,
    accumulation_steps: int,
    accelerator: Accelerator,
    warmup_updates: int,
    measured_updates: int,
    learning_rate: float,
    clip_grad_norm: Optional[float],
    compile_model: bool,
    seed: int,
    feature_map: str,
    flops_per_token: Optional[float],
) -> dict[str, Any]:
    # Every Ark path starts with identical parameter initialization. DDP then
    # verifies/broadcasts the same state across ranks during prepare().
    torch.manual_seed(seed)
    config = build_config(
        variant,
        shape,
        feature_map=feature_map,
    )
    model = build_model(config)
    if isinstance(model, ArkForCausalLM):
        for layer in model.model.layers:
            layer.attn.set_metrics_enabled(router_stats=False)
    layout = full_model_layout(model)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    model = model.float()
    check_weights(model, training=True)
    if accelerator.mixed_precision != "bf16":
        raise ValueError("Training benchmark requires BF16 autocast")
    if compile_model:
        model = torch.compile(model)

    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused=True,
    )
    scheduler = LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    token_seed = seed + 100_003 * accelerator.process_index + 97 * micro_batch_size + sequence_length
    tokens = _token_bank(
        config,
        micro_batch_size=micro_batch_size,
        sequence_length=sequence_length,
        accumulation_steps=accumulation_steps,
        device=accelerator.device,
        seed=token_seed,
    )
    torch.manual_seed(seed + 17 + accelerator.process_index)
    optimizer.zero_grad(set_to_none=True)

    with torch.cuda.nvtx.range(f"{variant.name}:warmup"):
        for _ in range(warmup_updates):
            _train_update(
                model,
                optimizer,
                scheduler,
                accelerator,
                variant,
                tokens,
                clip_grad_norm,
            )
    accelerator.wait_for_everyone()
    torch.cuda.synchronize(accelerator.device)
    torch.cuda.reset_peak_memory_stats(accelerator.device)

    local_step_seconds: list[float] = []
    main_losses: list[float] = []
    aux_losses: list[float] = []
    linear_fractions: list[float] = []
    with torch.cuda.nvtx.range(f"{variant.name}:measured"):
        for _ in range(measured_updates):
            start = time.perf_counter()
            main_loss, aux_loss = _train_update(
                model,
                optimizer,
                scheduler,
                accelerator,
                variant,
                tokens,
                clip_grad_norm,
            )
            torch.cuda.synchronize(accelerator.device)
            local_step_seconds.append(time.perf_counter() - start)
            main_losses.append(_gather_mean(accelerator, main_loss))
            aux_losses.append(_gather_mean(accelerator, aux_loss))

            unwrapped = accelerator.unwrap_model(model)
            if hasattr(unwrapped, "_orig_mod"):
                unwrapped = unwrapped._orig_mod
            if variant.model_type == "ark":
                fraction = unwrapped.model._last_global_linear_frac.detach().float()
                linear_fractions.append(_gather_mean(accelerator, fraction))

    gathered_times = accelerator.gather(
        torch.tensor(local_step_seconds, device=accelerator.device, dtype=torch.float64)
    ).reshape(accelerator.num_processes, measured_updates)
    max_rank_times = gathered_times.max(dim=0).values.cpu().tolist()
    peak_memory_gib = _gather_max(
        accelerator,
        torch.tensor(
            torch.cuda.max_memory_allocated(accelerator.device) / 2**30,
            device=accelerator.device,
        ),
    )
    median_seconds = statistics.median(max_rank_times)
    metrics = throughput_metrics(
        median_seconds,
        micro_batch_size=micro_batch_size,
        sequence_length=sequence_length,
        accumulation_steps=accumulation_steps,
        world_size=accelerator.num_processes,
    )
    tokens_per_second_per_gpu = float(metrics["tokens_per_second_per_gpu"])

    result: dict[str, Any] = {
        "record_type": "result",
        "weight_storage_dtype": "float32",
        "autocast_dtype": "bfloat16",
        "model": variant.name,
        "model_type": variant.model_type,
        "router_threshold": variant.router_threshold,
        "measured_linear_fraction": (
            statistics.median(linear_fractions) if linear_fractions else None
        ),
        "hidden_size": shape.hidden_size,
        "config": config.to_diff_dict(),
        "parameters": parameter_count,
        "trainable_parameters": trainable_parameter_count,
        **layout,
        "world_size": accelerator.num_processes,
        "micro_batch_size": micro_batch_size,
        "accumulation_steps": accumulation_steps,
        "sequence_length": sequence_length,
        **metrics,
        "median_step_seconds": median_seconds,
        "p10_step_seconds": _percentile(max_rank_times, 0.10),
        "p90_step_seconds": _percentile(max_rank_times, 0.90),
        "step_seconds_samples": max_rank_times,
        "peak_memory_gib": peak_memory_gib,
        "main_loss": statistics.mean(main_losses),
        "aux_loss": statistics.mean(aux_losses),
        "total_loss": statistics.mean(main_losses) + statistics.mean(aux_losses),
        "tflops_per_gpu": (
            flops_per_token * tokens_per_second_per_gpu / 1e12
            if flops_per_token is not None
            else None
        ),
    }

    del tokens
    model, optimizer, scheduler = accelerator.free_memory(model, optimizer, scheduler)
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    accelerator.wait_for_everyone()
    return result


def format_comparison_table(results: Sequence[dict[str, Any]]) -> str:
    ark_result = next(
        (result for result in results if result["model_type"] == "ark"),
        None,
    )
    ark_throughput = (
        float(ark_result["tokens_per_second_per_gpu"])
        if ark_result is not None
        else None
    )
    ark_baseline = (
        f'vs Ark {float(ark_result["router_threshold"]):.2f}'
        if ark_result is not None and ark_result["router_threshold"] is not None
        else "vs Ark"
    )
    headers = [
        "Model",
        "router_threshold",
        "Parameters",
        "Step time",
        "Total tokens/s",
        "Tokens/s/GPU",
        ark_baseline,
        "Peak GiB",
        "Linear fraction",
    ]
    rows: list[list[str]] = []
    for result in results:
        throughput = float(result["tokens_per_second_per_gpu"])
        speedup = throughput / ark_throughput if ark_throughput is not None else None
        linear_fraction = result["measured_linear_fraction"]
        rows.append([
            "Ark" if result["model_type"] == "ark" else "Hybrid Mamba2",
            (
                f'{float(result["router_threshold"]):.2f}'
                if result["router_threshold"] is not None
                else "—"
            ),
            f'{int(result["parameters"]):,}',
            f'{float(result["median_step_seconds"]):.3f} s',
            f'{float(result["total_tokens_per_second"]):,.0f}',
            f'{throughput:,.0f}',
            f'{speedup:.3f}x' if speedup is not None else "—",
            f'{float(result["peak_memory_gib"]):.2f}',
            f'{float(linear_fraction):.3f}' if linear_fraction is not None else "—",
        ])

    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]

    def render(row: Sequence[str]) -> str:
        return "| " + " | ".join(
            value.ljust(widths[index]) for index, value in enumerate(row)
        ) + " |"

    divider = "|" + "|".join("-" * (width + 2) for width in widths) + "|"
    return "\n".join((render(headers), divider, *(render(row) for row in rows)))


def _require_fast_mamba() -> None:
    from fla.layers import mamba2 as mamba2_layer

    if mamba2_layer.mamba_split_conv1d_scan_combined is None:
        raise RuntimeError(
            "hybrid_mamba2 requires the optimized mamba-ssm training kernels; "
            "a reference fallback would make the comparison meaningless"
        )


def run_comparison(
    variants: Sequence[VariantSpec],
    shape: ModelShape,
    settings: TrainingSettings,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if settings.warmup_updates < 1 or settings.measured_updates < 1:
        raise ValueError("warmup and measured update counts must be positive")

    ddp = DistributedDataParallelKwargs(
        broadcast_buffers=False,
        find_unused_parameters=False,
    )
    accelerator = Accelerator(
        mixed_precision="bf16",
        kwargs_handlers=[ddp],
    )
    if any(variant.model_type == "hybrid_mamba2" for variant in variants):
        _require_fast_mamba()

    results: list[dict[str, Any]] = []
    for variant in variants:
        if accelerator.is_main_process:
            print(f"Benchmarking {variant.name}...", flush=True)
        result = benchmark_variant(
            variant=variant,
            shape=shape,
            micro_batch_size=settings.micro_batch_size,
            sequence_length=settings.sequence_length,
            accumulation_steps=settings.accumulation_steps,
            accelerator=accelerator,
            warmup_updates=settings.warmup_updates,
            measured_updates=settings.measured_updates,
            learning_rate=settings.learning_rate,
            clip_grad_norm=settings.clip_grad_norm,
            compile_model=settings.compile_model,
            seed=settings.seed,
            feature_map=settings.feature_map,
            flops_per_token=None,
        )
        results.append(result)

    if accelerator.is_main_process:
        effective_global_batch = (
            settings.micro_batch_size
            * settings.accumulation_steps
            * accelerator.num_processes
        )
        print()
        print(
            f"{torch.cuda.get_device_name(accelerator.device)} | "
            f"{accelerator.num_processes} GPU(s) | "
            f"GBS {effective_global_batch} | "
            f"sequence {settings.sequence_length}"
        )
        print(format_comparison_table(results))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    models = (
        VariantSpec("hybrid_mamba2"),
        VariantSpec("ark", router_threshold=1.0),
    )
    model_shape = ModelShape()
    training = TrainingSettings()
    run_comparison(models, model_shape, training)
