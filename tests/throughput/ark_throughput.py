"""Measure Ark forward/backward throughput across model and sequence shapes."""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

import torch


FLA_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FLA_ROOT))

from fla.models.ark.configuration_ark import ArkConfig  # noqa: E402
from fla.models.ark.modeling_ark import ArkForCausalLM  # noqa: E402


SEQUENCE_LENGTHS = (1024, 2048, 4096, 8192)
HIDDEN_SIZES = (2048, 2560, 3840)
TARGET_BUDGETS = (0.50, 0.85, 1.00)
BATCH_SIZES = (1, 2, 4, 8)
NUM_ARK_COMPONENTS = 12
WARMUP_STEPS = 2
MEASURED_STEPS = 5


def build_model(hidden_size: int) -> ArkForCausalLM:
    """Build a dense model with 12 Ark blocks."""

    config = ArkConfig(
        hidden_size=hidden_size,
        hidden_ratio=4,
        num_hidden_layers=NUM_ARK_COMPONENTS,
        num_heads=32,
        num_kv_heads=8,
        num_state_heads=8,
        head_qk_dim=64,
        head_v_dim=64,
        vocab_size=32000,
        feature_map="exp",
        qk_norm=True,
        alignment_weight=0.01,
        use_cache=False,
        tie_word_embeddings=False,
        fuse_cross_entropy=True,
    )
    model = ArkForCausalLM(config).to(device="cuda", dtype=torch.float32)
    model.train()

    if len(model.model.layers) != NUM_ARK_COMPONENTS:
        raise RuntimeError(f"expected {NUM_ARK_COMPONENTS} Ark components")

    return model


def train_step(model: ArkForCausalLM, input_ids: torch.Tensor) -> None:
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(
            input_ids=input_ids,
            labels=input_ids,
            use_cache=False,
            return_dict=True,
        )
        loss = output.loss
        if output.aux_loss is not None:
            loss = loss + output.aux_loss
    loss.backward()


def benchmark(
    model: ArkForCausalLM,
    batch_size: int,
    sequence_length: int,
) -> tuple[float, float, float, float]:
    input_ids = torch.randint(
        0,
        model.config.vocab_size,
        (batch_size, sequence_length),
        device="cuda",
    )

    for _ in range(WARMUP_STEPS):
        train_step(model, input_ids)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    elapsed_ms = []
    for _ in range(MEASURED_STEPS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        train_step(model, input_ids)
        end.record()
        end.synchronize()
        elapsed_ms.append(start.elapsed_time(end))

    median_ms = statistics.median(elapsed_ms)
    tokens_per_second = batch_size * sequence_length * 1000.0 / median_ms
    peak_memory_gib = torch.cuda.max_memory_allocated() / 2**30
    linear_fraction = float(model.model._last_global_linear_frac)
    return median_ms, tokens_per_second, peak_memory_gib, linear_fraction


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    torch.manual_seed(1234)
    print(f"device={torch.cuda.get_device_name(0)}")
    print(f"ark_components={NUM_ARK_COMPONENTS}")
    print(
        "hidden_size,parameters,target_budget,router_threshold,batch_size,"
        "sequence_length,median_ms,tokens_per_second,peak_memory_gib,linear_fraction"
    )

    for hidden_size in HIDDEN_SIZES:
        model = build_model(hidden_size)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        for target_budget in TARGET_BUDGETS:
            model.config.target_budget = target_budget
            for batch_size in BATCH_SIZES:
                for sequence_length in SEQUENCE_LENGTHS:
                    median_ms, tokens_per_second, peak_memory_gib, linear_fraction = benchmark(
                        model,
                        batch_size,
                        sequence_length,
                    )
                    print(
                        f"{hidden_size},{parameter_count},{target_budget:.2f},"
                        f"{model.config.router_threshold:.2f},{batch_size},{sequence_length},"
                        f"{median_ms:.3f},{tokens_per_second:.1f},{peak_memory_gib:.3f},"
                        f"{linear_fraction:.4f}"
                    )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
