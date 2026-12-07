"""Paired benchmark for strict log-feature Ark prefill.

This measures operators on supplied activations, not model weight storage.
Use benchmarks/ark_benchmark_training_throughput.py for FP32-weight/autocast training.

Run the same driver from a frozen baseline worktree and a treatment worktree:

    python benchmarks/ark_recurrent_prefill.py \
        --compare-baseline /path/to/baseline \
        --compare-treatment /path/to/treatment

The comparison mode starts a fresh process for each worktree so imports and
Triton compilation are isolated.  Timings cover the public prefill operator,
including its log-state blend, and use identical deterministic input recipes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch
import triton.testing


_SHAPES = {
    "400m": (2, 2048, 4, 4, 64, 64),
    "2b": (1, 2048, 4, 5, 128, 128),
}


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()


def _git_diff_sha256() -> str:
    diff = subprocess.check_output(["git", "diff", "HEAD", "--binary"])
    return hashlib.sha256(diff).hexdigest()


def _timed(
    fn,
    *,
    trials: int,
    warmup_ms: int,
    rep_ms: int,
) -> tuple[float, list[float]]:
    samples = [
        float(
            triton.testing.do_bench(
                fn,
                warmup=warmup_ms,
                rep=rep_ms,
                return_mode="median",
            )
        )
        for _ in range(trials)
    ]
    return float(statistics.median(samples)), samples


def _make_inputs(shape_name: str):
    B, T, HS, G, D, V = _SHAPES[shape_name]
    HQ = HS * G
    generator = torch.Generator(device="cuda").manual_seed(
        7301 + B + T + D
    )

    def randn(shape, *, dtype):
        return torch.randn(
            shape,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )

    q_log = (-4.0 * torch.rand(
        (B, T, HQ, D),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )).requires_grad_(True)
    k_log = (-4.0 * torch.rand(
        (B, T, HS, D),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )).requires_grad_(True)
    value = randn((B, T, HS, V), dtype=torch.bfloat16).requires_grad_(True)
    raw_gate = (-0.1 * torch.rand(
        (B, T, HS),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )).requires_grad_(True)
    route = (
        torch.rand(
            (B, T, HS),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
        > 0.5
    )
    route[:, 0] = True
    attention_mean = randn(
        (B, T, HQ, V),
        dtype=torch.bfloat16,
    ).requires_grad_(True)
    attention_log = (
        2.0 * randn((B, T, HQ), dtype=torch.float32)
    ).requires_grad_(True)
    upstream = randn((B, T, HQ, V), dtype=torch.bfloat16)
    leaves = (q_log, k_log, value, raw_gate, attention_mean, attention_log)
    return {
        "q_log": q_log,
        "k_log": k_log,
        "value": value,
        "raw_gate": raw_gate,
        "route": route,
        "attention_mean": attention_mean,
        "attention_log": attention_log,
        "upstream": upstream,
        "leaves": leaves,
        "scale": D**-0.5,
        "shape": {
            "name": shape_name,
            "B": B,
            "T": T,
            "HQ": HQ,
            "HS": HS,
            "D": D,
            "V": V,
            "storage_dtype": "bfloat16",
        },
    }


def _benchmark(args) -> None:
    from fla.ops.ark.log_state_recurrence.chunk import (normalized_ark_log_feature_prefill)

    records = []
    head = _git_head()
    diff_sha256 = _git_diff_sha256()
    for shape_name in args.shapes.split(","):
        inputs = _make_inputs(shape_name)

        def forward():
            return normalized_ark_log_feature_prefill(
                inputs["q_log"],
                inputs["k_log"],
                inputs["value"],
                inputs["raw_gate"],
                inputs["route"],
                inputs["attention_mean"],
                inputs["attention_log"],
                scale=inputs["scale"],
            )

        def forward_backward():
            for leaf in inputs["leaves"]:
                leaf.grad = None
            output = forward()
            torch.autograd.backward(output, inputs["upstream"])

        for metric, fn in (
            ("forward", lambda: forward()),
            ("forward_backward", forward_backward),
        ):
            value, samples = _timed(
                fn,
                trials=args.trials,
                warmup_ms=args.warmup_ms,
                rep_ms=args.rep_ms,
            )
            record = {
                "implementation": args.implementation,
                "slurm_procid": os.environ.get("SLURM_PROCID"),
                "git_head": head,
                "git_diff_sha256": diff_sha256,
                "gpu": torch.cuda.get_device_name(),
                "shape": inputs["shape"],
                "metric": metric,
                "median_ms": value,
                "trial_medians_ms": samples,
                "trials": args.trials,
                "warmup_ms": args.warmup_ms,
                "rep_ms": args.rep_ms,
            }
            records.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)

        for leaf in inputs["leaves"]:
            leaf.grad = None
        torch.cuda.empty_cache()

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(records, indent=2, sort_keys=True) + "\n"
        )


def _compare(args) -> None:
    if args.compare_baseline is None or args.compare_treatment is None:
        raise ValueError("comparison mode requires both worktrees")
    script = Path(__file__).resolve()
    worktrees = [
        ("baseline", args.compare_baseline.resolve()),
        ("treatment", args.compare_treatment.resolve()),
    ]
    treatment_first = args.comparison_order == "treatment-first"
    if args.comparison_order == "alternating":
        treatment_first = int(os.environ.get("SLURM_PROCID", "0")) % 2 == 1
    if treatment_first:
        worktrees.reverse()
    for label, worktree in worktrees:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(worktree)
        command = [
            sys.executable,
            "-u",
            str(script),
            "--implementation",
            label,
            "--shapes",
            args.shapes,
            "--trials",
            str(args.trials),
            "--warmup-ms",
            str(args.warmup_ms),
            "--rep-ms",
            str(args.rep_ms),
        ]
        subprocess.run(
            command,
            cwd=worktree,
            env=environment,
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--implementation")
    parser.add_argument("--shapes", default="400m,2b")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--warmup-ms", type=int, default=250)
    parser.add_argument("--rep-ms", type=int, default=1000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-baseline", type=Path)
    parser.add_argument("--compare-treatment", type=Path)
    parser.add_argument(
        "--comparison-order",
        choices=("baseline-first", "treatment-first", "alternating"),
        default="alternating",
    )
    args = parser.parse_args()

    unknown_shapes = set(args.shapes.split(",")) - set(_SHAPES)
    if unknown_shapes:
        raise ValueError(f"unknown shapes: {sorted(unknown_shapes)}")
    if args.compare_baseline is not None or args.compare_treatment is not None:
        _compare(args)
        return
    if args.implementation is None:
        raise ValueError("--implementation is required outside comparison mode")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    _benchmark(args)


if __name__ == "__main__":
    main()
