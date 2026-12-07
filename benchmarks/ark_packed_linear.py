"""Alternating complete Ark projection timings against a checked-out baseline.

Run with --baseline-projections pointing to main's fla/ops/ark/projections.py.
Includes router, LoRA, output preparation, casts, and training parameter gradients.
Use --scope layer to include attention, output and auxiliary-loss work.
Use --scope output to compare the complete output projection owner, including
casts and gradients, against its former direct operation. No scope measures an
entire multilayer language model.
"""
import argparse
import inspect
import hashlib
from pathlib import Path
import json
import statistics
import sys

import torch
import triton
import torch._functorch.config

from fla.layers.ark import Ark
from benchmarks.ark_projection_baseline import load_baseline_ark, load_projections
from fla.models.ark.configuration_ark import ArkConfig
from fla.ops.ark.projections import project_ark
from fla.modules.linear import project_linear
from tests.precision_policy import get_precision_policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-projections", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--disable-baseline-pair", action="store_true",
                        help="Compare the retained narrow pair against ordinary Linear calls")
    parser.add_argument("--baseline-packed-projections", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--candidate-packed-projections", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--regimes", nargs="+", choices=("inference", "training"),
                        default=["inference", "training"])
    parser.add_argument("--modes", nargs="+", default=["eager", "cudagraph"],
                        choices=["eager", "cudagraph", "compile", "compile_cudagraph",
                                 "fullgraph_compile", "fullgraph_compile_cudagraph"])
    parser.add_argument("--shapes", default="1x128,4x128,1x2048,4x2048")
    parser.add_argument("--scope", choices=("projection", "layer", "output"), default="projection")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--repetitions", type=int, default=25)
    parser.add_argument("--profile-output", help="Optional CPU/CUDA operator tables; outside timing")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch._functorch.config.backward_pass_autocast = "off"
    shapes = [tuple(map(int, shape.split("x"))) for shape in args.shapes.split(",")]
    profiles = []
    baseline = load_projections(args.baseline_projections)
    BaselineArk = load_baseline_ark()
    if args.disable_baseline_pair:
        baseline.fused_decay_router_projection = lambda *args: None
    torch.manual_seed(123)
    records = []
    policy = get_precision_policy("baseline-budget")
    for scale, filename in (
        ("400M", "configs/ark_400M_lora0.json"),
        ("2B", "configs/ark_2B_lora64.json"),
    ):
        config = ArkConfig(**json.load(open(filename)))
        kwargs = {name: getattr(config, name) for name in inspect.signature(Ark).parameters if hasattr(config, name)}
        kwargs["layer_idx"] = 0
        # Only the pinned historical fixture still takes the old string API.
        baseline_kwargs = {key: value for key, value in kwargs.items() if key != "packed_projections"}
        for regime in args.regimes:
            training = regime == "training"
            dtype = torch.float32 if training else torch.bfloat16
            old = BaselineArk(**{**baseline_kwargs, "projection_type": "packed" if args.baseline_packed_projections else "linear"}).cuda().to(dtype).train(training)
            new = Ark(**{**kwargs, "packed_projections": args.candidate_packed_projections}).cuda().to(dtype).train(training)
            # Match the historical fixture explicitly; production loading uses
            # only native registered names and does not translate old keys.
            state = dict(old.state_dict())
            for name, module in new.input_proj.named_children():
                alias = {"q_feature_preactivation": "q_lora_proj", "k_feature_preactivation": "k_lora_proj"}.get(name, name)
                for suffix in module.state_dict():
                    state["input_proj." + name + "." + suffix] = state.pop(alias + "." + suffix)
            state["o_proj.output.weight"] = state.pop("o_proj.weight")
            new.load_state_dict(state)
            old.set_metrics_enabled(router_stats=False)
            new.set_metrics_enabled(router_stats=False)
            for batch, tokens in shapes:
                x = torch.randn(batch, tokens, old.value_dim if args.scope == "output" else config.hidden_size, device="cuda", dtype=dtype, requires_grad=training)
                with torch.no_grad():
                    # The independent FP64 oracle uses ordinary modules even
                    # when the timed baseline is an owned packed projection.
                    reference = BaselineArk(**{**baseline_kwargs, "projection_type": "linear"}).cuda().double().train(training)
                    reference.load_state_dict(old.state_dict())
                    if args.scope == "output":
                        expected = (torch.nn.functional.linear(x.double(), reference.o_proj.weight),)
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
                            before = (project_linear(old.o_proj, x, output_fp32=True),)
                            after = (new.o_proj(x)["output"],)
                    else:
                        expected = baseline.project_ark(reference, x.double())
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
                            before = baseline.project_ark(old, x)
                            after = project_ark(new, x)
                    for candidate, base, target in zip(after, before, expected):
                        if candidate is not None:
                            policy.assert_close(candidate.double(), target, baseline=base.double(), kind="forward")
                    del reference, expected, before, after
                samples = torch.arange(min(config.num_aux_queries, tokens), device="cuda").expand(1, batch, -1)
                def evaluate(layer, function):
                    if args.scope == "output":
                        return ((layer.o_proj(x)["output"],)
                                if layer is new else (project_linear(layer.o_proj, x, output_fp32=True),))
                    if args.scope == "projection":
                        return function(layer, x)
                    # Select the checked-out projection implementation at the
                    # layer boundary; all attention/output/auxiliary work is shared.
                    sys.modules[type(layer).__module__].project_ark = function
                    result = layer(x, use_cache=False, aux_idx_all=samples)
                    if training:
                        return result[0], result[3]["alignment"], result[3]["linear_sum"]
                    return (result[0],)
                if args.scope == "layer":
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
                        before = evaluate(old, baseline.project_ark)
                        after = evaluate(new, project_ark)
                    for candidate, base in zip(after, before):
                        policy.assert_close(candidate, base, baseline=base, kind="forward")
                output_gradient_inputs = {id(layer): (x, *layer.o_proj.parameters()) for layer in (old, new)}
                def step(layer, function, compiled=None):
                    with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
                        output = evaluate(layer, function) if compiled is None else compiled()
                    if training:
                        values = tuple(v for v in output if v is not None)
                        inputs = output_gradient_inputs[id(layer)] if args.scope == "output" else (x, *layer.parameters())
                        return torch.autograd.grad(values, inputs,
                                                   tuple(torch.ones_like(v) for v in values), allow_unused=True)
                    return output
                functions = (lambda: step(old, baseline.project_ark), lambda: step(new, project_ark))
                for fn in functions:
                    for _ in range(args.warmup):
                        fn()
                torch.cuda.synchronize()
                for mode in args.modes:
                    mode_functions = functions
                    if "compile" in mode:
                        if args.scope == "layer":
                            raise ValueError("compiled timing measures the projection or output scope")
                        torch._dynamo.reset()
                        forwards = tuple(torch.compile(
                            lambda layer=layer, function=function: evaluate(layer, function),
                            fullgraph=mode.startswith("fullgraph"), dynamic=False,
                        ) for layer, function in ((old, baseline.project_ark), (new, project_ark)))
                        mode_functions = tuple(
                            lambda layer=layer, function=function, compiled=compiled: step(layer, function, compiled)
                            for layer, function, compiled in zip((old, new), (baseline.project_ark, project_ark), forwards)
                        )
                        for fn in mode_functions:
                            for _ in range(args.warmup):
                                fn()
                        torch.cuda.synchronize()
                    graphs = []
                    if mode.endswith("cudagraph"):
                        for fn in mode_functions:
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                result = fn()
                            graphs.append((graph, result))
                        calls = tuple(g.replay for g, _ in graphs)
                    else:
                        calls = mode_functions
                    timings = [[], []]
                    for iteration in range(args.trials):
                        for index in ((0, 1) if iteration % 2 == 0 else (1, 0)):
                            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            start.record()
                            for _ in range(args.repetitions):
                                calls[index]()
                            end.record()
                            end.synchronize()
                            timings[index].append(start.elapsed_time(end) / args.repetitions)
                    medians = [statistics.median(values) for values in timings]
                    row = dict(scale=scale, hidden_size=config.hidden_size, training=training, batch=batch, tokens=tokens, mode=mode,
                               input_shape=list(x.shape), input_stride=list(x.stride()), storage_dtype=str(dtype),
                               autocast_dtype="torch.bfloat16" if training else None,
                               baseline_ms=medians[0], candidate_ms=medians[1], ratio=medians[0] / medians[1],
                               ranges_ms=[(min(v), max(v)) for v in timings], samples_ms=timings)
                    print(json.dumps(row), flush=True)
                    records.append(row)
                    del graphs
                if args.profile_output:
                    for label, fn in zip(("baseline", "candidate"), functions):
                        with torch.profiler.profile(activities=[
                            torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
                        ]) as profile:
                            for _ in range(3):
                                fn()
                            torch.cuda.synchronize()
                        profiles.append(f"{scale} training={training} batch={batch} tokens={tokens} {label}\n"
                                        + profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
            del old, new
    with open(args.output, "w") as handle:
        json.dump(dict(scope=args.scope, gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                       triton=triton.__version__, baseline=args.baseline_projections,
                       baseline_packed_projections=args.baseline_packed_projections,
                       candidate_packed_projections=args.candidate_packed_projections,
                       disable_baseline_pair=args.disable_baseline_pair,
                       baseline_sha256=hashlib.sha256(Path(args.baseline_projections).read_bytes()).hexdigest(),
                       warmup=args.warmup, trials=args.trials, repetitions=args.repetitions, measurements=records), handle, indent=2)

    if args.profile_output:
        Path(args.profile_output).write_text("\n\n".join(profiles))


if __name__ == "__main__":
    main()
