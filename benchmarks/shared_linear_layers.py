"""Alternate complete Attention/GLA operations against pinned pre-migration code.

Includes input/output projections, gating, attention and requested gradients.
Reports layer latency, not full language-model throughput. Keep --output outside
this repository; raw measurements are local artifacts.
"""
import argparse
import json
import inspect
import statistics
import subprocess
from pathlib import Path

import torch
import torch._functorch.config
import triton

from benchmarks.ark_projection_baseline import _load, load_baseline_linear
from fla.layers.attn import Attention
from fla.layers.gla import GatedLinearAttention

REF = "5eaecb9323dfe384ba1d5864ff9f57b8895c3226"


def baseline_layer(kind, ref=REF):
    module = load_baseline_linear(ref)
    filename = "attn" if kind == "attention" else "gla"
    source = subprocess.check_output(["git", "show", ref + ":fla/layers/" + filename + ".py"], text=True)
    source = source.replace("from fla.modules.linear import", "from " + module.__name__ + " import")
    # The pinned Attention source predates removal of the optional diagnostics.
    # Remove that disabled instrumentation so it needs no deleted collector.
    marker = "        from fla.models.ark.stats import QKStats"
    if marker in source:
        start = source.index(marker)
        end = source.index("    def _sdpa_attention(", start)
        source = source[:start] + source[end:]
        source = source.replace("        if self.training and self.qk_stats.enabled:\n            self._update_qk_stats(q, k)\n", "")
        source = source.replace("        self._update_qk_stats(q, k)\n", "")
    loaded = _load("linear_benchmark_" + filename + "_" + ref[:8], source)
    return loaded.Attention if kind == "attention" else loaded.GatedLinearAttention


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--baseline-ref", default=REF)
    parser.add_argument("--same-storage", action="store_true",
                        help="Share read-only parameters for comparisons with the native Linear hierarchy")
    parser.add_argument("--same-layer", action="store_true",
                        help="Use one identical outer layer class to isolate Linear implementation costs")
    parser.add_argument("--shapes", default="1x1,4x1,1x128,4x128,1x2048,4x2048")
    parser.add_argument("--modes", nargs="+", default=["eager", "cudagraph"])
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch._functorch.config.backward_pass_autocast = "off"
    records = []
    for kind, current in (("attention", Attention), ("gla", GatedLinearAttention)):
        previous = baseline_layer(kind, args.baseline_ref)
        if args.same_layer and inspect.getsource(previous) != inspect.getsource(current):
            raise ValueError("--same-layer requires identical outer layer implementations")
        for scale, width, heads in (("400M", 1024, 16), ("2B", 2560, 20)):
            for training in (False, True):
                dtype = torch.float32 if training else torch.bfloat16
                kwargs = dict(hidden_size=width, num_heads=heads, num_kv_heads=4, layer_idx=0)
                kwargs.update(dict(use_rope=False) if kind == "attention" else dict(use_short_conv=False))
                old = previous(**kwargs).cuda().to(dtype).train(training)
                if args.same_layer:
                    old.__class__ = current
                new = current(**kwargs).cuda().to(dtype).train(training)
                state = dict(old.state_dict())
                if "input_proj.q_proj.weight" not in state:
                    for name, child in new.input_proj.named_children():
                        source = "gk_proj.0" if name == "gk_down" else name
                        for suffix in child.state_dict():
                            state["input_proj." + name + "." + suffix] = state.pop(source + "." + suffix)
                    state["o_proj.output.weight"] = state.pop("o_proj.weight")
                    if kind == "gla":
                        for suffix in new.gk_proj.output.state_dict():
                            state["gk_proj.output." + suffix] = state.pop("gk_proj.1." + suffix)
                new.load_state_dict(state)
                if args.same_storage:
                    if tuple(old.state_dict()) != tuple(new.state_dict()):
                        raise ValueError("--same-storage requires the native Linear checkpoint hierarchy")
                    # Benchmark-only: both implementations read identical addresses.
                    # No optimizer updates or checkpoint loads occur during timing.
                    for name, parameter in new.named_parameters():
                        parent, _, leaf = name.rpartition(".")
                        old.get_submodule(parent)._parameters[leaf] = parameter
                    for name, module in new.named_modules():
                        if hasattr(module, "_packed_weight"):
                            previous_module = old.get_submodule(name)
                            previous_module._packed_weight = module._packed_weight
                            previous_module._packed_bias = module._packed_bias
                for shape in args.shapes.split(","):
                    batch, tokens = map(int, shape.split("x"))
                    x = torch.randn(batch, tokens, width, device="cuda", dtype=dtype, requires_grad=training)
                    def step(model, compiled=None):
                        with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
                            y = model(x)[0] if compiled is None else compiled()
                        if training:
                            return torch.autograd.grad(y, (x, *model.parameters()), torch.ones_like(y), allow_unused=True)
                        return y
                    calls = [lambda: step(old), lambda: step(new)]
                    for call in calls:
                        for _ in range(10):
                            call()
                    for mode in args.modes:
                        compiled = []
                        active = calls
                        if "compile" in mode:
                            torch.compiler.reset()
                            compiled = [torch.compile(lambda model=model: model(x)[0],
                                        fullgraph="fullgraph" in mode, dynamic=False,
                                        options={"triton.cudagraphs": False}) for model in (old, new)]
                            active = [lambda model=model, call=call: step(model, call)
                                      for model, call in zip((old, new), compiled)]
                            for call in active:
                                for _ in range(3):
                                    call()
                        graphs = []
                        if "cudagraph" in mode:
                            for call in active:
                                graph = torch.cuda.CUDAGraph()
                                stream = torch.cuda.Stream()
                                stream.wait_stream(torch.cuda.current_stream())
                                with torch.cuda.stream(stream):
                                    for _ in range(3):
                                        call()
                                    with torch.cuda.graph(graph, stream=stream):
                                        captured = call()
                                torch.cuda.current_stream().wait_stream(stream)
                                graphs.append((graph, captured))
                            active = [graph.replay for graph, _ in graphs]
                        samples = [[], []]
                        for trial in range(args.trials):
                            for i in ((0, 1) if trial % 2 == 0 else (1, 0)):
                                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                start.record()
                                for _ in range(args.repetitions):
                                    active[i]()
                                end.record()
                                end.synchronize()
                                samples[i].append(start.elapsed_time(end) / args.repetitions)
                        latencies = [statistics.median(v) for v in samples]
                        row = dict(kind=kind, scale=scale, training=training, batch=batch, tokens=tokens,
                                   dtype=str(dtype), stride=list(x.stride()), mode=mode,
                                   baseline_ms=latencies[0], candidate_ms=latencies[1],
                                   latency_ratio=latencies[1]/latencies[0], samples_ms=samples)
                        records.append(row)
                        print(json.dumps(row), flush=True)
                    del x, calls
                del old, new
    Path(args.output).write_text(json.dumps(dict(baseline=args.baseline_ref, same_storage=args.same_storage, same_layer=args.same_layer,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__, measurements=records), indent=2))


if __name__ == "__main__":
    main()
