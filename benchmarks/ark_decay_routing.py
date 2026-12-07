"""Measure complete decay/routing production against the previous fused operation.

Keep --output outside the repository. Layer timings are reported separately by
ark_packed_linear.py; this isolates the cost of the ownership change first.
The 400M and 2B configurations both use four heads here, so this component
benchmark measures that shape once and does not claim separate model coverage.
"""
import argparse
import json
import statistics
import subprocess
from pathlib import Path

import torch
import triton

from benchmarks.ark_projection_baseline import _load
from fla.ops.ark.routing import routing_masks_from_logits
from fla.ops.utils.decay import scaled_log_sigmoid, log_decay_prefix
from fla.ops.utils.cumsum import chunk_global_cumsum_autograd

REF = "5eaecb9323dfe384ba1d5864ff9f57b8895c3226"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--prefix", action="store_true", help="Include decay prefix consumer and its gradients")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--repetitions", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = subprocess.check_output(["git", "show", REF + ":fla/ops/ark/projection_postprocessing.py"], text=True)
    baseline = _load("ark_decay_baseline_" + REF[:8], source)
    results = []
    for heads in (4,):
        for batch in (1, 4):
            for tokens in (1, 128, 2048):
                for training in (False, True):
                    raw = torch.randn(batch, tokens, heads, device="cuda", dtype=torch.bfloat16, requires_grad=training)
                    logits = torch.randn(batch, tokens, 4, device="cuda", dtype=torch.bfloat16)
                    def old():
                        outputs = (baseline.prefill_postprocess(raw, logits, 4., .5) if args.prefix or training or tokens != 1
                                   else baseline.decode_decay_routing(raw, logits, 4., .5, heads))
                        return (*outputs, chunk_global_cumsum_autograd(outputs[0])) if args.prefix else outputs
                    def new():
                        if args.prefix:
                            decay, prefix = log_decay_prefix(raw, 4.)
                        else:
                            decay = scaled_log_sigmoid(raw, 4., is_decode=tokens == 1 and not training)
                        _, soft, linear = routing_masks_from_logits(logits, .5, heads, return_scores=False)
                        return (decay, soft, linear, prefix) if args.prefix else (decay, soft, linear)
                    def step(fn):
                        with torch.set_grad_enabled(training):
                            outputs = fn()
                        if training:
                            differentiable = (outputs[0], outputs[-1]) if args.prefix else (outputs[0],)
                            return outputs, torch.autograd.grad(differentiable, raw, tuple(torch.ones_like(x) for x in differentiable))
                        return outputs
                    with torch.set_grad_enabled(training):
                        a, b = old(), new()
                        torch.testing.assert_close(a[0], b[0], rtol=1e-6, atol=1e-7)
                        assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
                        if args.prefix:
                            torch.testing.assert_close(a[-1], b[-1], rtol=0, atol=0)
                        if training:
                            aa = (a[0], a[-1]) if args.prefix else (a[0],)
                            bb = (b[0], b[-1]) if args.prefix else (b[0],)
                            ga = torch.autograd.grad(aa, raw, tuple(torch.ones_like(x) for x in aa))[0]
                            gb = torch.autograd.grad(bb, raw, tuple(torch.ones_like(x) for x in bb))[0]
                            torch.testing.assert_close(ga, gb, rtol=0, atol=0)
                    del a, b
                    if training:
                        del aa, bb
                    for mode in ("eager", "cudagraph"):
                        calls = [lambda: step(old), lambda: step(new)]
                        for call in calls:
                            for _ in range(10):
                                call()
                        graphs = []
                        if mode == "cudagraph":
                            for call in calls:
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
                            calls = [graph.replay for graph, _ in graphs]
                        samples = [[], []]
                        for trial in range(args.trials):
                            for i in ((0, 1) if trial % 2 == 0 else (1, 0)):
                                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                start.record()
                                for _ in range(args.repetitions):
                                    calls[i]()
                                end.record()
                                end.synchronize()
                                samples[i].append(start.elapsed_time(end) / args.repetitions)
                        times = [statistics.median(sample) for sample in samples]
                        result = dict(heads=heads, batch=batch, tokens=tokens, training=training, mode=mode,
                                      baseline_ms=times[0], candidate_ms=times[1], latency_ratio=times[1] / times[0],
                                      samples_ms=samples, dtype=str(raw.dtype), stride=list(raw.stride()))
                        print(json.dumps(result), flush=True)
                        results.append(result)
    Path(args.output).write_text(json.dumps(dict(baseline=REF, gpu=torch.cuda.get_device_name(),
        torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__, measurements=results), indent=2))


if __name__ == "__main__":
    main()
