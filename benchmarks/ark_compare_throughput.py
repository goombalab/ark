"""Complete-model, alternating main/PR timing under Ark's storage contract.

Workers import independent source trees. No baseline kernels or cache methods
are replaced. FP32-state timings are comparable; BF16 state is candidate-only
when the baseline does not support it. Warmup/compilation and model construction
are excluded. Prefill includes allocation, cache initialization, head and argmax;
decode includes the full model/head/argmax; training includes loss and auxiliary
loss, with separate forward/backward CUDA events and complete-step wall time.
Decode trials restore the warmed cache in place before timing; reset copies and
their synchronization are excluded from the eight-token decode measurement.
"""
from __future__ import annotations
import argparse
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

PREFIX = 'ARK_TIMING '


def snapshot_decode_cache(cache):
    """Capture a warmed cache and return an in-place, untimed trial reset.

    Keep tensor addresses and aliases used by CUDA graphs. Capture-mode flags
    remain live; only the host token count and tensor contents are rewound.
    """
    import torch

    snapshots = []
    visited = set()

    def remember(value):
        if id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, torch.Tensor):
            snapshots.append((value, value.clone()))
        elif isinstance(value, dict):
            for item in value.values():
                remember(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                remember(item)
        elif hasattr(value, "__dict__"):
            remember(vars(value))

    remember(cache)
    seen_tokens = cache._seen_tokens

    @torch.no_grad()
    def restore():
        for target, saved in snapshots:
            target.copy_(saved)
        cache._seen_tokens = seen_tokens

    return restore


def worker(root, case):
    # Keep both revisions on the same GPU-local CPU; migration across NUMA
    # nodes otherwise dominates Python dispatch and allocation measurements.
    gpu = int(os.environ['CUDA_VISIBLE_DEVICES'])
    topology = subprocess.check_output(['nvidia-smi', 'topo', '-m'], text=True)
    affinity = next(line.split()[-3] for line in topology.splitlines()
                    if line.startswith(f'GPU{gpu}\t'))
    local = []
    for part in affinity.split(','):
        ends = part.split('-')
        local.extend(range(int(ends[0]), int(ends[-1]) + 1))
    allowed = sorted(set(local) & os.sched_getaffinity(0))
    cpu = allowed[(8 + 4 * (gpu % 4)) % len(allowed)]
    os.sched_setaffinity(0, {cpu})
    sys.path.insert(0, str(Path(root).resolve()))
    import torch
    from fla.models.ark.configuration_ark import ArkConfig
    from fla.models.ark.modeling_ark import ArkForCausalLM
    from fla.models.ark.ark_cache import StaticArkCache
    from benchmarks.prefill_routing import StaticPrefillRouting
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    path = ('configs/ark_400M_lora0.json'
            if case['scale'] == '400M' else 'configs/ark_2B_lora64.json')
    # Use the driver's config for both revisions; historical trees may use
    # older filenames. Source imports still come from each worker's root.
    config = json.loads((Path(__file__).resolve().parents[1] / path).read_text())
    if case.get('backend', 'log_state_gla') != 'log_state_gla':
        raise ValueError('Ark comparisons now support only log_state_gla')
    config.pop('algorithm_path', None)
    config.pop('recurrent_backend', None)
    config_parameters = inspect.signature(ArkConfig.__init__).parameters
    for selector in ('recurrent_backend', 'algorithm_path'):
        if selector in config_parameters:
            config[selector] = 'log_state_gla'
            break
    supports_state_dtype = 'recurrent_state_dtype' in config_parameters
    if not supports_state_dtype and case['state_dtype'] != 'float32':
        raise ValueError('baseline has no configurable BF16 state; do not synthesize a baseline')
    if supports_state_dtype:
        config['recurrent_state_dtype'] = case['state_dtype']
    config.update(feature_map=case['feature'], router_threshold=1-case['retention'],
                  max_position_embeddings=case['length'] + 2048)
    if 'layers' in case:
        config['num_hidden_layers'] = case['layers']
    if case.get('nope'):
        config['use_nope'] = True
    train = case['phase'] == 'train'
    model = ArkForCausalLM(ArkConfig(**config)).to(device='cuda', dtype=torch.float32 if train else torch.bfloat16)
    model.train(train)
    for layer in model.model.layers:
        layer.attn.set_metrics_enabled(router_stats=False)
    routing = StaticPrefillRouting(model, case['batch'], case['length'], 4321)
    gen = torch.Generator(device='cuda').manual_seed(7654)
    ids = torch.randint(config['vocab_size'], (case['batch'], case['length']), device='cuda', generator=gen)
    token = ids[:, :1].contiguous()
    capacity = case['length'] + (1024 if case['batch'] == 512 else 2048)
    expected_state = getattr(torch, case['state_dtype'])

    def make_cache():
        return StaticArkCache(model.config, case['batch'], capacity, torch.device('cuda'), torch.bfloat16)

    def validate_storage(cache=None):
        assert all(p.dtype == (torch.float32 if train else torch.bfloat16) for p in model.parameters())
        if cache is not None:
            for state in cache.states:
                assert state._k.dtype == state._v.dtype == torch.bfloat16
                assert all(x.dtype == expected_state for x in state.recurrent_state)

    def train_once():
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.zero_grad(set_to_none=True)
        begin, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        begin.record()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = model(input_ids=ids, labels=ids, use_cache=False, return_dict=True)
            loss = result.loss
            if result.aux_loss is not None:
                loss = loss + result.aux_loss
        middle.record()
        loss.backward()
        end.record(); end.synchronize()
        elapsed = (time.perf_counter()-start)*1000
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite training loss')
        return dict(forward_ms=begin.elapsed_time(middle), backward_ms=middle.elapsed_time(end), total_ms=elapsed)

    def prefill_once():
        torch.cuda.synchronize()
        start = time.perf_counter()
        cache = make_cache()
        result = model(input_ids=ids, past_key_values=cache, use_cache=True, return_dict=True, logits_to_keep=1)
        selected = result.logits[:, -1].argmax(-1)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-start)*1000
        return dict(total_ms=elapsed), cache, selected

    mode = torch.enable_grad() if train else torch.inference_mode()
    with mode:
        if train:
            for _ in range(3): train_once()
            validate_storage()
            # Idle training workers must not consume a second model's VRAM.
            # Transfers and allocator warmups happen outside each timed block.
            model.zero_grad(set_to_none=True)
            model.cpu(); torch.cuda.empty_cache()
        else:
            for _ in range(2):
                _, cache, _ = prefill_once()
                validate_storage(cache)
                del cache
        graph = None
        if case['phase'] == 'decode':
            _, cache, _ = prefill_once()
            def step():
                return model(input_ids=token, past_key_values=cache, use_cache=True,
                             return_dict=True, logits_to_keep=1).logits[:, -1].argmax(-1)
            for _ in range(3): step()
            torch.cuda.synchronize()
            if case['execution'] == 'graph':
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = step()
                graph.replay(); torch.cuda.synchronize()
            validate_storage(cache)
            restore_decode_cache = snapshot_decode_cache(cache)
        torch.cuda.empty_cache()
        print(PREFIX + json.dumps(dict(ready=True, case=case, gpu=torch.cuda.get_device_name(),
             torch=torch.__version__, cuda=torch.version.cuda, triton=__import__('triton').__version__,
             cpu_affinity=sorted(os.sched_getaffinity(0)), cache_capacity=capacity,
             parameters=sum(p.numel() for p in model.parameters()))), flush=True)
        for line in sys.stdin:
            command = json.loads(line)
            if command.get('stop'): break
            if train:
                model.cuda()
                # Rebuild the steady-state allocator pool after offloading.
                # One step still leaves cudaMalloc calls in the next step.
                for _ in range(3):
                    train_once()
                torch.cuda.reset_peak_memory_stats()
            samples=[]
            for _ in range(command.get('repeats', 3)):
                if train:
                    samples.append(train_once())
                elif case['phase'] == 'prefill':
                    row, cache, selected = prefill_once(); samples.append(row); del cache
                else:
                    # Every eight-token trial starts at the same warmed cache.
                    # Copies and their synchronization are excluded from timing.
                    restore_decode_cache()
                    torch.cuda.synchronize(); start=time.perf_counter()
                    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    begin.record()
                    for _ in range(8):
                        if graph is None: selected=step()
                        else: graph.replay()
                    end.record(); end.synchronize()
                    samples.append(dict(total_ms=(time.perf_counter()-start)*1000/8,
                                        device_ms=begin.elapsed_time(end)/8))
            payload = dict(samples=samples,
                median={k:statistics.median(s[k] for s in samples) for k in samples[0]},
                peak_memory_gib=torch.cuda.max_memory_allocated()/2**30)
            if train:
                model.zero_grad(set_to_none=True)
                model.cpu()
            torch.cuda.empty_cache()
            print(PREFIX + json.dumps(payload),flush=True)
    routing.close()


class Worker:
    def __init__(self, root, case, gpu, log):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(root),OMP_NUM_THREADS='1')
        self.log=open(log,'w')
        self.proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',str(root),
                                   '--case-json',json.dumps(case)],cwd=root,env=env,
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        self.ready=self.read()
    def read(self):
        while True:
            line=self.proc.stdout.readline()
            self.log.write(line);self.log.flush()
            if not line: raise RuntimeError(f'benchmark worker exited ({self.proc.poll()}); see {self.log.name}')
            if line.startswith(PREFIX): return json.loads(line[len(PREFIX):])
    def sample(self,repeats):
        self.proc.stdin.write(json.dumps(dict(repeats=repeats))+'\n');self.proc.stdin.flush()
        return self.read()
    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.write('{"stop":true}\n');self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        self.log.close()


def compare(args):
    cases=json.loads(Path(args.cases).read_text())
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    metadata=dict(baseline=subprocess.check_output(['git','-C',args.baseline,'rev-parse','HEAD'],text=True).strip(),
                  candidate=subprocess.check_output(['git','-C',args.candidate,'rev-parse','HEAD'],text=True).strip())
    failures = 0
    with output.open('a') as dest:
        for index,case in enumerate(cases):
            workers={}
            try:
                variants={'main':(args.baseline,'float32'),'pr_fp32':(args.candidate,'float32')}
                if case['phase']!='train' and not args.skip_bf16:
                    variants['pr_bf16']=(args.candidate,'bfloat16')
                if args.candidate_first:
                    variants = dict(reversed(list(variants.items())))
                for name,(root,dtype) in variants.items():
                    workers[name]=Worker(root,dict(case,state_dtype=dtype),args.gpu,
                                         str(output)+f'.{index}.{name}.log')
                pairs=[]
                names=list(workers)
                for repeat in range(args.pairs):
                    order=names if repeat%2==0 else list(reversed(names))
                    pairs.append({name:workers[name].sample(args.repeats) for name in order})
                row=dict(**metadata,case=case,workers={n:w.ready for n,w in workers.items()},pairs=pairs)
                dest.write(json.dumps(row)+'\n');dest.flush()
                print(json.dumps(dict(case=case,medians={n:statistics.median(p[n]['median']['total_ms'] for p in pairs) for n in names})),flush=True)
            except Exception as error:
                failures += 1
                dest.write(json.dumps(dict(**metadata,case=case,error=repr(error)))+'\n');dest.flush()
                print('FAILED',case,repr(error),flush=True)
            finally:
                for w in workers.values(): w.close()
    return failures


def default_cases():
    """Existing prefill scale/shape matrix plus training and feature coverage."""
    cases = []
    def add(phase, scale, batch, length, feature='1+elu',
            retention=.3, execution='graph', **options):
        cases.append(dict(phase=phase, scale=scale, batch=batch, length=length,
                          feature=feature, retention=retention,
                          execution=execution, **options))
    for scale, batch, length in [('400M', 1, 256), ('400M', 2, 1024),
                                 ('400M', 8, 4096), ('2B', 1, 256), ('2B', 1, 1024),
                                 ('2B', 1, 4096)]:
        for feature in ('exp', '1+elu', 'relu'):
            add('train', scale, batch, length, feature)
    for scale, batch, length in [('400M', 1, 256), ('2B', 1, 256),
                                 ('400M', 8, 4096), ('2B', 8, 4096),
                                 ('400M', 512, 256), ('2B', 1, 65536), ('400M', 8, 32768)]:
        retentions = [0., .1, .2, .3] if batch == 8 and length == 4096 else [0., .3]
        for retention in retentions:
            for phase in ('prefill', 'decode'):
                add(phase, scale, batch, length, retention=retention)
    for phase in ('prefill', 'decode'):
        for feature in ('exp', 'relu'):
            add(phase, '400M', 2, 1024, feature)
        add(phase, '400M', 2, 1024, nope=True)
    for scale in ('400M', '2B'):
        add('decode', scale, 1, 256, execution='eager')
    return cases


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker');parser.add_argument('--case-json')
    parser.add_argument('--write-cases', type=Path, help='Write the default qualification matrix and exit')
    parser.add_argument('--baseline');parser.add_argument('--candidate')
    parser.add_argument('--cases');parser.add_argument('--output');parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--pairs',type=int,default=9);parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--candidate-first', action='store_true', help='Reverse worker allocation order for independent repeat trials')
    parser.add_argument('--skip-bf16', action='store_true', help='FP32-only repeat or identical-source control')
    args=parser.parse_args()
    if args.write_cases:
        args.write_cases.write_text(json.dumps(default_cases(), indent=2) + '\n')
    elif args.worker:
        worker(args.worker,json.loads(args.case_json))
    else:
        if not all((args.baseline, args.candidate, args.cases, args.output)):
            parser.error('--baseline, --candidate, --cases and --output are required')
        sys.exit(bool(compare(args)))
