"""Alternating, complete forward-only Ark prefill against a saved git baseline.

Storage: BF16 weights and KV cache, config-selected BF16/FP32 recurrent state.

Run on H100 with the repository's torch/Triton dependencies.
Cache allocation, initialization, forward, final-token head and argmax are timed.
Model construction, input generation, compilation and fixture preparation are excluded.
Controlled-retention scores/masks are prepared outside timing; real router work
is still timed. Historical comparisons replace only the listed recurrent/cache
operations, not the complete model implementation. BF16-state comparisons share
the current state initializer because historical snapshots only stored FP32.
"""
import argparse
import ast
import gc
import importlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from fla.models.ark.configuration_ark import ArkConfig
from fla.models.ark.modeling_ark import ArkForCausalLM
from fla.models.ark.ark_cache import StaticArkCache
from benchmarks.ark_storage_contract import check_inference_storage

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--recurrent-state-dtype', choices=['bfloat16', 'float32'],
                    help='Override the model config recurrent-state storage dtype')
parser.add_argument('--baseline', default='b8a59c6', help='Git source snapshot before optimization')
parser.add_argument('--output', type=Path, default=Path('prefill-pipeline.json'))
parser.add_argument('--case', action='append', help='Optional SCALE,BATCH,PROMPT; repeat to select cases')
parser.add_argument('--pairs', type=int, default=6)
parser.add_argument('--query-tile-only', action='store_true',
                    help='Compare only the forward retained-attention launch policy (use --baseline d76bef5)')
a = parser.parse_args()
assert a.pairs >= 2
a.output.parent.mkdir(parents=True, exist_ok=True)


def build(scale, kind):
    assert torch.cuda.get_device_capability() == (9, 0), 'This benchmark is qualified on H100'
    torch.manual_seed(1234)
    path = ROOT / ('configs/ark_400M_lora0.json'
                   if scale == '400M' else 'configs/ark_2B_lora64.json')
    raw = json.loads(path.read_text())
    if a.recurrent_state_dtype is not None:
        raw['recurrent_state_dtype'] = a.recurrent_state_dtype
    raw['max_position_embeddings'] = 131072
    raw['router_threshold'] = 1 - int(kind[3:]) / 100
    model = ArkForCausalLM(ArkConfig(**raw))
    for layer in model.model.layers:
        layer.attn.set_metrics_enabled(router_stats=False)
    return model.eval().to(device='cuda', dtype=torch.bfloat16)


from benchmarks.prefill_routing import StaticPrefillRouting as UniformRouting

def make_cache(model, b, length):
    return StaticArkCache(config=model.config, batch_size=b, max_cache_len=length,
                          device=torch.device('cuda'), dtype=torch.bfloat16)

def tensors(cache):
    """All tensor storage reachable in layer caches; deduplicate tensor aliases."""
    rows=[];seen=set()
    def walk(x,name):
        if isinstance(x,torch.Tensor):
            if id(x) not in seen:rows.append((name,x));seen.add(id(x))
        elif isinstance(x,(tuple,list)):
            for i,y in enumerate(x):walk(y,f'{name}.{i}')
        elif isinstance(x,dict):
            for k,y in x.items():walk(y,f'{name}.{k}')
    states=cache.states
    for i,state in enumerate(states):
        for name,x in vars(state).items():walk(x,f'{i}.{name}')
    return rows

# Keep the old Triton source on disk for inspect.getsource throughout the run.
baseline_dir = tempfile.TemporaryDirectory(prefix='ark-prefill-baseline-')
D = Path(baseline_dir.name)
(D / 'baseline').mkdir()
for path, legacy_path in (
    ('fla/ops/ark/log_state_recurrence/chunk_fwd.py', 'fla/ops/ark/log_state_gla/chunk_fwd.py'),
    ('fla/ops/ark/packed_forgetting_attention/packed_causal.py', 'fla/ops/ark/packed_forgetting_attention/tall_causal.py'),
    ('fla/models/ark/ark_cache.py', None),
):
    source_path = path
    if legacy_path is not None and subprocess.run(
        ['git', 'cat-file', '-e', a.baseline + ':' + path], cwd=ROOT,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode:
        source_path = legacy_path
    source = subprocess.check_output(['git', 'show', a.baseline + ':' + source_path], cwd=ROOT)
    (D / 'baseline' / Path(path).name).write_bytes(source)

if a.query_tile_only:
    tc = importlib.import_module('fla.ops.ark.packed_forgetting_attention.packed_causal')
    tree = ast.parse((D / 'baseline/packed_causal.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_packed_attention_fwd_launch_meta')
    ns = dict(vars(tc))
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'baseline_query_tile', 'exec'), ns)
    current_launch = tc._packed_attention_fwd_launch_meta

    def switch(name):
        tc._packed_attention_fwd_launch_meta = ns['_packed_attention_fwd_launch_meta'] if name == 'baseline' else current_launch
else:
    cm=importlib.import_module('fla.ops.ark.log_state_recurrence.chunk'); cachemod=importlib.import_module('fla.models.ark.ark_cache')
    spec=importlib.util.spec_from_file_location('fla.ops.ark.log_state_recurrence._baseline_chunk_fwd',D/'baseline/chunk_fwd.py');old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    tree=ast.parse((D/'baseline/packed_causal.py').read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compress_kv_into');ns={'torch':torch};exec(compile(ast.Module(body=[node],type_ignores=[]),'baseline_pack','exec'),ns)
    newcore=cm.chunk_log_state_gla_fwd;newpack=cachemod.compress_kv_into

    node=next(n for n in ast.parse((D/'baseline/ark_cache.py').read_text()).body if isinstance(n,ast.ClassDef) and n.name=='StaticArkLayerState')
    cache_node=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='_init_cache_inline')
    node=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='initialize_recurrent_state')
    oldns=dict(vars(cachemod));exec(compile(ast.Module(body=[node],type_ignores=[]),'baseline_state_validation','exec'),oldns)
    oldns['compress_kv_into']=ns['compress_kv_into']
    exec(compile(ast.Module(body=[cache_node],type_ignores=[]),'baseline_cache_init','exec'),oldns)
    newcacheinit=cachemod.StaticArkLayerState._init_cache_inline
    newinit=cachemod.StaticArkLayerState.initialize_recurrent_state

    def baseline_cache_init(self, k, v, log_cum, is_softmax, *, retained_empty=False):
     # Historical snapshots predate the optional absence hint. The benchmark
     # supplies the full authoritative mask, so the old general pack is valid.
     return oldns['_init_cache_inline'](self, k, v, log_cum, is_softmax)

    def baseline_state_init(self, state, **kwargs):
     initializer = newinit if self._recurrent_state_dtype == torch.bfloat16 else oldns['initialize_recurrent_state']
     return initializer(self, state, **kwargs)

    def switch(name):
     cachemod.StaticArkLayerState._init_cache_inline=baseline_cache_init if name=='baseline' else newcacheinit
     cachemod.StaticArkLayerState.initialize_recurrent_state=baseline_state_init if name=='baseline' else newinit
     cm.chunk_log_state_gla_fwd=old.chunk_log_state_gla_fwd if name=='baseline' else newcore
     cachemod.compress_kv_into=ns['compress_kv_into'] if name=='baseline' else newpack

@torch.inference_mode()
def main():
 rows=[]
 cases=[('400M',1,256),('2B',1,256),('400M',8,4096),('2B',8,4096),('400M',512,256),('2B',1,65536),('400M',8,32768)]
 if a.case:cases=[(s,int(b),int(p)) for s,b,p in (c.split(',') for c in a.case)]
 assert all(s in ('400M','2B') for s,_,_ in cases)
 for scale,b,p in cases:
  for retention in ([0,10,20,30] if b==8 and (p==4096 or a.query_tile_only) else [0,30]):
   model=build(scale,'ark'+str(retention));routing=UniformRouting(model,b,p,4321,capacity=p+9)
   generator=torch.Generator(device='cuda').manual_seed(7654);ids=torch.randint(0,model.config.vocab_size,(b,p),device='cuda',generator=generator)
   def run(name,keep=False):
    switch(name)
    torch.cuda.synchronize();start=time.perf_counter()
    cache=make_cache(model,b,p+9)
    out=model(input_ids=ids,past_key_values=cache,use_cache=True,return_dict=True,logits_to_keep=1)
    token=out.logits[:,-1].argmax(-1)
    torch.cuda.synchronize();ms=1000*(time.perf_counter()-start)
    return (ms,out.logits.detach().cpu(),cache) if keep else ms
   _,ref,rc=run('baseline',True)
   check_inference_storage(model,rc)
   # Compare every initialized logical cache tensor outside timed runs on small cases.
   reference={n:x.cpu().clone() for n,x in tensors(rc) if not ('snapshot' in n or n.endswith('_next'))} if p<=4096 and b<=8 else None
   del rc;gc.collect()
   _,got,cc=run('candidate',True);torch.testing.assert_close(got,ref,atol=0,rtol=0)
   check_inference_storage(model,cc)
   if reference is not None:
    for n,x in tensors(cc):
     if n in reference:torch.testing.assert_close(x.cpu(),reference[n],atol=0,rtol=0,equal_nan=True,msg=lambda m,n=n:n+' '+m)
   del cc,reference;gc.collect()
   run('baseline');run('candidate')
   pairs=[]
   for i in range(a.pairs):
    order=['baseline','candidate'] if i%2==0 else ['candidate','baseline']
    pairs.append({name:run(name) for name in order})
   row=dict(recurrent_state_dtype=model.config.recurrent_state_dtype,scale=scale,batch=b,prompt=p,retention=retention,logits_bitwise=True,pairs=pairs,median_ms={n:statistics.median(x[n] for x in pairs) for n in ['baseline','candidate']})
   rows.append(row);a.output.write_text(json.dumps(dict(baseline=a.baseline,query_tile_only=a.query_tile_only,gpu=torch.cuda.get_device_name(),torch=torch.__version__,triton=__import__('triton').__version__,cuda=torch.version.cuda,job=os.getenv('SLURM_JOB_ID'),rows=rows),indent=2));print(row,flush=True)
   routing.close();del model,routing,ids;gc.collect();torch.cuda.empty_cache()
main()
