"""Isolate pinned historical Python ownership and operations for comparisons.

Historical source is read from git into temporary files, never imported by model
code. Its custom operators use a separate namespace so current production code
has no compatibility dependencies and neither implementation replaces the other.
"""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile

REF = "76dcc74e1f08b1d8998dc9b066ae4f3612b0989d"


def _load(name, source):
    if name in sys.modules:
        return sys.modules[name]
    path = Path(tempfile.gettempdir()) / (name + ".py")
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_baseline_linear(ref=REF):
    source = subprocess.check_output(["git", "show", ref + ":fla/modules/linear.py"], text=True)
    return _load("ark_benchmark_linear_" + ref[:8], source.replace("ark::", "ark_baseline_" + ref[:8] + "::"))


def load_baseline_ark(ref=REF):
    linear = load_baseline_linear(ref)
    source = subprocess.check_output(["git", "show", ref + ":fla/layers/ark.py"], text=True)
    source = source.replace("from fla.modules.linear import", "from " + linear.__name__ + " import")
    # The original layer's adapter is pinned as well; no legacy imports from live code.
    projection_source = subprocess.check_output(["git", "show", ref + ":fla/ops/ark/projections.py"], text=True)
    projections = _load_projections(projection_source, "ark_benchmark_projection_" + ref[:8], linear)
    source = source.replace("from fla.ops.ark.projections import", "from " + projections.__name__ + " import")
    postprocessing_source = subprocess.check_output(
        ["git", "show", ref + ":fla/ops/ark/projection_postprocessing.py"], text=True)
    postprocessing = _load("ark_benchmark_postprocessing_" + ref[:8], postprocessing_source)
    source = source.replace("from fla.ops.ark.projection_postprocessing import",
                            "from " + postprocessing.__name__ + " import")
    attention_source = subprocess.check_output(
        ["git", "show", ref + ":fla/ops/ark/attention.py"], text=True)
    attention_source = attention_source.replace("from .", "from fla.ops.ark.")
    attention_source = attention_source.replace("from fla.ops.ark.projection_postprocessing import",
                                                "from " + postprocessing.__name__ + " import")
    namespace = "ark_attention_baseline_" + ref[:8]
    attention_source = attention_source.replace("ark::", namespace + "::")
    attention_source = attention_source.replace("torch.ops.ark.", "torch.ops." + namespace + ".")
    attention = _load("ark_benchmark_attention_" + ref[:8], attention_source)
    source = source.replace("from fla.ops.ark.attention import", "from " + attention.__name__ + " import")
    layer = _load("ark_benchmark_layer_" + ref[:8], source)
    import torch
    layer.Ark.attention_output_fp32 = property(lambda self: (
        self.training and self.o_proj.weight.dtype == torch.float32
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ))
    return layer.Ark


def _load_projections(source, name, linear):
    source = source.replace("from fla.modules import linear", "import " + linear.__name__ + " as linear")
    source = source.replace("from fla.modules.linear import", "from " + linear.__name__ + " import")
    source = source.replace("from fla.ops.ark.lora import grouped_lora_up", "from fla.modules.linear import grouped_lora_up")
    return _load(name, source)


def load_projections(path):
    import hashlib
    source = Path(path).read_text()
    return _load_projections(source, "ark_benchmark_projections_" + hashlib.sha256(source.encode()).hexdigest()[:8], load_baseline_linear())
