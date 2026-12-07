#!/usr/bin/env python3
"""Compare optimized cached generation across complete FLA causal LMs.

Prefill initializes each model's cache but is excluded from the reported decode
throughput. The benchmark specializes cache storage and can replay decode with
CUDA graphs. Ark uses BF16 stored weights/KV and config-selected BF16/FP32 recurrent state.
"""

import argparse
import gc
import importlib
import inspect
import io
import json
import os
import sys
import tempfile
import time
import traceback
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM


FLA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLA_ROOT))

import fla  # noqa: F401
from fla.models.ark.ark_cache import StaticArkCache
from fla.models.forgetting_transformer.forgetting_cache import StaticForgettingCache
from fla.models.gated_deltanet.gated_deltanet_cache import StaticHybridGatedDeltaNetCache
from fla.models.gla.gla_cache import StaticHybridGLACache
from fla.models.utils import Cache

try:
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
except Exception:
    dcp_to_torch_save = None


MODEL_CLASS_MAP = {
    "forgetting_transformer": (
        "fla.models.forgetting_transformer.modeling_forgetting_transformer",
        "ForgettingTransformerForCausalLM",
        "ForgettingTransformerConfig",
    ),
    "gla": (
        "fla.models.gla.modeling_gla",
        "GLAForCausalLM",
        "GLAConfig",
    ),
    "ark": (
        "fla.models.ark.modeling_ark",
        "ArkForCausalLM",
        "ArkConfig",
    ),
    "gated_deltanet": (
        "fla.models.gated_deltanet.modeling_gated_deltanet",
        "GatedDeltaNetForCausalLM",
        "GatedDeltaNetConfig",
    ),
}

EXPECTED_TYPE_BY_LABEL = {
    "FoX": "forgetting_transformer",
    "GLA": "gla",
    "Ark": "ark",
}


def cache_elements_gla(config, batch_size: int) -> int:
    """
    Number of elements in GLA recurrent (+ short-conv) cache. Independent of seq length.
    Recurrent state per layer: [B, H_kv, K, V]; conv state per layer: 3 x [B, D, W].
    """
    num_layers = int(config.num_hidden_layers)
    num_heads = int(config.num_heads)
    hidden_size = int(config.hidden_size)
    expand_k = float(getattr(config, "expand_k", 0.5))
    expand_v = float(getattr(config, "expand_v", 1.0))
    use_short_conv = bool(getattr(config, "use_short_conv", False))
    conv_size = int(getattr(config, "conv_size", 4))

    key_dim = int(hidden_size * expand_k)
    value_dim = int(hidden_size * expand_v)
    num_kv_heads = getattr(config, "num_kv_heads", None)
    num_kv_heads = int(num_kv_heads) if num_kv_heads is not None else num_heads
    num_kv_groups = num_heads // num_kv_heads

    head_k_dim = key_dim // num_kv_heads
    head_v_dim = value_dim // num_kv_heads
    recurrent_per_layer = batch_size * num_kv_heads * head_k_dim * head_v_dim

    conv_per_layer = 0
    if use_short_conv:
        key_dim_per_group = key_dim // num_kv_groups
        value_dim_per_group = value_dim // num_kv_groups
        conv_per_layer = batch_size * conv_size * (
            key_dim + key_dim_per_group + value_dim_per_group
        )

    return num_layers * (recurrent_per_layer + conv_per_layer)


def cache_elements_fox(config, batch_size: int, max_cache_len: int) -> int:
    """
    Number of elements in FoX (StaticForgettingCache) per layer (full static buffers).
    K/V: B x max_cache_len x num_kv_heads x head_dim each.
    Forgetting cumulants (counted with attention cache, same spirit as Ark log_cum):
    g_cumsum B x max_cache_len x num_heads, last_g_cum B x num_heads.
    Metadata: pos (1), seq_lens (B).
    """
    num_layers = int(config.num_hidden_layers)
    num_heads = int(config.num_heads)
    num_kv_heads = getattr(config, "num_kv_heads", None)
    num_kv_heads = int(num_kv_heads) if num_kv_heads is not None else num_heads
    head_dim = int(config.hidden_size // config.num_heads)

    per_layer = (
        2 * batch_size * max_cache_len * num_kv_heads * head_dim  # k, v
        + batch_size * max_cache_len * num_heads  # g_cumsum
        + batch_size * num_heads  # last_g_cum
        + 1  # pos
        + batch_size  # seq_lens
    )
    return num_layers * per_layer


def cache_elements_ark_from_static_cache(cache: StaticArkCache) -> int:
    """
    Legacy logical-element estimate for a lockstep static cache.

    Counts valid K/V/index slots and the used decay prefix. The historical
    metadata formula assumes a scalar position and head-expanded query positions;
    it is not an exact count of the current per-request layout, logk storage,
    journals, recurrent tensors or scratch. H_q below is the stored decay width.
    """
    total = 0
    for layer_state in cache.states:
        n_valid = layer_state._n_valid  # (B, H_kv)
        pos = int(layer_state._pos.reshape(-1)[0].item())  # _pos is per-request [B]; lockstep -> row 0
        B, H_kv = n_valid.shape
        D = layer_state._k.shape[-1]
        Dv = layer_state._v.shape[-1]
        H_q = layer_state._log_cum.shape[-1]

        kv_slots = int(n_valid.sum().item())
        total += kv_slots * (D + Dv + 1)  # _k, _v, _key_idx (valid slots only)
        total += B * pos * H_q             # _log_cum (first _pos positions)
        total += B * H_kv + 1 + B * H_q + B * H_q  # _n_valid, _pos, _q_pos_start, _last_log_cum
    return total


def _tensor_or_tuple_numel_single_seq(obj) -> int:
    """
    Sum numel for a tensor or nested (list/tuple) of tensors, for a single sequence.
    Assumes batch is dim 0 when present; counts only index 0.
    """
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        if obj.ndim > 0:
            return int(obj[0].numel())
        return int(obj.numel())
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_or_tuple_numel_single_seq(x) for x in obj)
    return 0


def _tensor_or_tuple_numel_all(obj) -> int:
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        return int(obj.numel())
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_or_tuple_numel_all(x) for x in obj)
    return 0


def ark_state_and_kv_numel_single_seq(cache: StaticArkCache) -> Tuple[int, int]:
    """
    Number of elements for a single sequence (b=0) in Ark cache.
    Returns (state_numel, kv_cache_numel).
    """
    state_total = 0
    kv_total = 0
    for layer_state in cache.states:
        # Ark state = recurrent path state + optional short-conv states.
        state_total += _tensor_or_tuple_numel_single_seq(getattr(layer_state, "recurrent_state", None))
        state_total += _tensor_or_tuple_numel_single_seq(getattr(layer_state, "conv_state", None))
        
        # Ark kv cache = softmax-attention cache tensors.
        if all(
            hasattr(layer_state, name) and getattr(layer_state, name) is not None
            for name in ("_k", "_v", "_key_idx", "_log_cum")
        ):
            if hasattr(layer_state, "_n_valid") and getattr(layer_state, "_n_valid") is not None:
                pos = int(layer_state._pos.reshape(-1)[0].item())  # _pos is per-request [B]; lockstep -> row 0
                n_valid_b0 = int(layer_state._n_valid[0].sum().item())
                d_k = int(layer_state._k.shape[-1])
                d_v = int(layer_state._v.shape[-1])
                h_q = int(layer_state._log_cum.shape[-1])
                kv_total += n_valid_b0 * (d_k + d_v + 1)  # _k, _v, _key_idx valid slots
                kv_total += pos * h_q                     # _log_cum valid prefix
            else:
                kv_total += int(layer_state._k[0].numel())
                kv_total += int(layer_state._v[0].numel())
                kv_total += int(layer_state._key_idx[0].numel())
                kv_total += int(layer_state._log_cum[0].numel())
            continue
        else:
            # Dynamic cache fallback: attn_state=(k, v, key_idx, logf_cumsum).
            # Keep logf_cumsum in KV cache accounting (not state accounting).
            attn_state = getattr(layer_state, "attn_state", None)
            if isinstance(attn_state, (tuple, list)) and len(attn_state) == 4:
                k_dyn, v_dyn, key_idx_dyn, logf_cumsum_dyn = attn_state
                kv_total += _tensor_or_tuple_numel_single_seq(k_dyn)
                kv_total += _tensor_or_tuple_numel_single_seq(v_dyn)
                kv_total += _tensor_or_tuple_numel_single_seq(key_idx_dyn)
                kv_total += _tensor_or_tuple_numel_single_seq(logf_cumsum_dyn)
            else:
                kv_total += _tensor_or_tuple_numel_single_seq(attn_state)

    return state_total, kv_total


def fox_state_and_kv_numel_single_seq(config, seq_len: int) -> Tuple[int, int]:
    """
    Number of elements for a single sequence in FoX cache at sequence length seq_len.
    Returns (state_numel, kv_cache_numel).

    g_cumsum and last_g_cum are included in kv_cache_numel (attention-side forgetting
    state), matching Ark's treatment of log_cum / logf_cumsum in kv_cache_numel.
    state_numel is only small decode metadata (pos, seq_lens for B=1).
    """
    num_layers = int(config.num_hidden_layers)
    num_heads = int(config.num_heads)
    num_kv_heads = getattr(config, "num_kv_heads", None)
    num_kv_heads = int(num_kv_heads) if num_kv_heads is not None else num_heads
    head_dim = int(config.hidden_size // config.num_heads)

    kv_per_layer = (
        2 * seq_len * num_kv_heads * head_dim  # k, v
        + seq_len * num_heads  # g_cumsum
        + num_heads  # last_g_cum
    )
    state_per_layer = 1 + 1  # pos, seq_lens (single sequence, B=1)
    return num_layers * state_per_layer, num_layers * kv_per_layer


def gla_state_and_kv_numel_single_seq(config) -> Tuple[int, int]:
    """
    Number of elements for a single sequence in GLA decode memory.
    Returns (state_numel, kv_cache_numel).
    """
    return cache_elements_gla(config, batch_size=1), 0


def gdn_state_and_kv_numel_single_seq_from_cache(cache) -> Tuple[int, int]:
    """
    Number of elements for a single sequence in GatedDeltaNet decode memory.
    Works with both dynamic Cache and StaticHybridGatedDeltaNetCache.
    Returns (state_numel, kv_cache_numel).
    """
    state_total = 0
    kv_total = 0
    for layer_state in cache:
        if not isinstance(layer_state, dict):
            continue
        state_total += _tensor_or_tuple_numel_single_seq(layer_state.get("recurrent_state", None))
        state_total += _tensor_or_tuple_numel_single_seq(layer_state.get("conv_state", None))

        static_attn_state = layer_state.get("static_attn_state", None)
        if static_attn_state is not None:
            k_buf, v_buf, _, seq_lens = static_attn_state
            valid_len = int(seq_lens[0].item())
            kv_total += valid_len * int(k_buf.shape[-1] + v_buf.shape[-1])
            continue

        attn_state = layer_state.get("attn_state", None)
        if isinstance(attn_state, (tuple, list)) and len(attn_state) >= 2:
            kv_total += _tensor_or_tuple_numel_single_seq(attn_state[0])
            kv_total += _tensor_or_tuple_numel_single_seq(attn_state[1])
        else:
            kv_total += _tensor_or_tuple_numel_single_seq(attn_state)

    return state_total, kv_total


def gdn_cache_elements_from_cache(cache) -> int:
    """
    Total number of cache elements in use across the whole batch for GatedDeltaNet.
    """
    total = 0
    for layer_state in cache:
        if not isinstance(layer_state, dict):
            continue
        for key in ("recurrent_state", "conv_state", "attn_state"):
            total += _tensor_or_tuple_numel_all(layer_state.get(key, None))
    return int(total)


def parse_batch_sizes(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def is_oom_error(err: BaseException) -> bool:
    return isinstance(err, RuntimeError) and "out of memory" in str(err).lower()


def get_dtype(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping[name]


def get_model_and_config_classes(model_type: str):
    if model_type not in MODEL_CLASS_MAP:
        raise ValueError(f"Unsupported model_type '{model_type}'. Supported: {list(MODEL_CLASS_MAP.keys())}")
    module_name, model_class_name, config_class_name = MODEL_CLASS_MAP[model_type]
    module = importlib.import_module(module_name)
    model_class = getattr(module, model_class_name)
    config_class = getattr(module, config_class_name)
    return model_class, config_class


def resolve_model_dir(spec: str, cache_root: str) -> Optional[Path]:
    direct = Path(spec).expanduser()
    if direct.exists():
        return direct
    rooted = Path(cache_root).expanduser() / spec
    if rooted.exists():
        return rooted
    return None


def load_state_dict_from_dcp(step_dir: Path, tmp_base_dir: Optional[Path] = None) -> Dict[str, torch.Tensor]:
    if dcp_to_torch_save is None:
        raise RuntimeError("DCP checkpoint loading requires torch.distributed.checkpoint.format_utils.dcp_to_torch_save")

    preferred_tmp_base = tmp_base_dir or Path(os.environ.get("THROUGHPUT_EVAL_TMPDIR", "")).expanduser()
    candidate_bases: List[Optional[Path]] = []
    if preferred_tmp_base and str(preferred_tmp_base) != ".":
        candidate_bases.append(preferred_tmp_base)
    dev_shm = Path("/dev/shm")
    if dev_shm.exists():
        candidate_bases.append(dev_shm / "throughput_eval_tmp")
    candidate_bases.append(Path.cwd() / ".throughput_tmp")
    candidate_bases.append(None)

    tmpdir = None
    last_tmp_err: Optional[Exception] = None
    for candidate in candidate_bases:
        try:
            if candidate is None:
                tmpdir = tempfile.mkdtemp(prefix="throughput_ckpt_")
            else:
                candidate.mkdir(parents=True, exist_ok=True)
                tmpdir = tempfile.mkdtemp(prefix="throughput_ckpt_", dir=str(candidate))
            break
        except Exception as err:
            last_tmp_err = err
            continue
    if tmpdir is None:
        raise RuntimeError("Unable to create temporary directory for checkpoint conversion") from last_tmp_err

    checkpoint_path = Path(tmpdir) / "checkpoint.pt"
    try:
        dcp_to_torch_save(str(step_dir), str(checkpoint_path))
        torch.serialization.add_safe_globals([timedelta, io.BytesIO])
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            return checkpoint["model"]
        if isinstance(checkpoint, dict):
            return checkpoint
        raise RuntimeError(f"Unexpected checkpoint format in {checkpoint_path}")
    except RuntimeError as exc:
        if "PytorchStreamWriter failed writing file" in str(exc):
            raise RuntimeError(
                f"Failed writing temporary checkpoint at {checkpoint_path}. "
                "Set THROUGHPUT_EVAL_TMPDIR to a directory with enough free space/quota."
            ) from exc
        raise
    except BaseException as exc:
        # torch.distributed.checkpoint.api.CheckpointException subclasses BaseException,
        # not Exception, so it bypasses "except Exception" in callers.
        if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
            raise
        raise RuntimeError(f"DCP checkpoint load failed for {step_dir}") from exc
    finally:
        try:
            checkpoint_path.unlink(missing_ok=True)
            Path(tmpdir).rmdir()
        except Exception:
            pass


def load_local_model(spec: str, label: str, cache_root: str, device: str, dtype: torch.dtype):
    model_dir = resolve_model_dir(spec, cache_root)
    if model_dir is None:
        return None

    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")

    config_dict = json.loads(config_path.read_text())
    model_type = config_dict.get("model_type")
    if model_type is None:
        raise ValueError(f"config.json in {model_dir} has no model_type")

    model_class, config_class = get_model_and_config_classes(model_type)
    config = config_class(**config_dict)
    model = model_class(config)

    safetensors_path = model_dir / "model.safetensors"
    if safetensors_path.exists():
        state_dict = load_file(str(safetensors_path))
        source = f"safetensors:{safetensors_path}"
    else:
        checkpoint_root = model_dir / "checkpoint"
        step_dirs = []
        if checkpoint_root.exists():
            for entry in checkpoint_root.iterdir():
                if entry.is_dir() and entry.name.startswith("step-"):
                    try:
                        step = int(entry.name.split("-")[1])
                    except Exception:
                        continue
                    step_dirs.append((step, entry))
        if not step_dirs:
            raise FileNotFoundError(
                f"No model.safetensors or checkpoint/step-* found in {model_dir}"
            )
        step_dirs.sort(key=lambda x: x[0], reverse=True)
        chosen_step, chosen_dir = step_dirs[0]
        state_dict = load_state_dict_from_dcp(chosen_dir, tmp_base_dir=Path(cache_root).expanduser() / ".throughput_tmp")
        source = f"dcp:{chosen_dir} (step={chosen_step})"

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[warn] {label}: missing keys={len(missing)} (showing first 5): {missing[:5]}")
    if unexpected:
        print(f"[warn] {label}: unexpected keys={len(unexpected)} (showing first 5): {unexpected[:5]}")

    model = model.to(device=device, dtype=dtype).eval()
    model.requires_grad_(False)
    return model, model_type, source


def load_model(spec: str, label: str, cache_root: str, device: str, dtype: torch.dtype):
    local = load_local_model(spec, label, cache_root, device, dtype)
    if local is not None:
        return local

    model = AutoModelForCausalLM.from_pretrained(
        spec,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device).eval()
    model.requires_grad_(False)
    model_type = getattr(model.config, "model_type", "unknown")
    return model, model_type, f"hf_or_local_pretrained:{spec}"


def has_logits_to_keep(model) -> bool:
    try:
        return "logits_to_keep" in inspect.signature(model.forward).parameters
    except Exception:
        return False


def get_logits(outputs: object) -> torch.Tensor:
    if hasattr(outputs, "logits"):
        return outputs.logits
    if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        return outputs[0]
    raise RuntimeError("Could not extract logits from model outputs")


def get_past_key_values(outputs: object):
    if hasattr(outputs, "past_key_values"):
        return outputs.past_key_values
    if isinstance(outputs, (tuple, list)) and len(outputs) > 1:
        return outputs[1]
    return None


@torch.inference_mode()
def benchmark_decode_throughput(
    model,
    batch_size: int,
    prompt_len: int,
    max_gen_len: int,
    device: str,
    warmup_steps: int,
    use_cuda_graph: bool,
    prefill_input_ids_base: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    if batch_size < 1 or prompt_len < 1 or max_gen_len < 1:
        raise ValueError("batch_size, prompt_len, and max_gen_len must all be >= 1")

    vocab_size = getattr(model.config, "vocab_size", None)
    if vocab_size is None:
        raise ValueError("Model config has no vocab_size")

    logits_to_keep = has_logits_to_keep(model)
    model_type = getattr(model.config, "model_type", None)
    if model_type == "ark":
        from benchmarks.ark_storage_contract import check_weights, check_inference_storage
        check_weights(model, training=False)

    use_static_forgetting_cache = (
        use_cuda_graph and device.startswith("cuda") and model_type == "forgetting_transformer"
    )
    use_static_hybrid_gdn_cache = (
        use_cuda_graph and device.startswith("cuda") and model_type == "gated_deltanet"
    )
    use_static_hybrid_gla_cache = (
        use_cuda_graph and device.startswith("cuda") and model_type == "gla"
    )
    # Only dynamic forgetting-transformer path needs growing decode attention_mask.
    needs_decode_attention_mask = (
        model_type == "forgetting_transformer" and not use_static_forgetting_cache
    )

    if prefill_input_ids_base is None:
        prefill_input_ids = torch.randint(
            low=0,
            high=vocab_size,
            size=(batch_size, prompt_len),
            device=device,
            dtype=torch.long,
        )
    else:
        if not isinstance(prefill_input_ids_base, torch.Tensor):
            raise TypeError("prefill_input_ids_base must be a torch.Tensor or None")
        if tuple(prefill_input_ids_base.shape) != (batch_size, prompt_len):
            raise ValueError(
                "prefill_input_ids_base must have shape (batch_size, prompt_len). "
                f"Got {tuple(prefill_input_ids_base.shape)} vs expected {(batch_size, prompt_len)}"
            )
        if prefill_input_ids_base.dtype != torch.long:
            raise ValueError(
                f"prefill_input_ids_base must be torch.long, got {prefill_input_ids_base.dtype}"
            )
        # Map shared base IDs into each model's vocab range deterministically.
        prefill_input_ids = (prefill_input_ids_base.to(device) % vocab_size).contiguous()
    prefill_inputs = {
        "input_ids": prefill_input_ids,
        "use_cache": True,
        "return_dict": True,
    }
    if needs_decode_attention_mask:
        prefill_inputs["attention_mask"] = torch.ones(
            (batch_size, prompt_len), device=device, dtype=torch.long
        )
    if logits_to_keep:
        prefill_inputs["logits_to_keep"] = 1

    if use_cuda_graph and device.startswith("cuda") and model_type == "ark":
        # +1 because CUDA graph capture runs one decode forward before timed replays.
        max_cache_len = prompt_len + max_gen_len + max(warmup_steps, 0) + 1
        prefill_inputs["past_key_values"] = StaticArkCache(
            config=model.config,
            batch_size=batch_size,
            max_cache_len=max_cache_len,
            device=torch.device(device),
            dtype=next(model.parameters()).dtype,
        )

    if use_static_forgetting_cache:
        # +1 because CUDA graph capture runs one decode forward before timed replays.
        max_cache_len = prompt_len + max_gen_len + max(warmup_steps, 0) + 1
        prefill_inputs["past_key_values"] = StaticForgettingCache(
            config=model.config,
            batch_size=batch_size,
            max_cache_len=max_cache_len,
            device=torch.device(device),
            dtype=next(model.parameters()).dtype,
        )
    if use_static_hybrid_gdn_cache:
        # +1 because CUDA graph capture runs one decode forward before timed replays.
        max_cache_len = prompt_len + max_gen_len + max(warmup_steps, 0) + 1
        prefill_inputs["past_key_values"] = StaticHybridGatedDeltaNetCache(
            config=model.config,
            batch_size=batch_size,
            max_cache_len=max_cache_len,
            device=torch.device(device),
            dtype=next(model.parameters()).dtype,
        )
    if use_static_hybrid_gla_cache:
        max_cache_len = prompt_len + max_gen_len + max(warmup_steps, 0) + 1
        prefill_inputs["past_key_values"] = StaticHybridGLACache(
            config=model.config,
            batch_size=batch_size,
            max_cache_len=max_cache_len,
            device=torch.device(device),
            dtype=next(model.parameters()).dtype,
        )

    # Avoid constructing Cache() inside compiled model.forward (Dynamo fullgraph issue).
    if "past_key_values" not in prefill_inputs and model_type != "ark":
        prefill_inputs["past_key_values"] = Cache()

    prefill_outputs = model(**prefill_inputs)
    past_key_values = get_past_key_values(prefill_outputs)
    if past_key_values is None:
        raise RuntimeError("Model did not return past_key_values with use_cache=True")
    if model_type == "ark":
        check_inference_storage(model, past_key_values)
    next_token = get_logits(prefill_outputs)[:, -1].argmax(dim=-1, keepdim=True)

    static_input_ids = torch.empty((batch_size, 1), device=device, dtype=torch.long)
    decode_inputs = {
        "input_ids": static_input_ids,
        "past_key_values": past_key_values,
        "use_cache": True,
        "return_dict": True,
    }
    if logits_to_keep:
        decode_inputs["logits_to_keep"] = 1

    cache_len = prompt_len
    decode_attention_mask_full = None
    if needs_decode_attention_mask:
        decode_attention_mask_full = torch.ones(
            (batch_size, prompt_len + max_gen_len + max(warmup_steps, 0)),
            device=device,
            dtype=torch.long,
        )

    if device.startswith("cuda"):
        warm_stream = torch.cuda.Stream()
        warm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm_stream):
            for _ in range(max(warmup_steps, 0)):
                static_input_ids.copy_(next_token)
                if needs_decode_attention_mask:
                    cache_len += 1
                    decode_inputs["attention_mask"] = decode_attention_mask_full[:, :cache_len]
                step_outputs = model(**decode_inputs)
                next_token = get_logits(step_outputs)[:, -1].argmax(dim=-1, keepdim=True)
            warm_stream.synchronize()
        torch.cuda.current_stream().wait_stream(warm_stream)
    else:
        for _ in range(max(warmup_steps, 0)):
            static_input_ids.copy_(next_token)
            if needs_decode_attention_mask:
                cache_len += 1
                decode_inputs["attention_mask"] = decode_attention_mask_full[:, :cache_len]
            step_outputs = model(**decode_inputs)
            next_token = get_logits(step_outputs)[:, -1].argmax(dim=-1, keepdim=True)

    if device.startswith("cuda"):
        torch.cuda.synchronize()

    graph_enabled = False
    static_outputs = None
    graph = None
    if use_cuda_graph and device.startswith("cuda"):
        graph = torch.cuda.CUDAGraph()
        static_input_ids.copy_(next_token)
        try:
            with torch.cuda.graph(graph):
                static_outputs = model(**decode_inputs)
            graph_enabled = True
        except Exception as exc:
            raise RuntimeError(
                f"CUDA graph capture failed for model_type='{model_type}'. "
                "All models must be graph-capturable in strict mode."
            ) from exc

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()

    if graph_enabled:
        for _ in range(max_gen_len):
            static_input_ids.copy_(next_token)
            graph.replay()
            next_token = get_logits(static_outputs)[:, -1].argmax(dim=-1, keepdim=True)
    else:
        if use_cuda_graph and device.startswith("cuda"):
            raise RuntimeError(
                f"CUDA graph was requested but not enabled for model_type='{model_type}'."
            )
        for _ in range(max_gen_len):
            static_input_ids.copy_(next_token)
            if needs_decode_attention_mask:
                cache_len += 1
                decode_inputs["attention_mask"] = decode_attention_mask_full[:, :cache_len]
            step_outputs = model(**decode_inputs)
            next_token = get_logits(step_outputs)[:, -1].argmax(dim=-1, keepdim=True)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    throughput = (batch_size * max_gen_len) / elapsed
    if model_type == "ark":
        check_inference_storage(model, past_key_values)

    compression_ratio: Optional[float] = None
    cache_elements: Optional[int] = None
    state_numel_single_seq = 0
    kv_cache_numel_single_seq = 0
    if isinstance(past_key_values, StaticArkCache):
        layer_softmax_fracs = []
        for layer_state in past_key_values.states:
            pos = int(layer_state._pos.reshape(-1)[0].item())  # _pos is per-request [B]; lockstep -> row 0
            if pos <= 0:
                continue
            n_valid = layer_state._n_valid.to(torch.float32)
            layer_softmax_fracs.append((n_valid / float(pos)).mean())
        if layer_softmax_fracs:
            softmax_frac = float(torch.stack(layer_softmax_fracs).mean().item())
            compression_ratio = float(max(0.0, min(1.0, 1.0 - softmax_frac)))
        cache_elements = cache_elements_ark_from_static_cache(past_key_values)
        state_numel_single_seq, kv_cache_numel_single_seq = ark_state_and_kv_numel_single_seq(past_key_values)
    elif model_type == "gla":
        if isinstance(past_key_values, StaticHybridGLACache):
            state_numel_single_seq, kv_cache_numel_single_seq = gdn_state_and_kv_numel_single_seq_from_cache(
                past_key_values
            )
            cache_elements = gdn_cache_elements_from_cache(past_key_values)
        else:
            state_numel_single_seq, kv_cache_numel_single_seq = gla_state_and_kv_numel_single_seq(model.config)
    elif model_type == "forgetting_transformer":
        seq_len_for_metrics = prompt_len + max_gen_len
        state_numel_single_seq, kv_cache_numel_single_seq = fox_state_and_kv_numel_single_seq(
            model.config, seq_len_for_metrics
        )
    elif model_type == "gated_deltanet":
        state_numel_single_seq, kv_cache_numel_single_seq = gdn_state_and_kv_numel_single_seq_from_cache(
            past_key_values
        )
        cache_elements = gdn_cache_elements_from_cache(past_key_values)

    allocated_gb = 0.0
    peak_gb = 0.0
    if device.startswith("cuda"):
        allocated_gb = torch.cuda.memory_allocated(device) / 1e9
        peak_gb = torch.cuda.max_memory_allocated(device) / 1e9

    return {
        "throughput_toks_per_s": throughput,
        "elapsed_s": elapsed,
        "allocated_gb": allocated_gb,
        "peak_gb": peak_gb,
        "graph_enabled": float(graph_enabled),
        "compression_ratio": compression_ratio,
        "cache_elements": cache_elements,
        "state_numel_single_seq": int(state_numel_single_seq),
        "kv_cache_numel_single_seq": int(kv_cache_numel_single_seq),
    }


def print_model_summary(label: str, model, model_type: str, source: str):
    num_params = sum(p.numel() for p in model.parameters())
    model_size_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
    print(f"\n=== {label} ===")
    print(f"source: {source}")
    print(f"model_type: {model_type}")
    print(f"params: {num_params / 1e9:.3f}B")
    print(f"parameter_memory: {model_size_gb:.3f} GB")
    if model_type == "ark":
        print(f"recurrent_state_dtype: {model.config.recurrent_state_dtype}")


def parse_model_specs(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def load_model_auto(
    spec: str, cache_root: str, device: str, dtype: torch.dtype
) -> Optional[Tuple[str, Any, str, str]]:
    """
    Load a model given an arbitrary spec. If spec (or cache_root/spec) points to a local
    directory with a config.json, infer model_type from that config and construct the
    corresponding FLA model. Otherwise, fall back to AutoModelForCausalLM.from_pretrained.

    Returns None if weights cannot be loaded (e.g. corrupted or incompatible DCP checkpoint)
    so callers can skip that model and continue.
    """
    model_dir = resolve_model_dir(spec, cache_root)
    if model_dir is not None:
        config_path = model_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing config.json in {model_dir}")
        config_dict = json.loads(config_path.read_text())
        model_type = config_dict.get("model_type")
        if model_type is None:
            raise ValueError(f"config.json in {model_dir} has no model_type")
        model_class, config_class = get_model_and_config_classes(model_type)
        config = config_class(**config_dict)
        model = model_class(config)

        safetensors_path = model_dir / "model.safetensors"
        if safetensors_path.exists():
            try:
                state_dict = load_file(str(safetensors_path))
            except Exception:
                print(f"\n[skip] safetensors load failed for {model_dir.name} ({safetensors_path})")
                traceback.print_exc()
                return None
            source = f"safetensors:{safetensors_path}"
        else:
            checkpoint_root = model_dir / "checkpoint"
            step_dirs: List[Tuple[int, Path]] = []
            if checkpoint_root.exists():
                for entry in checkpoint_root.iterdir():
                    if entry.is_dir() and entry.name.startswith("step-"):
                        try:
                            step = int(entry.name.split("-")[1])
                        except Exception:
                            continue
                        step_dirs.append((step, entry))
            if not step_dirs:
                raise FileNotFoundError(
                    f"No model.safetensors or checkpoint/step-* found in {model_dir}"
                )
            step_dirs.sort(key=lambda x: x[0], reverse=True)
            chosen_step, chosen_dir = step_dirs[0]
            try:
                state_dict = load_state_dict_from_dcp(
                    chosen_dir,
                    tmp_base_dir=Path(cache_root).expanduser() / ".throughput_tmp",
                )
            except Exception:
                print(
                    f"\n[skip] DCP checkpoint load failed for {model_dir.name} "
                    f"(step={chosen_step}, path={chosen_dir})"
                )
                traceback.print_exc()
                return None
            source = f"dcp:{chosen_dir} (step={chosen_step})"

        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[warn] {model_dir.name}: missing keys={len(missing)} (showing first 5): {missing[:5]}")
        if unexpected:
            print(f"[warn] {model_dir.name}: unexpected keys={len(unexpected)} (showing first 5): {unexpected[:5]}")

        model = model.to(device=device, dtype=dtype).eval()
        model.requires_grad_(False)
        label = model_dir.name
        return label, model, model_type, source

    # Fallback: load from HF or other pretrained source.
    try:
        model = AutoModelForCausalLM.from_pretrained(
            spec,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(device).eval()
    except Exception:
        print(f"\n[skip] from_pretrained failed for {spec!r}")
        traceback.print_exc()
        return None
    model.requires_grad_(False)
    model_type = getattr(model.config, "model_type", "unknown")
    label = spec
    return label, model, model_type, f"hf_or_local_pretrained:{spec}"


def main():
    parser = argparse.ArgumentParser(
        description="Decode throughput benchmark for arbitrary FLA models"
    )
    parser.add_argument(
        "--models",
        type=str,
        required=True,
        help=(
            "Comma-separated list of model specs/paths; "
            "for each spec, the script will infer model_type from config.json or HF config"
        ),
    )
    parser.add_argument("--cache_root", type=str, default=os.getenv("ARK_CACHE_DIR", str(FLA_ROOT / "exp")))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--recurrent-state-dtype", choices=["bfloat16", "float32"],
                        help="Override Ark config recurrent-state storage dtype")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument(
        "--prompt_len",
        type=str,
        default="1",
        help="Comma-separated list of prompt lengths (only one axis may vary)",
    )
    parser.add_argument(
        "--max_gen_len",
        type=str,
        default="8192",
        help="Comma-separated list of max generation lengths (only one axis may vary)",
    )
    parser.add_argument("--warmup_steps", type=int, default=2)
    parser.add_argument(
        "--batch_sizes",
        type=str,
        default="1,2,4,8,16,32,64,128,256,512,1024,2048,4096",
        help="Comma-separated list of batch sizes (only one axis may vary)",
    )
    parser.add_argument("--compile", action="store_true", help="Apply torch.compile to each model")
    parser.add_argument("--no_cuda_graph", action="store_true", help="Disable CUDA graph decode")
    args = parser.parse_args()

    torch.manual_seed(0)
    dtype = get_dtype(args.dtype)

    if args.compile:
        try:
            import torch._dynamo as _dynamo
            _dynamo.config.cache_size_limit = max(getattr(_dynamo.config, "cache_size_limit", 8), 64)
            if hasattr(_dynamo.config, "recompile_limit"):
                _dynamo.config.recompile_limit = max(getattr(_dynamo.config, "recompile_limit", 8), 64)
        except Exception:
            pass

    # Allow scaling along exactly one axis: prompt_len, max_gen_len, or batch_sizes.
    prompt_lens = parse_batch_sizes(args.prompt_len)
    max_gen_lens = parse_batch_sizes(args.max_gen_len)
    batch_sizes = parse_batch_sizes(args.batch_sizes)

    num_varying = sum(
        int(len(x) > 1) for x in (prompt_lens, max_gen_lens, batch_sizes)
    )
    if num_varying > 1:
        raise ValueError(
            "Only one of --prompt_len, --max_gen_len, or --batch_sizes may contain multiple values.\n"
            f"Got lengths: prompt_len={len(prompt_lens)}, max_gen_len={len(max_gen_lens)}, batch_sizes={len(batch_sizes)}"
        )

    if len(prompt_lens) > 1:
        axis_name = "prompt_len"
        axis_values = prompt_lens
    elif len(max_gen_lens) > 1:
        axis_name = "max_gen_len"
        axis_values = max_gen_lens
    else:
        axis_name = "batch_size"
        axis_values = batch_sizes

    # Fixed values for non-scaling axes.
    fixed_prompt_len = prompt_lens[0]
    fixed_max_gen_len = max_gen_lens[0]
    fixed_batch_size = batch_sizes[0]

    specs = parse_model_specs(args.models)
    if not specs:
        raise ValueError("--models was provided but no valid specs were parsed")
    model_entries: List[Tuple[str, str]] = [(spec, spec) for spec in specs]

    # Nested structure along the single scaling axis:
    # all_results[axis_value][label] -> throughput
    # all_elapsed[axis_value][label] -> elapsed seconds
    # all_compression[axis_value][label] -> compression ratio (if available)
    # all_cache_elements[axis_value][label] -> number of elements in recurrent/cache memory
    all_results: Dict[int, Dict[str, float]] = {}
    all_elapsed: Dict[int, Dict[str, float]] = {}
    all_compression: Dict[int, Dict[str, float]] = {}
    all_cache_elements: Dict[int, Dict[str, int]] = {}

    print("Batch size; Throughput (tokens/s); Peak memory (GB); CUDA graph")

    # Generate shared base prefill tokens once per axis_value (shape depends on axis).
    # These are later mapped into each model's vocab via modulo, so they're valid for all models.
    prefill_base_by_axis_value: Dict[int, torch.Tensor] = {}
    for axis_value in axis_values:
        if axis_name == "batch_size":
            batch_size = axis_value
            prompt_len = fixed_prompt_len
            max_gen_len = fixed_max_gen_len
        elif axis_name == "prompt_len":
            batch_size = fixed_batch_size
            prompt_len = axis_value
            max_gen_len = fixed_max_gen_len
        elif axis_name == "max_gen_len":
            batch_size = fixed_batch_size
            prompt_len = fixed_prompt_len
            max_gen_len = axis_value
        else:
            raise RuntimeError(f"Unknown axis_name '{axis_name}'")

        # Use CPU to avoid contaminating CUDA peak-memory stats.
        # Keep values large; per-model modulo maps them into vocab range.
        prefill_base_by_axis_value[axis_value] = torch.randint(
            low=0,
            high=2**31 - 1,
            size=(batch_size, prompt_len),
            device="cpu",
            dtype=torch.long,
        )

    for label, spec in model_entries:
        try:
            loaded = load_model_auto(
                spec=spec,
                cache_root=args.cache_root,
                device=args.device,
                dtype=dtype,
            )
            if loaded is None:
                continue
            resolved_label, model, model_type, source = loaded
            if model_type == "ark" and args.recurrent_state_dtype is not None:
                model.config.recurrent_state_dtype = args.recurrent_state_dtype
            if resolved_label != label:
                # Rename any existing entries for this label across all axis values.
                for v in list(all_results.keys()):
                    if label in all_results[v]:
                        all_results[v][resolved_label] = all_results[v].pop(label)
                for v in list(all_elapsed.keys()):
                    if label in all_elapsed[v]:
                        all_elapsed[v][resolved_label] = all_elapsed[v].pop(label)
                for v in list(all_compression.keys()):
                    if label in all_compression[v]:
                        all_compression[v][resolved_label] = all_compression[v].pop(label)
                label = resolved_label
            if args.compile:
                # Some FLA kernels are intentionally torch.compiler.disable()'d.
                # Keep compile enabled while allowing graph breaks so these models
                # can still run with CUDA-graph decode benchmarking.
                model = torch.compile(model)
            print_model_summary(label, model, model_type, source)
        except Exception:
            print(f"\n[error] failed to load {label}: {spec}")
            traceback.print_exc()
            continue

        try:
            for axis_value in axis_values:
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(args.device)

                # Determine concrete shape for this axis value.
                if axis_name == "batch_size":
                    batch_size = axis_value
                    prompt_len = fixed_prompt_len
                    max_gen_len = fixed_max_gen_len
                elif axis_name == "prompt_len":
                    batch_size = fixed_batch_size
                    prompt_len = axis_value
                    max_gen_len = fixed_max_gen_len
                elif axis_name == "max_gen_len":
                    batch_size = fixed_batch_size
                    prompt_len = fixed_prompt_len
                    max_gen_len = axis_value
                else:
                    raise RuntimeError(f"Unknown axis_name '{axis_name}'")

                # Recurrent / cache memory size (elements) for this (axis_value, label)
                max_cache_len = prompt_len + max_gen_len + max(args.warmup_steps, 0) + 1
                if model_type == "gla":
                    all_cache_elements.setdefault(axis_value, {})[label] = cache_elements_gla(
                        model.config, batch_size
                    )
                elif model_type == "forgetting_transformer":
                    all_cache_elements.setdefault(axis_value, {})[label] = cache_elements_fox(
                        model.config, batch_size, max_cache_len
                    )
                # Ark: filled from metrics["cache_elements"] after benchmark (from static cache _n_valid/_pos)

                metrics = benchmark_decode_throughput(
                    model=model,
                    batch_size=batch_size,
                    prompt_len=prompt_len,
                    max_gen_len=max_gen_len,
                    device=args.device,
                    warmup_steps=args.warmup_steps,
                    use_cuda_graph=not args.no_cuda_graph,
                    prefill_input_ids_base=prefill_base_by_axis_value[axis_value],
                )
                tps = metrics["throughput_toks_per_s"]
                state_numel_single_seq = int(metrics.get("state_numel_single_seq", 0))
                kv_cache_numel_single_seq = int(metrics.get("kv_cache_numel_single_seq", 0))
                peak = metrics["peak_gb"]
                graph_flag = "yes" if metrics["graph_enabled"] > 0 else "no"
                is_compiled = "yes" if args.compile else "no"
                all_results.setdefault(axis_value, {})[label] = tps
                all_elapsed.setdefault(axis_value, {})[label] = metrics["elapsed_s"]
                if metrics.get("compression_ratio") is not None:
                    all_compression.setdefault(axis_value, {})[label] = float(metrics["compression_ratio"])
                if metrics.get("cache_elements") is not None:
                    all_cache_elements.setdefault(axis_value, {})[label] = int(metrics["cache_elements"])
                comp_ratio = f"{metrics['compression_ratio'] * 100.0:.1f}%" if metrics.get('compression_ratio') is not None else 'N/A'

                print(
                    f"{label} | {axis_name}={axis_value} | "
                    f"batch={batch_size}, prompt_len={prompt_len}, max_gen_len={max_gen_len}; "
                    f"tps={tps:.2f}; state_numel={state_numel_single_seq}; kv_cache_numel={kv_cache_numel_single_seq}; "
                    f"peak_gb={peak:.2f}; is_cg={graph_flag}; is_compiled={is_compiled}; comp_ratio={comp_ratio}"
                )
        except Exception as exc:
            if is_oom_error(exc):
                print(f"{label} | {axis_name}={axis_value}; CUDA out of memory")
                continue
            print(f"{label} | {axis_name}={axis_value}; ERROR")
            traceback.print_exc()
            raise

        del model
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Pretty-print a single set of tables along the chosen axis.
    ordered_axis_vals = sorted(all_results.keys())
    if not ordered_axis_vals:
        return

    # Throughput table.
    labels = sorted({lbl for d in all_results.values() for lbl in d.keys()})
    if not labels:
        return
    col_width = max(12, max(len(lbl) for lbl in labels))
    print(f"\n=== Decode Throughput Comparison (tokens/s, higher is better ↑) vs {axis_name} ===")
    header = f"{axis_name:>10} | " + " | ".join(f"{lbl:>{col_width}}" for lbl in labels)
    print(header)
    print("-" * len(header))
    for v in ordered_axis_vals:
        row_vals = []
        row = all_results.get(v, {})
        for lbl in labels:
            if lbl in row:
                row_vals.append(f"{row[lbl]:>{col_width}.2f}")
            else:
                row_vals.append(f"{'-':>{col_width}}")
        print(f"{v:>10} | " + " | ".join(row_vals))

    # Average decode time per generated token (ms/token).
    print(f"\n=== Decode Average Step Time (ms/token, lower is better ↓) vs {axis_name} ===")
    header = f"{axis_name:>10} | " + " | ".join(f"{lbl:>{col_width}}" for lbl in labels)
    print(header)
    print("-" * len(header))
    for v in ordered_axis_vals:
        row_vals = []
        row = all_elapsed.get(v, {})
        # Effective gen length for this row.
        if axis_name == "max_gen_len":
            gen_len_for_row = v
        else:
            gen_len_for_row = fixed_max_gen_len
        for lbl in labels:
            if lbl in row:
                ms_per_token = (row[lbl] / gen_len_for_row) * 1000.0
                row_vals.append(f"{ms_per_token:>{col_width}.3f}")
            else:
                row_vals.append(f"{'-':>{col_width}}")
        print(f"{v:>10} | " + " | ".join(row_vals))

    # Compression ratio (Ark only).
    if all_compression:
        print(f"\n=== Decode Compression Ratio (Ark, higher is better ↑) vs {axis_name} ===")
        header = f"{axis_name:>10} | " + " | ".join(f"{lbl:>{col_width}}" for lbl in labels)
        print(header)
        print("-" * len(header))
        for v in ordered_axis_vals:
            row_vals = []
            row = all_compression.get(v, {})
            for lbl in labels:
                if lbl in row:
                    row_vals.append(f"{row[lbl]:>{col_width}.4f}")
                else:
                    row_vals.append(f"{'-':>{col_width}}")
            print(f"{v:>10} | " + " | ".join(row_vals))

    # Recurrent / cache memory (number of elements) per model per seq len.
    if all_cache_elements:
        print(f"\n=== Recurrent / cache memory (elements, lower is better ↓) vs {axis_name} ===")
        header = f"{axis_name:>10} | " + " | ".join(f"{lbl:>{col_width}}" for lbl in labels)
        print(header)
        print("-" * len(header))
        for v in ordered_axis_vals:
            row_vals = []
            row = all_cache_elements.get(v, {})
            for lbl in labels:
                if lbl in row:
                    row_vals.append(f"{row[lbl]:>{col_width}d}")
                else:
                    row_vals.append(f"{'-':>{col_width}}")
            print(f"{v:>10} | " + " | ".join(row_vals))


if __name__ == "__main__":
    main()
