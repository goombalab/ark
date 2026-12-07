import argparse
import datasets
import gc
import math
import sys
import torch
import warnings

from tqdm import tqdm
from safetensors.torch import load_file
from transformers import AutoTokenizer

from fla.models.gated_deltanet.configuration_gated_deltanet import GatedDeltaNetConfig
from fla.models.gated_deltanet.modeling_gated_deltanet import GatedDeltaNetForCausalLM


def load_gdn_model(config_path: str, weights_path: str, device: str, dtype: str):
    config = GatedDeltaNetConfig.from_pretrained(config_path)
    model = GatedDeltaNetForCausalLM(config)

    state_dict = load_file(weights_path)
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)

    if dtype == "fp16":
        torch_dtype = torch.float16
    elif dtype == "bf16":
        torch_dtype = torch.bfloat16
    elif dtype == "fp32":
        torch_dtype = torch.float32
    else:
        raise ValueError("dtype must be one of: fp16, bf16, fp32")

    model = model.to(device=device, dtype=torch_dtype)
    model.eval()
    return model, config


def concat_dataset_to_stream(ds, max_rows=None, max_total_tokens=None, add_eos_between_rows=False, eos_id=None):
    """
    Concatenate ds["input_ids"] into one long 1D torch.LongTensor.
    - max_rows: limit number of rows used (after any filtering)
    - max_total_tokens: cap total tokens
    - add_eos_between_rows: optional separator token between rows
    """
    stream = []
    rows = ds["input_ids"]
    if max_rows is not None:
        rows = rows[:max_rows]

    for ids in rows:
        if ids:
            stream.extend(ids)
            if add_eos_between_rows and eos_id is not None:
                stream.append(int(eos_id))
        if max_total_tokens is not None and len(stream) >= max_total_tokens:
            break

    if max_total_tokens is not None:
        stream = stream[:max_total_tokens]

    return torch.tensor(stream, dtype=torch.long)


@torch.no_grad()
def compute_perplexity_on_stream(
    stream_ids: torch.Tensor,  # (N,)
    model,
    tokenizer,
    add_start_token: bool = False,
    device: str = "cuda",
    max_length: int = 8192,
    sliding_window: int = 256,
    aggressive_memory: bool = False,
    hide_progress: bool = False,
):
    if add_start_token:
        assert tokenizer.bos_token_id is not None, "Tokenizer must have BOS if add_start_token=True"
        max_tokenized_len = max_length - 1
    else:
        max_tokenized_len = max_length

    N = int(stream_ids.numel())
    if N < 2:
        return {"mean_perplexity": float("nan"), "total_tokens": 0, "stream_tokens": N}

    total_nll = 0.0
    total_tokens = 0

    prev_end_loc = 0
    pbar = tqdm(total=N, disable=hide_progress)

    for begin_loc in range(0, N, sliding_window):
        end_loc = min(begin_loc + max_tokenized_len, N)
        trg_len = end_loc - prev_end_loc

        if end_loc - begin_loc < 2:
            break

        input_ids = stream_ids[begin_loc:end_loc].unsqueeze(0).to(device)  # (1, L)

        if add_start_token:
            bos = torch.tensor([[tokenizer.bos_token_id]], device=device, dtype=torch.long)
            input_ids = torch.cat([bos, input_ids], dim=1)

        attention_mask = torch.ones_like(input_ids, device=device)

        # Only score "new" tokens in this window (avoid double-counting overlap)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100

        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
        logits = out.logits  # (1, L, V)

        # Next-token alignment
        logits = logits[..., :-1, :].contiguous()
        targets = target_ids[..., 1:].contiguous()

        loss_sum = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            reduction="mean",
            ignore_index=-100,
        )
        valid = (targets.view(-1) != -100).sum().item()

        total_nll += float(loss_sum.item())
        total_tokens += int(valid)

        if aggressive_memory:
            del out, logits, targets, input_ids, target_ids, attention_mask
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        if total_tokens > 0:
            ppl = float(math.exp(total_nll / total_tokens))
            pbar.set_postfix(ppl=ppl)

        prev_end_loc = end_loc
        pbar.update(min(sliding_window, N - begin_loc))
        if end_loc == N:
            break

    pbar.close()
    ppl = float(math.exp(total_nll / max(1, total_tokens)))
    return {"mean_perplexity": ppl, "total_tokens": total_tokens, "stream_tokens": N}


def main(args):
    # Device
    if args.device in ["gpu", "cuda"]:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = "cpu"

    # Tokenizer (must match training)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load dataset
    input_texts = datasets.load_dataset(args.dataset, name=args.subset, split=args.split)

    def tokenize(example):
        tokenized = tokenizer(
            example[args.feature],
            add_special_tokens=False,
            padding=False,             # IMPORTANT for stream concat
            truncation=False,
            max_length=sys.maxsize,
            return_attention_mask=False,
        )
        example["input_ids"] = tokenized["input_ids"]
        example["tokenized_len"] = len(tokenized["input_ids"])
        return example

    input_texts = input_texts.map(tokenize, num_proc=args.num_proc)

    if args.dataset_min_tokens:
        input_texts = input_texts.filter(
            lambda x: x["tokenized_len"] >= args.dataset_min_tokens, num_proc=args.num_proc
        )

    if args.samples:
        input_texts = input_texts.select(range(min(args.samples, len(input_texts))))

    # Print row stats
    lens = [len(x) for x in input_texts["input_ids"]]
    if len(lens) > 0:
        print("Row token lengths: min", min(lens), "mean", sum(lens) / len(lens), "max", max(lens))

    # Build long stream (IMPORTANT)
    stream = concat_dataset_to_stream(
        input_texts,
        max_rows=None,
        max_total_tokens=args.stream_tokens,
        add_eos_between_rows=args.add_eos_between_rows,
        eos_id=tokenizer.eos_token_id,
    )
    print("Total stream tokens:", int(stream.numel()))
    if int(stream.numel()) < args.max_tokens + 1:
        print(f"[WARN] Stream has only {int(stream.numel())} tokens, < max_tokens={args.max_tokens}. "
              f"Increase --samples (or remove it) and/or increase --stream-tokens.")

    # Decide which max_length values to evaluate
    if args.tokens_step:
        tokens = list(range(args.min_tokens, args.max_tokens + 1, args.tokens_step))
    else:
        tokens = [args.min_tokens]
        while tokens[-1] < args.max_tokens:
            nxt = tokens[-1] * 2
            if nxt <= args.max_tokens:
                tokens.append(nxt)
            else:
                break

    # Load GDN model
    model, config = load_gdn_model(args.config_path, args.weights_path, device=device, dtype=args.dtype)

    # Sanity check: vocab sizes
    if getattr(config, "vocab_size", None) is not None and tokenizer.vocab_size != config.vocab_size:
        print(f"[WARN] tokenizer.vocab_size ({tokenizer.vocab_size}) != model vocab_size ({config.vocab_size}). "
              "Perplexity will be invalid if tokenizer mismatches training.")

    results = []
    for max_len in tqdm(tokens, desc="Max tokens", disable=args.hide_progress):
        if device == "cuda":
            torch.cuda.empty_cache()

        out = compute_perplexity_on_stream(
            stream_ids=stream,
            model=model,
            tokenizer=tokenizer,
            add_start_token=args.add_start_token,
            device=device,
            max_length=max_len,
            sliding_window=args.sliding_window,
            aggressive_memory=args.aggressive_memory,
            hide_progress=args.hide_progress,
        )
        ppl = out["mean_perplexity"]
        print(f"max_length={max_len} ppl={ppl} (tokens_scored={out['total_tokens']}, stream_tokens={out['stream_tokens']})")
        results.append((max_len, ppl))

    # Write CSV
    if args.output_file:
        import pandas as pd
        pd.DataFrame(results, columns=["max_length", "mean_ppl"]).to_csv(args.output_file, index=False)
        print("Saved:", args.output_file)


if __name__ == "__main__":
    warnings.simplefilter("ignore")

    parser = argparse.ArgumentParser()

    # model
    parser.add_argument("--config-path", type=str, required=True)
    parser.add_argument("--weights-path", type=str, required=True)
    parser.add_argument("--tokenizer-dir", type=str, required=True)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "gpu", "cpu"])

    # dataset
    parser.add_argument("--dataset", type=str, default="wikitext")
    parser.add_argument("--subset", type=str, default="wikitext-103-raw-v1")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--feature", type=str, default="text")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--num-proc", type=int, default=8)
    parser.add_argument("--dataset-min-tokens", type=int)

    # stream control
    parser.add_argument("--stream-tokens", type=int, default=2_000_000,
                        help="How many total tokens to concatenate into one long stream for evaluation")
    parser.add_argument("--add-eos-between-rows", action="store_true",
                        help="Append EOS token between dataset rows when concatenating")

    # eval
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--min-tokens", type=int, default=256)
    parser.add_argument("--tokens-step", type=int)
    parser.add_argument("--sliding-window", type=int, default=256)
    parser.add_argument("--add-start-token", action="store_true")
    parser.add_argument("--aggressive-memory", action="store_true")
    parser.add_argument("--hide-progress", action="store_true")

    # output
    parser.add_argument("--output-file", type=str)

    main(parser.parse_args())
