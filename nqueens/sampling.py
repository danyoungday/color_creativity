"""Sample many replies to one no-example prompt per (n, thinking mode), split across GPUs.

Shared by analysis/baseline/check_strength.py (one board per reply) and analysis/baseline/check_onepass.py (every solution in one
reply). A script supplies its user-message template ({n} is filled in) and `analyze(args, replies)`, which turns the
merged raw replies into (replies with parsed columns, summary table, columns to print).

All n of one thinking mode go to vLLM as one batch, so the GPU waits for the longest reply once per mode rather than
once per n. Reply i of cell (n, thinking) always gets seed (seed << 32) + (2n + thinking) * 1e6 + i. With thinking on
and --answer_tokens > 0, a reply that hits max_tokens is budget-forced (llm.py): it gets up to answer_tokens more
tokens to answer, after FORCE_ANSWER if it was still thinking (columns forced / continued).

Sharding (run_local.sh does this when GPUS lists several GPUs): `--n_shards N --shard k` generates only the replies
with i % N == k and writes <out>/shards/shard_<k>_of_<N>.parquet (+ .json with its arguments); a shard already on
disk with the same arguments is kept, so a rerun after a failure redoes only what is missing (--overwrite
regenerates). `--n_shards N --merge` (CPU, no model) checks that every shard is there with the same arguments and
writes the results. Seeds do not depend on the sharding, so N shards give the same replies as one process. With
N = 1 one process generates and merges.

Results in <out>/: replies.parquet, <table_name>, config.json.
"""
import argparse
import glob
import json
import os
import time

import pandas as pd

from .llm import QueensLLM

RESULTS = "/data/danyoungday/results/nqueens"
SHARD_KEYS = ("model", "n", "samples", "thinking", "temperature", "top_p", "top_k", "max_tokens_off",
              "max_tokens_on", "answer_tokens", "seed")  # arguments every shard of one result must share (+ prompt)
LATE_KEYS = {"answer_tokens": 0}  # added after the first shards were written: a missing key means this value
RAW_COLUMNS = ["n", "thinking", "i", "reply", "n_tokens", "finish_reason", "forced", "continued"]


def reply_seed(seed: int, n: int, thinking: bool, i: int) -> int:
    return (seed << 32) + (2 * n + int(thinking)) * 1_000_000 + i


def make_parser(doc: str, *, n, samples: int, max_tokens_off: int, max_tokens_on: int,
                answer_tokens: int = 0) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n", type=int, nargs="+", default=list(n))
    ap.add_argument("--samples", type=int, default=samples, help="replies per (n, thinking) cell")
    ap.add_argument("--thinking", nargs="+", choices=["off", "on"], default=["off", "on"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=0, help="0 = off")
    ap.add_argument("--max_tokens_off", type=int, default=max_tokens_off)
    ap.add_argument("--max_tokens_on", type=int, default=max_tokens_on, help="thinking budget (thinking on)")
    ap.add_argument("--answer_tokens", type=int, default=answer_tokens,
                    help="thinking on: tokens to answer after a reply hits max_tokens_on (budget forcing); 0 = off")
    ap.add_argument("--max_model_len", type=int, default=None,
                    help="default: the largest max_tokens in use (+ answer_tokens with thinking on) + 4096")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--merge", action="store_true", help="only merge the shards of a finished sharded run (CPU)")
    ap.add_argument("--overwrite", action="store_true", help="regenerate a shard even if it is already on disk")
    ap.add_argument("--progress_every", type=float, default=30, help="seconds between progress-bar updates")
    return ap


def finish_args(args, results_subdir: str):
    if args.samples >= 1_000_000:
        raise ValueError("--samples must be < 1e6 (see reply_seed)")
    if not 0 <= args.shard < args.n_shards:
        raise ValueError(f"need 0 <= shard < n_shards, got shard {args.shard}, n_shards {args.n_shards}")
    args.thinking = list(dict.fromkeys(args.thinking))
    args.out = args.out or os.path.join(RESULTS, results_subdir, f"{args.model.split('/')[-1]}_T{args.temperature:g}_"
                                        + "-".join(args.thinking))
    used = [args.max_tokens_on + args.answer_tokens if m == "on" else args.max_tokens_off for m in args.thinking]
    args.max_model_len = args.max_model_len or max(used) + 4096
    return args


def shard_paths(args, k: int) -> tuple[str, str]:
    base = os.path.join(args.out, "shards", f"shard_{k}_of_{args.n_shards}")
    return base + ".parquet", base + ".json"


def _differences(meta: dict, args, prompt, keys=SHARD_KEYS) -> dict:
    diff = {k: (meta.get(k, LATE_KEYS.get(k)), getattr(args, k)) for k in keys
            if meta.get(k, LATE_KEYS.get(k)) != getattr(args, k)}
    if meta.get("prompt", prompt) != prompt:  # shards written before the prompt was recorded count as matching
        diff["prompt"] = (meta["prompt"], prompt)
    return diff


def generate_shard(args, prompt: str) -> None:
    """Generate this shard's replies (i % n_shards == shard) for every cell; one vLLM batch per thinking mode."""
    t0 = time.time()
    tag = f"[shard {args.shard}/{args.n_shards}]" if args.n_shards > 1 else "[sampling]"
    pq, js = shard_paths(args, args.shard)
    if os.path.exists(pq) and os.path.exists(js) and not args.overwrite:
        with open(js) as f:
            if not _differences(json.load(f), args, prompt):
                print(f"{tag} {pq} is already done; keeping it (--overwrite to regenerate)", flush=True)
                return
    llm = QueensLLM(args.model, root_prompt=prompt, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                    answer_tokens=args.answer_tokens, gpu_memory_utilization=args.gpu_memory_utilization,
                    max_model_len=args.max_model_len, seed=args.seed)
    idx = [i for i in range(args.samples) if i % args.n_shards == args.shard]
    recs = []
    for mode in args.thinking:
        thinking = mode == "on"
        reqs = [(n, i) for n in args.n for i in idx]
        print(f"{tag} thinking {mode}: {len(reqs)} replies ({len(idx)} per n) in one batch", flush=True)
        tm = time.time()
        replies = llm.propose([n for n, _ in reqs], [None] * len(reqs),
                              seeds=[reply_seed(args.seed, n, thinking, i) for n, i in reqs], enable_thinking=thinking,
                              max_tokens=args.max_tokens_on if thinking else args.max_tokens_off,
                              progress=args.progress_every)
        recs += [{"n": n, "thinking": thinking, "i": i, "reply": r.text, "n_tokens": r.n_tokens,
                  "finish_reason": r.finish_reason, "forced": r.forced, "continued": r.continued}
                 for (n, i), r in zip(reqs, replies)]
        print(f"{tag} thinking {mode} done in {time.time() - tm:.0f}s", flush=True)
    df = pd.DataFrame(recs, columns=RAW_COLUMNS)
    os.makedirs(os.path.dirname(pq), exist_ok=True)
    df.to_parquet(pq + ".tmp", index=False)
    os.replace(pq + ".tmp", pq)
    with open(js, "w") as f:
        json.dump({**{k: getattr(args, k) for k in SHARD_KEYS}, "prompt": prompt, "shard": args.shard,
                   "n_shards": args.n_shards, "max_model_len": args.max_model_len,
                   "seconds": round(time.time() - t0, 1)}, f, indent=2)
    print(f"{tag} wrote {pq} ({time.time() - t0:.0f}s)", flush=True)


def load_shards(args, prompt: str) -> tuple[pd.DataFrame, list[dict]]:
    """Every shard of this run, checked (same arguments, one reply per (thinking, n, i)) and combined."""
    parts, metas = [], []
    for k in range(args.n_shards):
        pq, js = shard_paths(args, k)
        if not (os.path.exists(pq) and os.path.exists(js)):
            raise FileNotFoundError(f"shard {k} of {args.n_shards} is missing ({pq}); found "
                                    f"{sorted(glob.glob(os.path.join(args.out, 'shards', '*.parquet')))}")
        with open(js) as f:
            meta = json.load(f)
        diff = _differences(meta, args, prompt)
        if diff:
            raise ValueError(f"shard {k} was made with different arguments (shard, now): {diff}")
        part = pd.read_parquet(pq)
        for col in ("forced", "continued"):  # shards from before budget forcing
            if col not in part:
                part[col] = False
        parts.append(part[RAW_COLUMNS])
        metas.append(meta)
    replies = pd.concat(parts).sort_values(["thinking", "n", "i"], kind="stable").reset_index(drop=True)
    expected = sorted((m == "on", n, i) for m in args.thinking for n in args.n for i in range(args.samples))
    got = sorted(zip(replies.thinking.astype(bool), replies.n, replies.i))
    if got != expected:
        raise ValueError(f"shards hold {len(got)} replies, expected {len(expected)} (one per thinking, n, i)")
    return replies, metas


def run(argv, *, doc: str, prompt: str, analyze, results_subdir: str, table_name: str, n, samples: int,
        max_tokens_off: int, max_tokens_on: int, answer_tokens: int):
    """Entry point of a check script: generate this shard, and (unsharded or --merge) analyze and write results."""
    args = finish_args(make_parser(doc, n=n, samples=samples, max_tokens_off=max_tokens_off,
                                   max_tokens_on=max_tokens_on, answer_tokens=answer_tokens).parse_args(argv),
                       results_subdir)
    if not args.merge:
        generate_shard(args, prompt)
        if args.n_shards > 1:
            print(f"[shard {args.shard}/{args.n_shards}] done; combine with --n_shards {args.n_shards} --merge "
                  "(run_local.sh does this after the last shard)")
            return None
    replies, metas = load_shards(args, prompt)
    replies, table, print_cols = analyze(args, replies)
    os.makedirs(args.out, exist_ok=True)
    table.to_csv(os.path.join(args.out, table_name), index=False)
    replies.to_parquet(os.path.join(args.out, "replies.parquet"), index=False)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**{k: getattr(args, k) for k in SHARD_KEYS}, "prompt": prompt, "n_shards": args.n_shards,
                   "max_model_len": args.max_model_len, "shard_seconds": [m.get("seconds") for m in metas]},
                  f, indent=2)
    print(table[print_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"[sampling] wrote {args.out}")
    return table
