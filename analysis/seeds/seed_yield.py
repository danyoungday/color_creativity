"""Seed yield: what does one given board (a "seed") in the prompt lead to?

    GPUS=0,1,2,3 bash run_local.sh analysis/seeds/seed_yield.py --seeds configs/seeds/n7_pilot.yaml
    GPUS=0,1,2,3 bash run_local.sh analysis/seeds/seed_yield.py --seeds configs/seeds/n9_pilot.yaml --prompt reference
    bash run_local.sh analysis/seeds/seed_yield.py --seeds configs/seeds/n7_pilot.yaml        # one GPU

Each seed of the YAML file (n, and seeds: group / board / note) is shown in a prompt and the model answers --replies
times (one board per reply). The root (no board, llm.ROOT_PROMPT) is prompt p = 0, the seeds p = 1, 2, ... in file
order. Groups: `solution` (valid) and `near_miss`, `model`, `random` (invalid); the file is checked. --prompt picks how
a seed is shown (the root prompt is the same in both):
    board      the search's example prompt, llm.EXAMPLE_PROMPT: "Here is a board: [..]." (does not say whether it is a
               solution; the model tends to copy a valid board and discard an invalid one)
    reference  the same, plus "Using it as a reference, give a different board where no two queens attack each
               other." (REFERENCE_PROMPT): build on the board, and leave a valid one for another solution

Solutions count by symmetry class (rotations and reflections are one solution; queens.solution_classes). A reply is
`new_class` when it is a solution whose class differs from the seed's (any solution, for an invalid seed or the
root), so copying or mirroring a valid seed earns nothing. `is_image_of_seed` marks a rotation or reflection of the
seed other than an exact copy.

Seeds: reply k of prompt p uses (seed << 32) + p * 1e6 + k, so splitting across GPUs changes no reply. Budget (thinking
on): --max_tokens 16384 + --answer_tokens 256 forced-answer tokens, as check_strength.py (whose 100 no-example replies
are the larger baseline for the root).

Sharding (run_local.sh with GPUS): the requests (p, k), in order, go to shard j % N == k; each shard is one vLLM
batch, saved at the end, and kept on a rerun with the same arguments (--overwrite regenerates). `--n_shards N --merge`
(CPU) checks and combines the shards and writes the results; rerunning it redoes the analysis without a GPU.

Results in <out>/ (default $RESULTS/seed_yield/<model>_n<n>_T<T>_<on|off>_<seed file name>[_<prompt>]/, no suffix for
the board prompt):
replies.parquet (one row per reply), yield.csv (one row per prompt: seed features, yield, new_yield, copy and image
rates, replies per class c0.., ...), config.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # repo root

from nqueens import sampling  # noqa: E402
from nqueens.llm import EXAMPLE_PROMPT, ROOT_PROMPT, make_reply  # noqa: E402
from nqueens.queens import (SOLUTION, all_solutions, board_key, canonical, images, n_conflicts,  # noqa: E402
                            solution_classes)

_REPLY = " Reply with only"
REFERENCE_SENTENCE = "Using it as a reference, give a different board where no two queens attack each other."
REFERENCE_PROMPT = EXAMPLE_PROMPT.replace(_REPLY, f" {REFERENCE_SENTENCE}{_REPLY}")
PROMPTS = {"board": EXAMPLE_PROMPT, "reference": REFERENCE_PROMPT}
assert EXAMPLE_PROMPT.count(_REPLY) == 1 and REFERENCE_PROMPT.replace(f" {REFERENCE_SENTENCE}", "") == EXAMPLE_PROMPT

GROUPS = {"solution": True, "near_miss": False, "model": False, "random": False}   # group -> seeds must be valid
STRIDE = 1_000_000
META_KEYS = ("model", "n", "replies", "thinking", "temperature", "top_p", "top_k", "max_tokens", "answer_tokens",
             "seed")
RAW_COLUMNS = ["p", "k", "reply", "n_tokens", "finish_reason", "forced", "continued"]
PRINT_COLS = ["group", "seed", "seed_conflicts", "seed_distance", "well_formed", "yield", "new_yield", "copy_rate",
              "image_rate", "classes_reached"]


def reply_seed(seed: int, p: int, k: int) -> int:
    return (seed << 32) + p * STRIDE + k


def load_seeds(path: str) -> tuple[int, list[dict]]:
    """(n, seeds) from a seed file; each seed {group, board (tuple), note}. Raises on a malformed file."""
    with open(path) as f:
        spec = yaml.safe_load(f)
    n = int(spec["n"])
    seeds, seen = [], set()
    for s in spec["seeds"]:
        board, group = tuple(int(c) for c in s["board"]), s["group"]
        if group not in GROUPS:
            raise ValueError(f"seed {list(board)}: group {group!r} is not one of {list(GROUPS)}")
        if len(board) != n or not all(1 <= c <= n for c in board):
            raise ValueError(f"seed {list(board)} is not a board for n = {n}")
        if (n_conflicts(board) == 0) != GROUPS[group]:
            raise ValueError(f"seed {list(board)} ({n_conflicts(board)} conflicts) does not fit group {group!r}, "
                             f"which holds {'solutions' if GROUPS[group] else 'non-solutions'}")
        if board in seen:
            raise ValueError(f"seed {list(board)} is listed twice")
        seen.add(board)
        seeds.append({"group": group, "board": board, "note": str(s.get("note", ""))})
    return n, seeds


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", required=True, help="seed file (YAML: n, seeds: [{group, board, note}])")
    ap.add_argument("--prompt", choices=list(PROMPTS), default="board", help="how a seed is shown (see above)")
    ap.add_argument("--replies", type=int, default=16, help="replies per prompt (each seed and the root)")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--thinking", choices=["on", "off"], default="on")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=0, help="0 = off")
    ap.add_argument("--max_tokens", type=int, default=16384)
    ap.add_argument("--answer_tokens", type=int, default=256,
                    help="thinking on: tokens to answer after a reply hits max_tokens (budget forcing); 0 = off")
    ap.add_argument("--max_model_len", type=int, default=None, help="default: max_tokens + answer_tokens + 4096")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--merge", action="store_true", help="only combine and analyze the shards (CPU)")
    ap.add_argument("--overwrite", action="store_true", help="regenerate this shard even if it is already on disk")
    ap.add_argument("--progress_every", type=float, default=30, help="seconds between progress-bar updates")
    args = ap.parse_args(argv)
    if not 1 <= args.replies < STRIDE:
        raise ValueError(f"--replies must be in 1..{STRIDE - 1}")
    if not 0 <= args.shard < args.n_shards:
        raise ValueError(f"need 0 <= shard < n_shards, got shard {args.shard}, n_shards {args.n_shards}")
    args.n, seeds = load_seeds(args.seeds)
    name = os.path.splitext(os.path.basename(args.seeds))[0]
    args.out = args.out or os.path.join(sampling.RESULTS, "seed_yield", f"{args.model.split('/')[-1]}_n{args.n}_"
                                        f"T{args.temperature:g}_{args.thinking}_{name}"
                                        + ("" if args.prompt == "board" else f"_{args.prompt}"))
    args.max_model_len = args.max_model_len or args.max_tokens + args.answer_tokens + 4096
    return args, seeds


def run_meta(args, seeds) -> dict:
    """What every shard of one result must share."""
    return {**{k: getattr(args, k) for k in META_KEYS},
            "seeds": [[s["group"], board_key(s["board"])] for s in seeds],
            "root_prompt": ROOT_PROMPT, "example_prompt": PROMPTS[args.prompt]}


def differences(meta: dict, want: dict) -> dict:
    return {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}


def requests(args, seeds) -> list[tuple[int, int]]:
    """Every (p, k): p = 0 the root, p = 1.. the seeds; k = reply index."""
    return [(p, k) for p in range(len(seeds) + 1) for k in range(args.replies)]


def generate_shard(args, seeds) -> None:
    t0 = time.time()
    tag = f"[shard {args.shard}/{args.n_shards}]" if args.n_shards > 1 else "[seed_yield]"
    pq, js = sampling.shard_paths(args, args.shard)
    want = run_meta(args, seeds)
    if os.path.exists(pq) and os.path.exists(js) and not args.overwrite:
        with open(js) as f:
            if not differences(json.load(f), want):
                print(f"{tag} {pq} is already done; keeping it (--overwrite to regenerate)", flush=True)
                return
    examples = [None] + [s["board"] for s in seeds]
    mine = [r for j, r in enumerate(requests(args, seeds)) if j % args.n_shards == args.shard]
    print(f"{tag} n {args.n}, thinking {args.thinking}: {len(mine)} replies ({len(examples)} prompts x "
          f"{args.replies}, this shard's share) in one batch", flush=True)
    llm = sampling.QueensLLM(args.model, example_prompt=PROMPTS[args.prompt], temperature=args.temperature,
                             top_p=args.top_p, top_k=args.top_k, answer_tokens=args.answer_tokens,
                             gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len,
                             seed=args.seed)
    replies = llm.propose(args.n, [examples[p] for p, _ in mine], seeds=[reply_seed(args.seed, p, k) for p, k in mine],
                          enable_thinking=args.thinking == "on", max_tokens=args.max_tokens,
                          progress=args.progress_every)
    rows = [{"p": p, "k": k, "reply": r.text, "n_tokens": r.n_tokens, "finish_reason": r.finish_reason,
             "forced": r.forced, "continued": r.continued} for (p, k), r in zip(mine, replies)]
    os.makedirs(os.path.dirname(pq), exist_ok=True)
    pd.DataFrame(rows, columns=RAW_COLUMNS).to_parquet(pq + ".tmp", index=False)
    os.replace(pq + ".tmp", pq)
    with open(js + ".tmp", "w") as f:
        json.dump({**want, "shard": args.shard, "n_shards": args.n_shards, "max_model_len": args.max_model_len,
                   "seconds": round(time.time() - t0, 1)}, f, indent=2)
    os.replace(js + ".tmp", js)
    print(f"{tag} wrote {pq} ({time.time() - t0:.0f}s)", flush=True)


def load_shards(args, seeds) -> tuple[pd.DataFrame, list[dict]]:
    """Every shard of this run, checked (same arguments and seeds, each (p, k) exactly once) and combined."""
    want, parts, metas = run_meta(args, seeds), [], []
    for k in range(args.n_shards):
        pq, js = sampling.shard_paths(args, k)
        if not (os.path.exists(pq) and os.path.exists(js)):
            raise FileNotFoundError(f"shard {k} of {args.n_shards} is missing ({pq}); run it first")
        with open(js) as f:
            meta = json.load(f)
        diff = differences(meta, want)
        if diff:
            raise ValueError(f"shard {k} was made with different arguments (shard, now): {diff}")
        parts.append(pd.read_parquet(pq)[RAW_COLUMNS])
        metas.append(meta)
    raw = pd.concat(parts).sort_values(["p", "k"]).reset_index(drop=True)
    if list(zip(raw.p, raw.k)) != requests(args, seeds):
        raise ValueError(f"the shards hold {len(raw)} replies, expected one per (prompt, reply): "
                         f"{len(requests(args, seeds))}")
    return raw, metas


def analyze(args, seeds, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per reply, one row per prompt) from the raw replies."""
    n, thinking = args.n, args.thinking == "on"
    classes = solution_classes(n)
    class_id = {c: i for i, c in enumerate(classes)}
    sols = all_solutions(n)
    prompts = [{"group": "root", "board": None, "note": "no board in the prompt"}] + seeds
    rows = []
    for x in raw.itertuples():
        seed = prompts[x.p]["board"]
        r = make_reply(x.reply, n, thinking, x.n_tokens, x.finish_reason, x.forced, x.continued)
        b = r.board
        cls = class_id[canonical(b)] if r.status == SOLUTION else -1
        seed_cls = class_id[canonical(seed)] if seed is not None and n_conflicts(seed) == 0 else -1
        rows.append({"p": x.p, "k": x.k, "group": prompts[x.p]["group"], "seed": board_key(seed), "reply": x.reply,
                     "board": board_key(b), "status": r.status, "n_conflicts": r.n_conflicts, "cls": cls,
                     "is_copy": b is not None and b == seed,
                     "is_image_of_seed": b is not None and seed is not None and b != seed and b in images(seed),
                     "new_class": cls >= 0 and cls != seed_cls,
                     "hamming_to_seed": (sum(u != v for u, v in zip(b, seed)) if b is not None and seed is not None
                                         else np.nan),
                     "n_tokens": x.n_tokens, "finish_reason": x.finish_reason, "forced": x.forced,
                     "continued": x.continued})
    replies = pd.DataFrame(rows)

    table = []
    for p, g in replies.groupby("p", sort=True):
        seed = prompts[p]["board"]
        sol = g[g.status == SOLUTION]
        row = {"p": p, "group": prompts[p]["group"], "seed": board_key(seed), "note": prompts[p]["note"],
               "seed_conflicts": n_conflicts(seed) if seed is not None else np.nan,
               "seed_distance": (min(sum(u != v for u, v in zip(seed, s)) for s in sols) if seed is not None
                                 else np.nan),
               "seed_class": class_id[canonical(seed)] if seed is not None and n_conflicts(seed) == 0 else -1,
               "replies": len(g), "well_formed": (g.status != "malformed").mean(),
               "yield": (g.status == SOLUTION).mean(), "new_yield": g.new_class.mean(), "copy_rate": g.is_copy.mean(),
               "image_rate": g.is_image_of_seed.mean(),
               "classes_reached": g[g.new_class].cls.nunique()}
        row.update({f"c{i}": int((g.cls == i).sum()) for i in range(len(classes))})
        row.update({"solution_hamming": sol.hamming_to_seed.mean() if len(sol) else np.nan,
                    "forced": g.forced.mean(), "mean_tokens": g.n_tokens.mean(), "max_tokens_used": g.n_tokens.max()})
        table.append(row)
    return replies, pd.DataFrame(table)


def main(argv=None):
    args, seeds = parse_args(argv)
    if not args.merge:
        generate_shard(args, seeds)
        if args.n_shards > 1:
            print(f"[shard {args.shard}/{args.n_shards}] done; combine with --n_shards {args.n_shards} --merge "
                  "(run_local.sh does this after the last shard)")
            return None
    raw, metas = load_shards(args, seeds)
    replies, table = analyze(args, seeds, raw)
    os.makedirs(args.out, exist_ok=True)
    replies.to_parquet(os.path.join(args.out, "replies.parquet"), index=False)
    table.to_csv(os.path.join(args.out, "yield.csv"), index=False)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**run_meta(args, seeds), "prompt": args.prompt, "seed_file": args.seeds,
                   "notes": [s["note"] for s in seeds],
                   "classes": [board_key(c) for c in solution_classes(args.n)], "n_shards": args.n_shards,
                   "max_model_len": args.max_model_len, "shard_seconds": [m.get("seconds") for m in metas]},
                  f, indent=2)
    cols = PRINT_COLS + [f"c{i}" for i in range(len(solution_classes(args.n)))
                         if table[f"c{i}"].any()] + ["mean_tokens"]          # n = 9 has 46 classes: print the used ones
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"[seed_yield] wrote {args.out}")
    return table


if __name__ == "__main__":
    main()
