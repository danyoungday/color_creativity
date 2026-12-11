"""Can the model solve n-queens at all? Root prompt only (no example), for each n and thinking mode.

    bash run_local.sh analysis/check_strength.py --model Qwen/Qwen3-8B --n 4 5 6 7 8 9 10 --samples 200
    bash run_local.sh analysis/check_strength.py --thinking off --samples 1000

Each (n, thinking) cell samples `--samples` replies to the search's root prompt in one vLLM batch (pure temperature
sampling by default, one seed per reply) and reports: well-formed rate, solution rate, distinct solutions found /
all solutions (coverage), mean conflicts of well-formed non-solutions, truncated rate (hit max_tokens), mean reply
tokens, the most common boards and the most common malformed answers. Thinking on is roughly 100x more tokens per
reply than thinking off.

Writes <out>/strength.csv, <out>/replies.parquet and <out>/config.json; default <out> is
/data/danyoungday/results/nqueens/strength/<model>_T<temperature>_<thinking modes>.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nqueens.queens import BOARD, MALFORMED, SOLUTION, all_solutions, answer_text, board_key  # noqa: E402

RESULTS = "/data/danyoungday/results/nqueens"


def summarize(replies, n: int, thinking: bool) -> dict:
    """One row of the strength table from a list of llm.Reply."""
    sols = set(all_solutions(n))
    k = len(replies)
    status = Counter(r.status for r in replies)
    found = {r.board for r in replies if r.status == SOLUTION}
    assert found <= sols, "a reply classified as a solution is not one"
    conflicts = [r.n_conflicts for r in replies if r.status == BOARD]
    malformed = Counter((answer_text(r.text, thinking) or "<no answer>")[:80] for r in replies
                        if r.status == MALFORMED)
    return {
        "n": n, "thinking": thinking, "samples": k,
        "well_formed": 1 - status[MALFORMED] / k, "solution_rate": status[SOLUTION] / k,
        "distinct_solutions": len(found), "total_solutions": len(sols),
        "coverage": len(found) / len(sols) if sols else float("nan"),
        "mean_conflicts_nonsolution": float(np.mean(conflicts)) if conflicts else float("nan"),
        "truncated": sum(r.finish_reason == "length" for r in replies) / k,
        "mean_tokens": float(np.mean([r.n_tokens for r in replies])),
        "top_boards": Counter(board_key(r.board) for r in replies if r.board is not None).most_common(5),
        "top_malformed": malformed.most_common(3),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n", type=int, nargs="+", default=[4, 5, 6, 7, 8, 9, 10])
    ap.add_argument("--samples", type=int, default=200, help="replies per (n, thinking) cell")
    ap.add_argument("--thinking", nargs="+", choices=["off", "on"], default=["off", "on"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=0, help="0 = off")
    ap.add_argument("--max_tokens_off", type=int, default=64)
    ap.add_argument("--max_tokens_on", type=int, default=16384)
    ap.add_argument("--max_model_len", type=int, default=None,
                    help="default: 20480 if thinking is on, else 4096")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.samples >= 1_000_000:
        raise ValueError("--samples must be < 1e6 (per-reply seeds are (seed << 32) + cell * 1e6 + i)")
    modes = [m == "on" for m in dict.fromkeys(args.thinking)]
    out = args.out or os.path.join(RESULTS, "strength", f"{args.model.split('/')[-1]}_T{args.temperature:g}_"
                                   + "-".join("on" if m else "off" for m in modes))
    max_model_len = args.max_model_len or (20480 if any(modes) else 4096)

    from nqueens.llm import QueensLLM

    t0 = time.time()
    llm = QueensLLM(args.model, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                    gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=max_model_len, seed=args.seed)
    rows, recs = [], []
    for thinking in modes:
        for n in args.n:
            tc = time.time()
            seeds = [(args.seed << 32) + (2 * n + thinking) * 1_000_000 + i for i in range(args.samples)]
            replies = llm.propose(n, [None] * args.samples, seeds=seeds, enable_thinking=thinking,
                                  max_tokens=args.max_tokens_on if thinking else args.max_tokens_off)
            row = summarize(replies, n, thinking)
            row["seconds"] = round(time.time() - tc, 1)
            rows.append(row)
            recs += [{"n": n, "thinking": thinking, "i": i, "reply": r.text, "board": board_key(r.board),
                      "status": r.status, "n_conflicts": r.n_conflicts, "n_tokens": r.n_tokens,
                      "finish_reason": r.finish_reason} for i, r in enumerate(replies)]
            print(f"[strength] n={n:<2d} thinking {'on ' if thinking else 'off'}  well-formed "
                  f"{row['well_formed']:6.1%}  solutions {row['solution_rate']:6.1%}  distinct "
                  f"{row['distinct_solutions']}/{row['total_solutions']}  truncated {row['truncated']:5.1%}  "
                  f"tokens {row['mean_tokens']:.0f}  ({row['seconds']:.0f}s)", flush=True)
            print(f"           top boards {row['top_boards']}", flush=True)
            if row["top_malformed"]:
                print(f"           top malformed {row['top_malformed']}", flush=True)

    os.makedirs(out, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "strength.csv"), index=False)
    pd.DataFrame(recs).to_parquet(os.path.join(out, "replies.parquet"), index=False)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**vars(args), "max_model_len": max_model_len, "root_prompt": llm.root_prompt,
                   "seconds": round(time.time() - t0, 1)}, f, indent=2)
    cols = ["n", "thinking", "samples", "well_formed", "solution_rate", "distinct_solutions", "total_solutions",
            "coverage", "mean_conflicts_nonsolution", "truncated", "mean_tokens"]
    print(table[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"[strength] wrote {out}")


if __name__ == "__main__":
    main()
