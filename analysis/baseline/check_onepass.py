"""Can the model list all n-queens solutions in one reply, without code? Root prompt only, per n and thinking mode.

    GPUS=0,1,2,3,6,7 bash run_local.sh analysis/baseline/check_onepass.py --n 4 5 6 7 8 --samples 50
    bash run_local.sh analysis/baseline/check_onepass.py --thinking off --samples 200      # one GPU, thinking off only

Each (n, thinking) cell samples `--samples` replies to ONEPASS_PROMPT. Every board in a reply is parsed
(queens.parse_boards: [...] lists, else integer-only lines). Per reply: boards listed, distinct boards, distinct
correct solutions, distinct wrong boards, coverage = correct / all solutions, precision = correct / distinct listed,
exact = every solution and nothing wrong, has_code = a python code block or a `def` line anywhere in the reply.
Per cell: means of those, the share of complete (coverage 1) and exact replies, and union coverage (distinct
solutions found by any reply of the cell).

Replies are long: n = 8 has 92 solutions (~2-3k tokens to list) and thinking may use far more, so max_tokens is
16384 (off) / 32768 (on) and the default n stops at 8. With thinking on, a reply still thinking at 32768 tokens is
forced to answer within --answer_tokens (4096, enough to list 92 boards; 0 = off); a reply cut off while listing
continues for up to as many tokens. `forced` / `continued` give their shares. Generation, seeds and sharding: nqueens/sampling.py. Results
in <out>/: onepass.csv, replies.parquet, config.json; default <out> is
/data/danyoungday/results/nqueens/onepass/<model>_T<T>_<modes>.
"""
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root

from nqueens.queens import all_solutions, board_key, parse_boards  # noqa: E402
from nqueens.sampling import run  # noqa: E402

ONEPASS_PROMPT = ("Find all solutions to the {n}-queens puzzle: every way to place {n} queens on an {n}x{n} "
                  "chessboard so that no two queens attack each other (no two share a row, column or diagonal). "
                  "Do not write or run code; work the solutions out yourself. Reply with only the solutions, one per "
                  "line, each as a list of {n} numbers where the i-th number is the column (1 to {n}) of the queen "
                  "in row i.")
CODE = re.compile(r"```\s*(?:python|py)\b|^\s*def \w+\(", re.MULTILINE)
PRINT_COLS = ["n", "thinking", "samples", "total_solutions", "answered", "mean_listed", "mean_coverage", "complete",
              "exact", "mean_precision", "mean_wrong", "union_coverage", "truncated", "forced", "has_code",
              "mean_tokens"]


def reply_metrics(reply: str, n: int, thinking: bool, solutions: set) -> dict:
    parsed = parse_boards(reply, n, thinking)
    has_code = bool(CODE.search(reply))
    if parsed is None:  # cut off while thinking: no answer
        return {"answered": False, "n_listed": 0, "n_distinct": 0, "n_correct": 0, "n_wrong": 0, "n_bad_lists": 0,
                "coverage": 0.0, "precision": float("nan"), "exact": False, "has_code": has_code, "correct": "",
                "wrong": ""}
    boards, n_bad = parsed
    distinct = list(dict.fromkeys(boards))
    correct = [b for b in distinct if b in solutions]
    wrong = [b for b in distinct if b not in solutions]
    return {
        "answered": True, "n_listed": len(boards), "n_distinct": len(distinct), "n_correct": len(correct),
        "n_wrong": len(wrong), "n_bad_lists": n_bad, "coverage": len(correct) / len(solutions),
        "precision": len(correct) / len(distinct) if distinct else float("nan"),
        "exact": len(correct) == len(solutions) and not wrong, "has_code": has_code,
        "correct": ";".join(map(board_key, correct)), "wrong": ";".join(map(board_key, wrong)),
    }


def summarize(df: pd.DataFrame, n: int, thinking: bool) -> dict:
    """One row of the one-pass table from the replies (with reply_metrics columns) of one (n, thinking) cell."""
    total = len(all_solutions(n))
    union = {b for s in df.correct if s for b in s.split(";")}
    wrong = Counter(b for s in df.wrong if s for b in s.split(";"))
    return {
        "n": n, "thinking": thinking, "samples": len(df), "total_solutions": total,
        "answered": float(df.answered.mean()), "mean_listed": float(df.n_listed.mean()),
        "mean_coverage": float(df.coverage.mean()), "median_coverage": float(df.coverage.median()),
        "complete": float((df.coverage == 1).mean()), "exact": float(df.exact.mean()),
        "mean_precision": float(np.nanmean(df.precision)) if df.precision.notna().any() else float("nan"),
        "mean_wrong": float(df.n_wrong.mean()), "mean_duplicates": float((df.n_listed - df.n_distinct).mean()),
        "union_coverage": len(union) / total, "union_solutions": len(union),
        "truncated": float((df.finish_reason == "length").mean()), "has_code": float(df.has_code.mean()),
        "forced": float(df.forced.mean()) if "forced" in df else 0.0,
        "continued": float(df.continued.mean()) if "continued" in df else 0.0,
        "mean_tokens": float(df.n_tokens.mean()), "max_tokens_used": int(df.n_tokens.max()),
        "top_wrong": wrong.most_common(3),
    }


def analyze(args, replies: pd.DataFrame):
    sols = {n: set(all_solutions(n)) for n in args.n}
    metrics = pd.DataFrame([reply_metrics(t, n, bool(th), sols[n])
                            for t, n, th in zip(replies.reply, replies.n, replies.thinking)], index=replies.index)
    replies = pd.concat([replies, metrics], axis=1)
    rows = []
    for mode in args.thinking:
        thinking = mode == "on"
        for n in args.n:
            row = summarize(replies[(replies.thinking == thinking) & (replies.n == n)], n, thinking)
            rows.append(row)
            print(f"[onepass] n={n:<2d} thinking {mode:<3s}  answered {row['answered']:6.1%}  listed "
                  f"{row['mean_listed']:6.1f}  coverage {row['mean_coverage']:6.1%} (complete {row['complete']:5.1%}, "
                  f"exact {row['exact']:5.1%})  precision {row['mean_precision']:6.1%}  union "
                  f"{row['union_solutions']}/{row['total_solutions']}  truncated {row['truncated']:5.1%}  forced "
                  f"{row['forced']:5.1%}  code "
                  f"{row['has_code']:5.1%}  tokens {row['mean_tokens']:.0f} (max {row['max_tokens_used']})")
            if row["top_wrong"]:
                print(f"           top wrong boards {row['top_wrong']}")
    return replies, pd.DataFrame(rows), PRINT_COLS


def main(argv=None):
    return run(argv, doc=__doc__, prompt=ONEPASS_PROMPT, analyze=analyze, results_subdir="onepass",
               table_name="onepass.csv", n=[4, 5, 6, 7, 8], samples=50, max_tokens_off=16384, max_tokens_on=32768,
               answer_tokens=4096)


if __name__ == "__main__":
    main()
