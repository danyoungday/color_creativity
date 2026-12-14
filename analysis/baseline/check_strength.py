"""Can the model solve n-queens at all? Root prompt only (no example), for each n and thinking mode.

    bash run_local.sh analysis/baseline/check_strength.py --model Qwen/Qwen3-8B --n 4 5 6 7 8 9 10 --samples 200
    GPUS=0,1,2,3,6,7 bash run_local.sh analysis/baseline/check_strength.py --n 4 5 6 7 8 9 10 --samples 200   # 6 GPUs

Each (n, thinking) cell samples `--samples` replies to the search's root prompt (pure temperature sampling by
default) and reports: well-formed rate, solution rate, distinct solutions found / all solutions (coverage), mean
conflicts of well-formed non-solutions, truncated rate (hit max_tokens), mean reply tokens, the most common boards
and the most common malformed answers. Thinking on is roughly 100-1000x more tokens per reply than thinking off.
With thinking on, a reply still thinking at max_tokens_on (16384) is forced to answer within --answer_tokens (256;
0 = off); `forced` is the share of such replies.

Generation, seeds and sharding across GPUs: nqueens/sampling.py. Results in <out>/: strength.csv,
replies.parquet, config.json; default <out> is /data/danyoungday/results/nqueens/strength/<model>_T<T>_<modes>.
"""
import os
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root

from nqueens.llm import ROOT_PROMPT  # noqa: E402
from nqueens.queens import (BOARD, MALFORMED, SOLUTION, all_solutions, answer_text, board_key,  # noqa: E402
                            classify, parse_board, parse_key)
from nqueens.sampling import run  # noqa: E402

PRINT_COLS = ["n", "thinking", "samples", "well_formed", "solution_rate", "distinct_solutions", "total_solutions",
              "coverage", "mean_conflicts_nonsolution", "truncated", "forced", "mean_tokens"]


def summarize(df: pd.DataFrame, n: int, thinking: bool) -> dict:
    """One row of the strength table from the replies of one (n, thinking) cell."""
    sols = set(all_solutions(n))
    k = len(df)
    found = {parse_key(b) for b in df.board[df.status == SOLUTION]}
    assert found <= sols, "a reply classified as a solution is not one"
    conflicts = df.n_conflicts[df.status == BOARD]
    malformed = Counter((answer_text(t, thinking) or "<no answer>")[:80] for t in df.reply[df.status == MALFORMED])
    return {
        "n": n, "thinking": thinking, "samples": k,
        "well_formed": float((df.status != MALFORMED).mean()), "solution_rate": float((df.status == SOLUTION).mean()),
        "distinct_solutions": len(found), "total_solutions": len(sols),
        "coverage": len(found) / len(sols) if sols else float("nan"),
        "mean_conflicts_nonsolution": float(conflicts.mean()) if len(conflicts) else float("nan"),
        "truncated": float((df.finish_reason == "length").mean()),
        "forced": float(df.forced.mean()) if "forced" in df else 0.0,
        "mean_tokens": float(df.n_tokens.mean()),
        "max_tokens_used": int(df.n_tokens.max()),
        "top_boards": Counter(df.board[df.status != MALFORMED]).most_common(5),
        "top_malformed": malformed.most_common(3),
    }


def analyze(args, replies: pd.DataFrame):
    boards = [parse_board(t, n, bool(th)) for t, n, th in zip(replies.reply, replies.n, replies.thinking)]
    status, conflicts = zip(*map(classify, boards)) if boards else ((), ())
    replies = replies.assign(board=[board_key(b) for b in boards], status=list(status), n_conflicts=list(conflicts))
    rows = []
    for mode in args.thinking:
        thinking = mode == "on"
        for n in args.n:
            row = summarize(replies[(replies.thinking == thinking) & (replies.n == n)], n, thinking)
            rows.append(row)
            print(f"[strength] n={n:<2d} thinking {mode:<3s}  well-formed {row['well_formed']:6.1%}  solutions "
                  f"{row['solution_rate']:6.1%}  distinct {row['distinct_solutions']}/{row['total_solutions']}  "
                  f"truncated {row['truncated']:5.1%}  forced {row['forced']:5.1%}  tokens {row['mean_tokens']:.0f} (max {row['max_tokens_used']})")
            print(f"           top boards {row['top_boards']}")
            if row["top_malformed"]:
                print(f"           top malformed {row['top_malformed']}")
    return replies, pd.DataFrame(rows), PRINT_COLS


def main(argv=None):
    return run(argv, doc=__doc__, prompt=ROOT_PROMPT, analyze=analyze, results_subdir="strength",
               table_name="strength.csv", n=[4, 5, 6, 7, 8, 9, 10], samples=200, max_tokens_off=64,
               max_tokens_on=16384, answer_tokens=256)


if __name__ == "__main__":
    main()
