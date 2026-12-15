"""Multi-turn one-pass baseline: ask for all n-queens solutions --turns times in a row, each time showing the
solutions this trajectory has found so far.

    GPUS=0,1,2,3,6,7 bash run_local.sh analysis/baseline/multi_turn_onepass.py --n 4 5 6 7 8 9 10 --samples 100
    bash run_local.sh analysis/baseline/multi_turn_onepass.py --thinking off --n 4 5 6 7 8   # one GPU, thinking off

A trajectory (n, thinking, i), i < --samples, runs --turns turns (default 10). Turn 0 is check_onepass.py's
ONEPASS_PROMPT, sampled as check_onepass.py samples it (same prompt, seeds and budgets). After each turn, the reply's
correct solutions that the trajectory has not found yet are appended to its found list (wrong boards are dropped),
and the next turn's prompt is the same prompt with that list inserted (EXAMPLES_PROMPT: one board per line, in the
order found; while the list is empty the plain prompt is used again). Every turn is a fresh one-message
conversation: earlier replies and reasoning are not shown, only the found list. The prompt still asks for all
solutions, so a reply may repeat the given ones (n_relisted) besides adding new ones (n_new).

Seeds: turn t of trajectory i uses check_onepass's seed for (n, thinking, i) + t * 2^28. Budgets as check_onepass.py:
16384 tokens (off), 32768 + 4096 forced-answer tokens (on). The found list makes prompts longer; a request's
max_tokens is lowered only if the prompt would not fit in max_model_len otherwise (column max_tokens; `capped`).

Sharding (run_local.sh with GPUS): shard k runs every turn of the trajectories with i % N == k. A shard is saved after
every turn, and a rerun with the same arguments resumes after the last saved turn (--overwrite starts over).
`--n_shards N --merge` (CPU) combines the shards. A rerun that only lowers --samples (same N) also resumes: it keeps
the saved turns of trajectories i < the new --samples (both modes) and drops the rest, so a slow run can be cut
short without losing work. Seeds do not depend on --samples, so the result equals a fresh run with that --samples.

Results in <out>/ (default /data/danyoungday/results/nqueens/multi_turn_onepass/<model>_T<T>_<modes>):
replies.parquet (one row per thinking, n, i, turn: the reply, the given list, check_onepass.reply_metrics columns,
new / n_new, n_relisted, and n_found / found_coverage after the turn), multi_turn.csv (per thinking, n, turn),
config.json.
"""
import json
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # repo root
sys.path.insert(0, HERE)                                    # check_onepass

import check_onepass as onepass  # noqa: E402
from nqueens import sampling  # noqa: E402
from nqueens.queens import all_solutions, format_board, parse_key  # noqa: E402

_REPLY = " Reply with only the solutions"
EXAMPLES_PROMPT = onepass.ONEPASS_PROMPT.replace(
    _REPLY, " Here are the solutions found so far:\n{examples}\n" + _REPLY.lstrip())
PROMPTS = {"first": onepass.ONEPASS_PROMPT, "with_found": EXAMPLES_PROMPT}
TURN_STRIDE = 1 << 28        # seed offset per turn; reply_seed stays below it for n < 130
MAX_TURNS = 15               # 15 * 2^28 + reply_seed < 2^32: turns never reach the next --seed's range
KEYS = sampling.SHARD_KEYS + ("turns",)
COLUMNS = ["n", "thinking", "i", "turn", "reply", "n_tokens", "finish_reason", "forced", "continued", "max_tokens",
           "given", "n_given", "answered", "n_listed", "n_distinct", "n_correct", "n_wrong", "n_bad_lists", "coverage",
           "precision", "exact", "has_code", "correct", "wrong", "new", "n_new", "n_relisted", "n_found",
           "found_coverage"]
PRINT_COLS = ["n", "thinking", "turn", "mean_coverage", "mean_found", "complete", "union_found", "mean_new",
              "relisted", "mean_wrong", "truncated", "capped", "mean_tokens"]

assert onepass.ONEPASS_PROMPT.count(_REPLY) == 1


def keys(joined: str) -> list:
    return [k for k in joined.split(";") if k]


def differences(meta: dict, args) -> dict:
    """Arguments (shard value, now) that differ from a shard's."""
    return sampling._differences(meta, args, PROMPTS, KEYS)


def shrinks_only(diff: dict) -> bool:
    """The rerun only lowers --samples, so the saved turns of the remaining trajectories are still valid."""
    return set(diff) == {"samples"} and diff["samples"][1] < diff["samples"][0]


def turn_seed(seed: int, n: int, thinking: bool, i: int, turn: int) -> int:
    return sampling.reply_seed(seed, n, thinking, i) + turn * TURN_STRIDE


def message(n: int, found: list) -> str:
    """The user message of a turn, given the trajectory's found solutions (board keys, in the order found)."""
    if not found:
        return onepass.ONEPASS_PROMPT.format(n=n)
    return EXAMPLES_PROMPT.format(n=n, examples="\n".join(format_board(parse_key(k)) for k in found))


def turn_row(n: int, thinking: bool, i: int, turn: int, c, found: list, solutions: set) -> dict:
    """The replies.parquet row of one turn; appends the reply's new correct solutions to found."""
    m = onepass.reply_metrics(c.text, n, thinking, solutions)
    given, shown = list(found), set(found)
    correct = keys(m["correct"])
    new = [k for k in correct if k not in shown]
    found.extend(new)
    return {"n": n, "thinking": thinking, "i": i, "turn": turn, "reply": c.text, "n_tokens": c.n_tokens,
            "finish_reason": c.finish_reason, "forced": c.forced, "continued": c.continued,
            "max_tokens": c.max_tokens, "given": ";".join(given), "n_given": len(given), **m,
            "new": ";".join(new), "n_new": len(new), "n_relisted": len(shown & set(correct)),
            "n_found": len(found), "found_coverage": len(found) / len(solutions)}


def _save(args, rows: list, meta: dict) -> None:
    pq, js = sampling.shard_paths(args, args.shard)
    os.makedirs(os.path.dirname(pq), exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_parquet(pq + ".tmp", index=False)
    os.replace(pq + ".tmp", pq)
    with open(js + ".tmp", "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(js + ".tmp", js)


def generate_shard(args) -> None:
    """Run every turn of this shard's trajectories (i % n_shards == shard); one vLLM batch per (thinking, turn)."""
    t0 = time.time()
    tag = f"[shard {args.shard}/{args.n_shards}]" if args.n_shards > 1 else "[multi-turn]"
    pq, js = sampling.shard_paths(args, args.shard)
    rows, before = [], 0.0
    if os.path.exists(pq) and os.path.exists(js) and not args.overwrite:
        with open(js) as f:
            meta = json.load(f)
        diff = differences(meta, args)
        if not diff and meta.get("complete"):
            print(f"{tag} {pq} is already done; keeping it (--overwrite to regenerate)", flush=True)
            return
        if not diff or shrinks_only(diff):
            saved = pd.read_parquet(pq)
            keep = saved.i < args.samples
            rows, before = saved[keep].to_dict("records"), meta.get("seconds", 0.0)
            print(f"{tag} resuming {pq}: {len(rows)} replies saved"
                  + (f" (kept {int(keep.sum())} of {len(saved)}: {diff})" if diff else ""), flush=True)
    meta = {**{k: getattr(args, k) for k in KEYS}, "prompt": PROMPTS, "shard": args.shard,
            "n_shards": args.n_shards, "max_model_len": args.max_model_len}
    solutions = {n: set(all_solutions(n)) for n in args.n}
    llm = None
    for mode in args.thinking:
        thinking = mode == "on"
        reqs = [(n, i) for n in args.n for i in range(args.samples) if i % args.n_shards == args.shard]
        done = sorted((r for r in rows if bool(r["thinking"]) == thinking), key=lambda r: r["turn"])
        start = done[-1]["turn"] + 1 if done else 0
        if len(done) != start * len(reqs):
            raise ValueError(f"{pq} holds {len(done)} thinking-{mode} replies, not whole turns; rerun with --overwrite")
        found = {(r["n"], r["i"]): keys(r["given"]) + keys(r["new"]) for r in done if r["turn"] == start - 1}
        found = {req: found.get(req, []) for req in reqs}
        budget = args.max_tokens_on if thinking else args.max_tokens_off
        for turn in range(start, args.turns):
            if llm is None:
                llm = sampling.QueensLLM(args.model, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                         answer_tokens=args.answer_tokens, max_model_len=args.max_model_len,
                                         gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed)
            tm = time.time()
            done_turn = llm.complete([message(n, found[(n, i)]) for n, i in reqs],
                                     [turn_seed(args.seed, n, thinking, i, turn) for n, i in reqs],
                                     enable_thinking=thinking, max_tokens=budget, progress=args.progress_every)
            new_rows = [turn_row(n, thinking, i, turn, c, found[(n, i)], solutions[n])
                        for (n, i), c in zip(reqs, done_turn)]
            rows += new_rows
            _save(args, rows, {**meta, "seconds": round(before + time.time() - t0, 1), "complete": False})
            cov = pd.DataFrame(new_rows).groupby("n").found_coverage.mean()
            print(f"{tag} thinking {mode} turn {turn + 1}/{args.turns} ({len(reqs)} replies, "
                  f"{time.time() - tm:.0f}s): found so far " + "  ".join(f"n{n} {v:.0%}" for n, v in cov.items()),
                  flush=True)
    _save(args, rows, {**meta, "seconds": round(before + time.time() - t0, 1), "complete": True})
    print(f"{tag} wrote {pq} ({time.time() - t0:.0f}s)", flush=True)


def load_shards(args) -> tuple[pd.DataFrame, list]:
    parts, metas = [], []
    for k in range(args.n_shards):
        pq, js = sampling.shard_paths(args, k)
        if not (os.path.exists(pq) and os.path.exists(js)):
            raise FileNotFoundError(f"shard {k} of {args.n_shards} is missing ({pq})")
        with open(js) as f:
            meta = json.load(f)
        diff = differences(meta, args)
        if diff:
            raise ValueError(f"shard {k} was made with different arguments (shard, now): {diff}; rerun the shards "
                             "with these arguments first")
        if not meta.get("complete"):
            raise ValueError(f"shard {k} is not finished; rerun it (it resumes after its last saved turn)")
        parts.append(pd.read_parquet(pq))
        metas.append(meta)
    replies = pd.concat(parts).sort_values(["thinking", "n", "i", "turn"], kind="stable").reset_index(drop=True)
    expected = sorted((m == "on", n, i, t) for m in args.thinking for n in args.n for i in range(args.samples)
                      for t in range(args.turns))
    got = sorted(zip(replies.thinking.astype(bool), replies.n, replies.i, replies.turn))
    if got != expected:
        raise ValueError(f"shards hold {len(got)} replies, expected {len(expected)} (one per thinking, n, i, turn)")
    return replies, metas


def summarize(df: pd.DataFrame, n: int, thinking: bool, turn: int, budget: int) -> dict:
    """One row of multi_turn.csv from the replies of one (thinking, n, turn)."""
    total = len(all_solutions(n))
    union = {k for g, nw in zip(df.given, df.new) for k in keys(g) + keys(nw)}
    return {
        "n": n, "thinking": thinking, "turn": turn, "samples": len(df), "total_solutions": total,
        "mean_coverage": float(df.coverage.mean()),               # this turn's reply on its own
        "mean_found": float(df.found_coverage.mean()),            # found by the trajectory so far / all
        "complete": float((df.found_coverage == 1).mean()),
        "union_found": len(union) / total,                        # found by any trajectory so far / all
        "mean_new": float(df.n_new.mean()), "mean_given": float(df.n_given.mean()),
        "relisted": float(df.n_relisted.sum() / df.n_given.sum()) if df.n_given.sum() else float("nan"),
        "mean_wrong": float(df.n_wrong.mean()), "answered": float(df.answered.mean()),
        "truncated": float((df.finish_reason == "length").mean()), "forced": float(df.forced.mean()),
        "capped": float((df.max_tokens < budget).mean()), "has_code": float(df.has_code.mean()),
        "mean_tokens": float(df.n_tokens.mean()),
    }


def analyze(args, replies: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode in args.thinking:
        thinking = mode == "on"
        budget = args.max_tokens_on if thinking else args.max_tokens_off
        for n in args.n:
            cell = replies[(replies.thinking == thinking) & (replies.n == n)]
            rows += [summarize(cell[cell.turn == t], n, thinking, t, budget) for t in range(args.turns)]
    return pd.DataFrame(rows)


def main(argv=None):
    ap = sampling.make_parser(__doc__, n=range(4, 11), samples=100, max_tokens_off=16384, max_tokens_on=32768,
                              answer_tokens=4096)
    ap.add_argument("--turns", type=int, default=10, help=f"turns per trajectory (at most {MAX_TURNS})")
    args = sampling.finish_args(ap.parse_args(argv), "multi_turn_onepass")
    if not 1 <= args.turns <= MAX_TURNS:
        raise ValueError(f"--turns must be in 1..{MAX_TURNS} (see turn_seed)")
    if not args.merge:
        generate_shard(args)
        if args.n_shards > 1:
            print(f"[shard {args.shard}/{args.n_shards}] done; combine with --n_shards {args.n_shards} --merge "
                  "(run_local.sh does this after the last shard)")
            return None
    replies, metas = load_shards(args)
    table = analyze(args, replies)
    os.makedirs(args.out, exist_ok=True)
    table.to_csv(os.path.join(args.out, "multi_turn.csv"), index=False)
    replies.to_parquet(os.path.join(args.out, "replies.parquet"), index=False)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**{k: getattr(args, k) for k in KEYS}, "prompt": PROMPTS, "n_shards": args.n_shards,
                   "max_model_len": args.max_model_len, "shard_seconds": [m.get("seconds") for m in metas]},
                  f, indent=2)
    with pd.option_context("display.width", 200):
        print(table[PRINT_COLS].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"[multi-turn] wrote {args.out}")
    return table


if __name__ == "__main__":
    main()
