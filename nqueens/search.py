"""Iterative search: pick an example with the selection policy, ask the model, add the reply to the tree.

    bash run_local.sh configs/search/qwen3_8b_n8.yaml          (GPU; Slurm: sbatch submit.slurm <config>)

Each batch selects `batch_size` parents independently from the tree as it stands at the start of the batch, sends
one prompt per parent to the model in one vLLM call, then adds the replies. The budget counts model calls: every
reply costs one, malformed or not. The run stops at `budget` or, with stop_when_complete, once every solution has
been found. Call i of the run is sampled with seed (seed << 32) + i, and parents are drawn from
numpy default_rng(seed), so a rerun of the same config is reproducible up to vLLM's batch numerics.

Writes <output_directory>/search/<experiment_name>/:
    calls.parquet   one row per model call (parent, reply, parsed board, status, is_new, is_copy, ...)
    nodes.parquet   one row per distinct well-formed board (first step, first parent, depth, counts)
    progress.csv    one row per batch (calls so far, solutions, boards)
    config.json     config, summary, versions; DONE when finished
"""
import json
import os
import shutil
import subprocess
import time
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

from .mcts import Tree, make_selector
from .queens import MALFORMED, all_solutions, board_key


def _git_info() -> dict:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True,
                                    timeout=10).stdout.strip())
        return {"commit": head or None, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def _versions() -> dict:
    out = {}
    for pkg in ("vllm", "torch", "transformers"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def nodes_frame(tree: Tree) -> pd.DataFrame:
    return pd.DataFrame([{
        "board": board_key(nd.board), "status": nd.status, "n_conflicts": nd.n_conflicts,
        "first_step": nd.first_step, "first_parent": board_key(nd.first_parent.board), "depth": nd.depth,
        "n_proposed": nd.n_proposed, "n_expanded": nd.n_expanded, "n_malformed": nd.n_malformed,
        "n_children": len(nd.children),
    } for nd in tree.order], columns=["board", "status", "n_conflicts", "first_step", "first_parent", "depth",
                                      "n_proposed", "n_expanded", "n_malformed", "n_children"])


def _write_parquet(df: pd.DataFrame, path: str) -> None:
    df.to_parquet(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def _write_outputs(out_dir: str, tree: Tree, calls: list, progress: list) -> None:
    _write_parquet(pd.DataFrame(calls), os.path.join(out_dir, "calls.parquet"))
    _write_parquet(nodes_frame(tree), os.path.join(out_dir, "nodes.parquet"))
    pd.DataFrame(progress).to_csv(os.path.join(out_dir, "progress.csv"), index=False)


def _write_json(obj: dict, path: str) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(path + ".tmp", path)


def run_search(cfg: dict, llm, out_dir: str) -> dict:
    """Run one search with `llm` (anything with QueensLLM.propose) and write its outputs to out_dir."""
    n, budget, batch_size = int(cfg["n"]), int(cfg["budget"]), int(cfg["batch_size"])
    seed = int(cfg.get("seed", 0))
    stop_when_complete = bool(cfg.get("stop_when_complete", True))
    checkpoint_every = int(cfg.get("checkpoint_every", 20))
    total = len(all_solutions(n))
    tree, selector, rng = Tree(n), make_selector(cfg), np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    meta = {"stage": "search", "config": cfg, "n_total_solutions": total, "versions": _versions(),
            "git": _git_info(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _write_json(meta, os.path.join(out_dir, "config.json"))
    print(f"[search] n={n} ({total} solutions), budget {budget}, batch {batch_size}, "
          f"policy {selector.name}, seed {seed} -> {out_dir}", flush=True)

    calls, progress = [], []
    step, n_batches, n_copy, complete_step, t0 = 0, 0, 0, -1, time.time()
    while step < budget and not (stop_when_complete and total and tree.n_solutions == total):
        k = min(batch_size, budget - step)
        tb = time.time()
        parents = [selector.select(tree, rng) for _ in range(k)]
        replies = llm.propose(n, [p.board for p in parents], seeds=[(seed << 32) + step + i for i in range(k)])
        b_new = b_copy = b_malformed = b_root = 0
        for i, (p, r) in enumerate(zip(parents, replies)):
            node, is_new = tree.expand(p, r.board, step + i)
            selector.update(tree, p, node, is_new)
            is_copy = not p.is_root and r.board is not None and tuple(r.board) == p.board
            b_new += is_new
            b_copy += is_copy
            b_malformed += r.status == MALFORMED
            b_root += p.is_root
            if is_new and total and tree.n_solutions == total and complete_step < 0:
                complete_step = step + i
            calls.append({
                "step": step + i, "parent": board_key(p.board), "parent_status": p.status, "reply": r.text,
                "board": board_key(r.board), "status": r.status, "n_conflicts": r.n_conflicts, "is_new": is_new,
                "is_copy": is_copy, "n_tokens": r.n_tokens, "finish_reason": r.finish_reason, "forced": r.forced,
            })
        step += k
        n_batches += 1
        n_copy += b_copy
        progress.append({"step": step, "n_solutions": tree.n_solutions, "n_boards": len(tree),
                         "n_root_calls": tree.root.n_expanded, "seconds": round(time.time() - t0, 2)})
        print(f"[search] step {step:>7d}/{budget}  solutions {tree.n_solutions:>4d}/{total}  boards {len(tree):>6d}"
              f"  | batch: root {b_root / k:4.0%}  new {b_new:>3d}  copy {b_copy / k:4.0%}  "
              f"malformed {b_malformed / k:4.0%}  ({time.time() - tb:.1f}s)", flush=True)
        if n_batches % checkpoint_every == 0:
            _write_outputs(out_dir, tree, calls, progress)

    _write_outputs(out_dir, tree, calls, progress)
    n_malformed = sum(nd.n_malformed for nd in tree.order) + tree.root.n_malformed
    summary = {"n_calls": step, "n_solutions": tree.n_solutions, "n_total_solutions": total,
               "complete": bool(total) and tree.n_solutions == total, "complete_step": complete_step,
               "n_boards": len(tree), "n_root_calls": tree.root.n_expanded, "n_malformed": n_malformed,
               "n_copy": n_copy, "seconds": round(time.time() - t0, 1)}
    meta.update(summary=summary, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    _write_json(meta, os.path.join(out_dir, "config.json"))
    with open(os.path.join(out_dir, "DONE"), "w") as f:
        f.write(meta["finished"] + "\n")
    print(f"[search] done: {tree.n_solutions}/{total} solutions, {len(tree)} boards, {step} calls "
          f"({n_malformed / max(step, 1):.1%} malformed, {n_copy / max(step, 1):.1%} copies) in "
          f"{summary['seconds']:.0f}s -> {out_dir}", flush=True)
    return summary


def main(cfg: dict) -> str:
    out_dir = os.path.join(cfg["output_directory"], "search", cfg["experiment_name"])
    if os.path.exists(os.path.join(out_dir, "DONE")) and not cfg.get("overwrite", False):
        print(f"[search] {out_dir} is complete (DONE present); nothing to do. Set overwrite: true to rerun.")
        return out_dir
    if os.path.exists(out_dir):
        print(f"[search] {out_dir} exists without DONE or overwrite is set: starting over", flush=True)
        shutil.rmtree(out_dir)

    from .llm import QueensLLM

    llm = QueensLLM(cfg["model_name"], model_revision=cfg.get("model_revision"),
                    enable_thinking=bool(cfg.get("enable_thinking", False)),
                    temperature=float(cfg["temperature"]), top_p=float(cfg["top_p"]), top_k=int(cfg["top_k"]),
                    max_tokens=int(cfg["max_tokens"]), answer_tokens=int(cfg.get("answer_tokens", 0)),
                    root_prompt=cfg["root_prompt"],
                    example_prompt=cfg["example_prompt"], dtype=cfg.get("dtype", "bfloat16"),
                    gpu_memory_utilization=float(cfg["gpu_memory_utilization"]),
                    max_model_len=int(cfg["max_model_len"]), seed=int(cfg.get("seed", 0)))
    print(f"[search] root prompt: {llm.prompt(int(cfg['n']), None, llm.enable_thinking)!r}", flush=True)
    run_search(cfg, llm, out_dir)
    return out_dir
