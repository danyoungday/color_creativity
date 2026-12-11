"""The search loop end to end with a fake LLM (no vLLM, no GPU)."""
import json
import os
import random

import pandas as pd

import run
from nqueens import search
from nqueens.llm import make_reply
from nqueens.queens import all_solutions, format_board, n_conflicts, parse_key


class FakeLLM:
    """Root: a random permutation. Example: 10% malformed, 20% copy, else swap two columns of the example.
    Each reply depends only on its seed, like a seeded vLLM request."""

    def __init__(self):
        self.seeds = []

    def propose(self, n, examples, seeds=None):
        replies = []
        for ex, s in zip(examples, seeds):
            self.seeds.append(s)
            r = random.Random(s)
            u = r.random()
            if u < 0.1:
                text = "I am not sure."
            elif ex is None:
                text = format_board(r.sample(range(1, n + 1), n))
            elif u < 0.3:
                text = format_board(ex)
            else:
                b = list(ex)
                i, j = r.sample(range(n), 2)
                b[i], b[j] = b[j], b[i]
                text = f"Here you go: {format_board(b)}"
            replies.append(make_reply(text, n, False, n_tokens=len(text), finish_reason="stop"))
        return replies


def _cfg(**kw):
    return {**run.DEFAULTS["search"], "stage": "search", "experiment_name": "test", **kw}


def test_budget_and_outputs(tmp_path):
    cfg = _cfg(n=5, budget=300, batch_size=32, stop_when_complete=False, checkpoint_every=3, seed=3)
    llm = FakeLLM()
    summary = search.run_search(cfg, llm, str(tmp_path))
    calls = pd.read_parquet(tmp_path / "calls.parquet")
    nodes = pd.read_parquet(tmp_path / "nodes.parquet")
    progress = pd.read_csv(tmp_path / "progress.csv")
    meta = json.loads((tmp_path / "config.json").read_text())
    assert (tmp_path / "DONE").exists()

    assert len(calls) == 300 and list(calls.step) == list(range(300))
    assert llm.seeds == [(3 << 32) + i for i in range(300)]
    assert (calls.parent[:32] == "").all()                       # empty tree: the first batch is all root
    assert list(progress.step) == [32 * i for i in range(1, 10)] + [300]
    assert meta["summary"]["n_calls"] == 300 and meta["n_total_solutions"] == 10

    # nodes = distinct well-formed boards in discovery order, consistent with the call log
    wf = calls[calls.status != "malformed"]
    assert list(nodes.board) == list(dict.fromkeys(wf.board))
    first = wf.groupby("board", sort=False).first()
    assert (first.loc[nodes.board, "step"].to_numpy() == nodes.first_step.to_numpy()).all()
    assert (first.loc[nodes.board, "parent"].to_numpy() == nodes.first_parent.to_numpy()).all()
    assert (wf.board.value_counts().loc[nodes.board].to_numpy() == nodes.n_proposed.to_numpy()).all()
    assert (calls.parent.value_counts().reindex(nodes.board, fill_value=0).to_numpy() == nodes.n_expanded).all()
    assert calls.is_new.sum() == len(nodes)
    assert set(calls.parent) - {""} <= set(nodes.board)             # only found boards are examples
    for b, k in zip(nodes.board, nodes.n_conflicts):
        assert n_conflicts(parse_key(b)) == k
    sols = set(map(parse_key, nodes.board[nodes.status == "solution"]))
    assert sols <= set(all_solutions(5)) and summary["n_solutions"] == len(sols) == progress.n_solutions.iloc[-1]
    assert (calls.is_copy == ((calls.parent == calls.board) & (calls.parent != ""))).all()
    assert summary["n_copy"] == calls.is_copy.sum() > 0
    assert summary["n_malformed"] == (calls.status == "malformed").sum() > 0
    assert summary["n_root_calls"] == (calls.parent == "").sum()
    depth = dict(zip(nodes.board, nodes.depth))
    assert all(d == 1 + depth.get(p, 0) for p, d in zip(nodes.first_parent, nodes.depth))


def test_stops_when_complete(tmp_path):
    cfg = _cfg(n=4, budget=100_000, batch_size=16, stop_when_complete=True)
    summary = search.run_search(cfg, FakeLLM(), str(tmp_path))
    calls = pd.read_parquet(tmp_path / "calls.parquet")
    assert summary["complete"] and summary["n_solutions"] == 2 and summary["n_calls"] < 100_000
    assert len(calls) == summary["n_calls"] and summary["n_calls"] % 16 == 0   # finishes the batch it is in
    last = calls[calls.step == summary["complete_step"]].iloc[0]
    assert last.is_new and last.status == "solution"
    assert (calls[calls.step < summary["complete_step"]].status == "solution").sum() >= 1


def test_reproducible(tmp_path):
    cfg = _cfg(n=6, budget=200, batch_size=20, stop_when_complete=False, seed=11)
    search.run_search(cfg, FakeLLM(), str(tmp_path / "a"))
    search.run_search(cfg, FakeLLM(), str(tmp_path / "b"))
    a, b = (pd.read_parquet(tmp_path / d / "calls.parquet") for d in ("a", "b"))
    pd.testing.assert_frame_equal(a, b)


def test_main_skips_done(tmp_path):
    cfg = _cfg(output_directory=str(tmp_path), experiment_name="done")
    out = os.path.join(tmp_path, "search", "done")
    os.makedirs(out)
    open(os.path.join(out, "DONE"), "w").close()
    assert search.main(cfg) == out                                   # returns before building the LLM
