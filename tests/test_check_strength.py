"""analysis/baseline/check_strength.py with a fake model: sharded + merged == one process; merge refuses bad shards."""
import importlib.util
import json
import os
import random

import pandas as pd
import pytest

from nqueens import sampling
from nqueens.llm import ROOT_PROMPT, make_reply
from nqueens.queens import format_board

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "check_strength", os.path.join(ROOT, "analysis", "baseline", "check_strength.py"))
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)


class FakeQueensLLM:
    """Replies depend only on (seed, n, thinking), like seeded vLLM requests; counts calls and batch sizes."""
    batches = []

    def __init__(self, model, root_prompt=None, **kw):
        assert root_prompt == ROOT_PROMPT

    def propose(self, n, examples, seeds=None, enable_thinking=None, max_tokens=None, progress=False):
        FakeQueensLLM.batches.append((len(examples), bool(enable_thinking), sorted(set(n))))
        out = []
        for k, s in zip(n, seeds):
            r = random.Random(s)
            text = "no idea" if r.random() < 0.1 else format_board([r.randint(1, k) for _ in range(k)])
            if enable_thinking:
                text = "hmm </think> " + text if r.random() < 0.9 else "still thinking"
            out.append(make_reply(text, k, enable_thinking, n_tokens=len(text),
                                  finish_reason="stop" if "think" not in text or "</think>" in text else "length"))
        return out


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    FakeQueensLLM.batches = []
    monkeypatch.setattr(sampling, "QueensLLM", FakeQueensLLM)


def _args(out, *extra):
    return ["--n", "4", "5", "6", "--samples", "20", "--out", str(out), *extra]


def test_sharded_equals_single(tmp_path):
    single = cs.main(_args(tmp_path / "one"))
    assert FakeQueensLLM.batches == [(60, False, [4, 5, 6]), (60, True, [4, 5, 6])]   # one batch per mode
    for k in range(3):
        assert cs.main(_args(tmp_path / "three", "--n_shards", "3", "--shard", str(k))) is None
    merged = cs.main(_args(tmp_path / "three", "--n_shards", "3", "--merge"))
    pd.testing.assert_frame_equal(single, merged)
    a, b = (pd.read_parquet(tmp_path / d / "replies.parquet") for d in ("one", "three"))
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 2 * 3 * 20 and list(single.samples) == [20] * 6
    cfg = json.loads((tmp_path / "three" / "config.json").read_text())
    assert cfg["n_shards"] == 3 and len(cfg["shard_seconds"]) == 3


def test_finished_shard_is_kept(tmp_path):
    cs.main(_args(tmp_path, "--n_shards", "2", "--shard", "0"))
    n_batches = len(FakeQueensLLM.batches)
    cs.main(_args(tmp_path, "--n_shards", "2", "--shard", "0"))              # rerun: nothing regenerated
    assert len(FakeQueensLLM.batches) == n_batches
    cs.main(_args(tmp_path, "--n_shards", "2", "--shard", "0", "--overwrite"))
    assert len(FakeQueensLLM.batches) == 2 * n_batches


def test_merge_refuses_missing_or_mismatched_shards(tmp_path):
    cs.main(_args(tmp_path, "--n_shards", "2", "--shard", "0"))
    with pytest.raises(FileNotFoundError):
        cs.main(_args(tmp_path, "--n_shards", "2", "--merge"))
    cs.main(["--n", "4", "5", "6", "--samples", "20", "--out", str(tmp_path), "--temperature", "0.7",
             "--n_shards", "2", "--shard", "1"])
    with pytest.raises(ValueError, match="different arguments"):
        cs.main(_args(tmp_path, "--n_shards", "2", "--merge"))


def test_merges_shards_written_before_the_prompt_was_recorded(tmp_path):
    """The 2026-12-11 run's shards have parsed columns and no "prompt" in their .json; they still merge."""
    for k in range(2):
        cs.main(_args(tmp_path, "--n_shards", "2", "--shard", str(k)))
        pq, js = sampling.shard_paths(sampling.finish_args(
            sampling.make_parser("", n=[4], samples=1, max_tokens_off=1, max_tokens_on=1).parse_args(
                _args(tmp_path, "--n_shards", "2")), "strength"), k)
        meta = json.loads(open(js).read())
        del meta["prompt"]
        open(js, "w").write(json.dumps(meta))
        df = pd.read_parquet(pq)
        df.assign(board="x", status="y", n_conflicts=-5).to_parquet(pq, index=False)
    merged = cs.main(_args(tmp_path, "--n_shards", "2", "--merge"))
    assert list(merged.samples) == [20] * 6


def test_summarize_counts():
    df = pd.DataFrame([make_reply(t, 4, False) for t in ["[2, 4, 1, 3]", "[3, 1, 4, 2]", "[2, 4, 1, 3]",
                                                         "[1, 2, 3, 4]", "??"]])
    df = pd.DataFrame({"reply": df.text, "board": [",".join(map(str, b)) if b else "" for b in df.board],
                       "status": df.status, "n_conflicts": df.n_conflicts, "n_tokens": [5] * 5,
                       "finish_reason": ["stop"] * 4 + ["length"]})
    row = cs.summarize(df, 4, False)
    assert (row["solution_rate"], row["well_formed"], row["distinct_solutions"], row["coverage"]) == (0.6, 0.8, 2, 1.0)
    assert row["mean_conflicts_nonsolution"] == 6 and row["truncated"] == 0.2
    assert row["top_boards"][0] == ("2,4,1,3", 2) and row["top_malformed"] == [("??", 1)]
