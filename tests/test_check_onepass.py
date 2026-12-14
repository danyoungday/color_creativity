"""analysis/baseline/check_onepass.py: per-reply metrics, cell summary, and sharded + merged == one process (fake model)."""
import importlib.util
import math
import os
import random

import pandas as pd
import pytest

from nqueens import sampling
from nqueens.llm import make_reply
from nqueens.queens import all_solutions, format_board

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "check_onepass", os.path.join(ROOT, "analysis", "baseline", "check_onepass.py"))
op = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(op)

SOL5 = set(all_solutions(5))


def test_reply_metrics():
    sols = sorted(SOL5)
    text = "\n".join(format_board(b) for b in sols[:4] + [sols[0], (1, 2, 3, 4, 5)]) + "\n[1, 2]"
    m = op.reply_metrics(text, 5, False, SOL5)
    assert (m["n_listed"], m["n_distinct"], m["n_correct"], m["n_wrong"], m["n_bad_lists"]) == (6, 5, 4, 1, 1)
    assert m["coverage"] == 0.4 and m["precision"] == 0.8 and not m["exact"] and not m["has_code"]
    assert m["wrong"] == "1,2,3,4,5" and len(m["correct"].split(";")) == 4

    every = op.reply_metrics("\n".join(map(format_board, sols)), 5, False, SOL5)
    assert every["exact"] and every["coverage"] == 1 and every["precision"] == 1

    cut = op.reply_metrics("Let me think about [1, 3, 5, 2, 4]", 5, True, SOL5)
    assert not cut["answered"] and cut["coverage"] == 0 and math.isnan(cut["precision"])

    code = op.reply_metrics("```python\ndef solve(n):\n    pass\n```\n[1, 3, 5, 2, 4]", 5, False, SOL5)
    assert code["has_code"] and code["n_correct"] == 1


def test_summarize_union():
    sols = sorted(SOL5)
    replies = ["\n".join(map(format_board, sols[:6])), "\n".join(map(format_board, sols[4:])), "no idea"]
    df = pd.DataFrame([op.reply_metrics(t, 5, False, SOL5) for t in replies])
    df = df.assign(n_tokens=[100, 120, 3], finish_reason=["stop", "stop", "length"])
    row = op.summarize(df, 5, False)
    assert row["union_solutions"] == 10 and row["union_coverage"] == 1.0
    assert row["mean_coverage"] == pytest.approx((0.6 + 0.6 + 0) / 3)
    assert row["complete"] == 0 and row["exact"] == 0 and row["truncated"] == pytest.approx(1 / 3)
    assert row["mean_precision"] == 1.0          # the reply with no boards has no precision


class FakeQueensLLM:
    """Lists a seed-dependent random subset of the solutions plus maybe one wrong board."""

    def __init__(self, model, root_prompt=None, **kw):
        assert root_prompt == op.ONEPASS_PROMPT

    def propose(self, n, examples, seeds=None, enable_thinking=None, max_tokens=None, progress=False):
        out = []
        for k, s in zip(n, seeds):
            r = random.Random(s)
            sols = all_solutions(k)
            listed = r.sample(sols, r.randint(0, len(sols)))
            if r.random() < 0.5:
                listed.append(tuple(r.randint(1, k) for _ in range(k)))
            text = "\n".join(format_board(b) for b in listed)
            if enable_thinking:
                text = "hmm </think>\n" + text
            out.append(make_reply(text, k, enable_thinking, n_tokens=len(text), finish_reason="stop"))
        return out


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    monkeypatch.setattr(sampling, "QueensLLM", FakeQueensLLM)


def test_sharded_equals_single(tmp_path):
    args = ["--n", "4", "5", "6", "--samples", "8"]
    single = op.main(args + ["--out", str(tmp_path / "one")])
    for k in range(2):
        op.main(args + ["--out", str(tmp_path / "two"), "--n_shards", "2", "--shard", str(k)])
    merged = op.main(args + ["--out", str(tmp_path / "two"), "--n_shards", "2", "--merge"])
    pd.testing.assert_frame_equal(single, merged)
    a, b = (pd.read_parquet(tmp_path / d / "replies.parquet") for d in ("one", "two"))
    pd.testing.assert_frame_equal(a, b)
    assert (tmp_path / "one" / "onepass.csv").exists() and len(a) == 2 * 3 * 8
    assert set(single.total_solutions) == {2, 10, 4} and (single.union_coverage <= 1).all()
