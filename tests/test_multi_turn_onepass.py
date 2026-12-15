"""analysis/baseline/multi_turn_onepass.py with a fake model: prompts, found-list bookkeeping, sharding, resume."""
import importlib.util
import json
import os
import random
import re

import pandas as pd
import pytest

from nqueens import sampling
from nqueens.llm import Completion
from nqueens.queens import all_solutions, format_board, parse_boards

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "multi_turn_onepass", os.path.join(ROOT, "analysis", "baseline", "multi_turn_onepass.py"))
mt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mt)


class FakeQueensLLM:
    """Re-lists the boards shown in the message, then adds one seed-chosen solution and sometimes a wrong board."""
    calls = []              # (messages, seeds) per complete() call, across instances
    fail_on_call = None     # raise on this call number (0-based), to simulate a crash

    def __init__(self, model, **kw):
        pass

    def complete(self, messages, seeds, enable_thinking=None, max_tokens=None, progress=False):
        if FakeQueensLLM.fail_on_call == len(FakeQueensLLM.calls):
            FakeQueensLLM.fail_on_call = None
            raise RuntimeError("simulated crash")
        FakeQueensLLM.calls.append((messages, seeds))
        out = []
        for msg, s in zip(messages, seeds):
            n = int(re.search(r"the (\d+)-queens", msg).group(1))
            shown = (parse_boards(msg, n) or ([], 0))[0]
            r = random.Random(s)
            listed = shown + [r.choice(all_solutions(n))]
            if r.random() < 0.3:
                listed.append(tuple(r.randint(1, n) for _ in range(n)))
            text = ("hmm </think>\n" if enable_thinking else "") + "\n".join(map(format_board, listed))
            out.append(Completion(text, len(text), "stop", max_tokens=max_tokens - (1 if s % 7 == 0 else 0)))
        return out


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    monkeypatch.setattr(sampling, "QueensLLM", FakeQueensLLM)
    FakeQueensLLM.calls, FakeQueensLLM.fail_on_call = [], None


ARGS = ["--n", "4", "5", "6", "--samples", "4", "--turns", "3"]


def test_messages():
    assert mt.message(5, []) == mt.onepass.ONEPASS_PROMPT.format(n=5)
    m = mt.message(5, ["1,3,5,2,4", "2,4,1,3,5"])
    assert m.startswith(mt.onepass.ONEPASS_PROMPT.format(n=5).split(" Reply with only")[0])
    assert "found so far:\n[1, 3, 5, 2, 4]\n[2, 4, 1, 3, 5]\nReply with only the solutions" in m
    assert m.endswith("of the queen in row i.")


def test_trajectories(tmp_path):
    table = mt.main(ARGS + ["--out", str(tmp_path)])
    r = pd.read_parquet(tmp_path / "replies.parquet")
    assert len(r) == 2 * 3 * 4 * 3 and len(table) == 2 * 3 * 3
    for (th, n, i), g in r.groupby(["thinking", "n", "i"]):
        g = g.sort_values("turn")
        assert g.given.iloc[0] == "" and g.n_given.iloc[0] == 0
        for prev, cur in zip(g.itertuples(), list(g.itertuples())[1:]):   # given(t + 1) = given(t) + new(t)
            assert cur.given.split(";") == [k for k in (prev.given + ";" + prev.new).split(";") if k]
        assert g.n_found.is_monotonic_increasing and (g.n_found == g.n_given + g.n_new).all()
        assert (g.n_relisted == g.n_given).all()                         # the fake re-lists what it is shown
        assert (g.found_coverage == g.n_found / len(all_solutions(n))).all()
    assert (r.n_new <= 1).all() and r.n_new.sum() > 0 and (r.n_wrong > 0).any()
    seeds = [s for _, ss in FakeQueensLLM.calls for s in ss]
    assert sampling.reply_seed(0, 4, False, 0) in seeds                          # turn 0 = check_onepass's seed
    assert sampling.reply_seed(0, 4, False, 0) + 2 * mt.TURN_STRIDE in seeds
    first = [m for ms, _ in FakeQueensLLM.calls[:1] for m in ms]                  # off, turn 0: plain prompt
    assert set(first) == {mt.onepass.ONEPASS_PROMPT.format(n=n) for n in (4, 5, 6)}
    t = table.set_index(["thinking", "n", "turn"])
    assert (t.mean_found <= 1).all() and (t.union_found >= t.mean_found - 1e-12).all()
    assert t.capped.between(0, 1).all() and (t.capped > 0).any()


def test_sharded_with_crash_equals_single(tmp_path):
    single = mt.main(ARGS + ["--out", str(tmp_path / "one")])
    FakeQueensLLM.calls = []
    two = ARGS + ["--out", str(tmp_path / "two"), "--n_shards", "2"]
    FakeQueensLLM.fail_on_call = 4                       # off turns 0-2, on turn 0 saved; crash on turn 1
    with pytest.raises(RuntimeError):
        mt.main(two + ["--shard", "0"])
    with pytest.raises(ValueError, match="not finished"):
        mt.main(two + ["--merge"])
    FakeQueensLLM.calls = []
    mt.main(two + ["--shard", "0"])                      # resumes: only on turns 1 and 2
    assert len(FakeQueensLLM.calls) == 2
    mt.main(two + ["--shard", "1"])
    merged = mt.main(two + ["--merge"])
    pd.testing.assert_frame_equal(single, merged)
    a, b = (pd.read_parquet(tmp_path / d / "replies.parquet") for d in ("one", "two"))
    pd.testing.assert_frame_equal(a, b)
    FakeQueensLLM.calls = []
    mt.main(two + ["--shard", "1"])                      # finished shard: kept, no calls
    assert FakeQueensLLM.calls == []


def test_lowering_samples_keeps_saved_turns(tmp_path):
    fresh = mt.main(ARGS[:-4] + ["--samples", "2", "--turns", "3", "--out", str(tmp_path / "fresh")])
    FakeQueensLLM.calls = []
    run = ARGS + ["--out", str(tmp_path / "cut")]
    FakeQueensLLM.fail_on_call = 4             # 4 trajectories: off turns 0-2 and on turn 0 saved; crash in on turn 1
    with pytest.raises(RuntimeError):
        mt.main(run)
    FakeQueensLLM.calls = []
    cut = mt.main(run + ["--samples", "2"])    # the later --samples wins
    assert [len(m) for m, _ in FakeQueensLLM.calls] == [3 * 2, 3 * 2]       # only on turns 1-2, for i < 2
    pd.testing.assert_frame_equal(fresh, cut)
    a, b = (pd.read_parquet(tmp_path / d / "replies.parquet") for d in ("fresh", "cut"))
    pd.testing.assert_frame_equal(a, b)
    assert set(a.i) == {0, 1} and json.loads((tmp_path / "cut" / "config.json").read_text())["samples"] == 2


def test_raising_samples_starts_over(tmp_path):
    mt.main(ARGS + ["--samples", "2", "--out", str(tmp_path)])
    FakeQueensLLM.calls = []
    mt.main(ARGS + ["--out", str(tmp_path)])                             # more trajectories: regenerated
    assert len(FakeQueensLLM.calls) == 2 * 3
