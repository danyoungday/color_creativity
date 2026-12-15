"""analysis/baseline/check_plots.py on small synthetic check_strength / check_onepass results (CPU, Agg)."""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "check_plots", os.path.join(ROOT, "analysis", "baseline", "check_plots.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


def _strength_run(d, answer_tokens=None):
    rows = [{"n": n, "thinking": th, "samples": 10, "well_formed": 0.9, "solution_rate": 0.5 if th else 0.1,
             "coverage": 0.25, "mean_tokens": 4000.0 if th else 16.0} for th in (False, True) for n in (4, 5, 6)]
    os.makedirs(d)
    pd.DataFrame(rows).to_csv(os.path.join(d, "strength.csv"), index=False)
    # replies for single_dist: n 4 (10 replies) gives "2,4,1,3" 5 times and "3,1,4,2" twice (a tie-free order);
    # n 5 gives one solution 3 times and another once, at thinking on only; n 6 none.
    rep = [(4, th, "2,4,1,3", "solution") for th in (False, True) for _ in range(5)]
    rep += [(4, th, "3,1,4,2", "solution") for th in (False, True) for _ in range(2)]
    rep += [(4, th, "1,1,1,1", "board") for th in (False, True) for _ in range(3)]
    rep += [(5, True, "1,3,5,2,4", "solution")] * 3 + [(5, True, "2,5,3,1,4", "solution")]
    rep += [(5, th, "", "malformed") for th in (False, True) for _ in range(10 if not th else 6)]
    rep += [(6, th, "", "malformed") for th in (False, True) for _ in range(10)]
    pd.DataFrame(rep, columns=["n", "thinking", "board", "status"]).to_parquet(os.path.join(d, "replies.parquet"))
    cfg = {"model": "Qwen/Qwen3-8B", "samples": 10, "temperature": 1.0, "max_tokens_off": 64, "max_tokens_on": 16000}
    if answer_tokens is not None:
        cfg["answer_tokens"] = answer_tokens
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f)


def test_single(tmp_path):
    _strength_run(tmp_path / "run")
    cp.main(["--plots", "single", "--strength", str(tmp_path / "run"), "--out", str(tmp_path / "plots")])
    assert (tmp_path / "plots" / "single.png").stat().st_size > 10_000
    v = pd.read_csv(tmp_path / "plots" / "single.csv")
    assert len(v) == 2 * 3 * 4 and set(v.metric) == {"formatting", "solve rate", "coverage", "tokens"}
    tok = v[v.metric == "tokens"].set_index("thinking").value
    assert tok[False].tolist() == [16 / 64] * 3 and tok[True].tolist() == [4000 / 16000] * 3
    assert v.value.between(0, 1).all()


def test_token_budget_includes_forcing(tmp_path):
    _strength_run(tmp_path / "run", answer_tokens=4000)
    table, cfg = cp.load_run(str(tmp_path / "run"), "strength.csv")
    v = cp.single_values(table, cfg)
    assert v[(v.metric == "tokens") & v.thinking].value.tolist() == [4000 / 20000] * 3


def test_single_dist(tmp_path):
    _strength_run(tmp_path / "run")
    cp.main(["--plots", "single_dist", "--strength", str(tmp_path / "run"), "--out", str(tmp_path / "plots")])
    assert (tmp_path / "plots" / "single_dist.png").stat().st_size > 10_000
    v = pd.read_csv(tmp_path / "plots" / "single_dist.csv", dtype={"board": str})
    four = v[(v.n == 4) & v.thinking]
    assert four["rank"].tolist() == [1, 2] and four.board.tolist() == ["2,4,1,3", "3,1,4,2"]
    assert four.share.tolist() == [0.5, 0.2]
    five = v[v.n == 5]
    assert five.thinking.all() and five["count"].tolist() == [3, 1] and five.share.tolist() == [0.3, 0.1]
    assert not (v.n == 6).any()


def test_n_color():
    assert [cp.n_color(n) for n in range(4, 11)] == cp.N_RAMP                # fixed per n, not per position
    with pytest.raises(ValueError):
        cp.n_color(11)


def _onepass_correct(n, thinking, i):
    """n 4: 18 of 20 replies list "2,4,1,3", 15 also "3,1,4,2"; n 5: 5 list "1,3,5,2,4"; n 6: one thinking-on reply
    lists a solution twice (counts once), none otherwise."""
    if n == 4:
        return "2,4,1,3;3,1,4,2" if i < 15 else "2,4,1,3" if i < 18 else ""
    if n == 5:
        return "1,3,5,2,4" if i < 5 else ""
    return "2,4,6,1,3,5;2,4,6,1,3,5" if thinking and i == 0 else ""


def _onepass_run(d):
    rng = np.random.default_rng(0)
    rows = []
    for th in (False, True):
        for n in (4, 5, 6):
            for i in range(20):
                correct = _onepass_correct(n, th, i)
                rows.append({"n": n, "thinking": th, "i": i, "reply": "[1]", "n_tokens": int(rng.integers(1, 1000)),
                             "coverage": rng.random(), "precision": np.nan if i == 0 else rng.random(),
                             "correct": correct, "n_correct": len(set(filter(None, correct.split(";"))))})
    os.makedirs(d)
    pd.DataFrame(rows).to_parquet(os.path.join(d, "replies.parquet"), index=False)
    cfg = {"model": "Qwen/Qwen3-8B", "samples": 20, "temperature": 1.0, "max_tokens_off": 1000,
           "max_tokens_on": 3000, "answer_tokens": 1000}
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f)
    return pd.DataFrame(rows), cfg


def test_onepass(tmp_path):
    replies, cfg = _onepass_run(tmp_path / "run")
    cp.main(["--plots", "onepass", "--onepass", str(tmp_path / "run"), "--out", str(tmp_path / "plots")])
    assert (tmp_path / "plots" / "onepass.png").stat().st_size > 10_000
    assert not (tmp_path / "plots" / "single.png").exists()
    v = pd.read_csv(tmp_path / "plots" / "onepass.csv")
    assert len(v) == 2 * 3 * 3 and set(v.metric) == {"coverage", "solve rate", "tokens"}
    counts = v.set_index("metric")["count"]
    assert (counts["coverage"] == 20).all() and (counts["solve rate"] == 19).all()    # the NaN reply is left out
    tok = v[(v.metric == "tokens") & (v.n == 5) & v.thinking].iloc[0]
    expect = replies[(replies.n == 5) & replies.thinking].n_tokens / 4000             # 3000 + 1000 answer tokens
    assert tok["median"] == pytest.approx(expect.median()) and tok["mean"] == pytest.approx(expect.mean())
    assert (v.whisker_low <= v.q1).all() and (v.q1 <= v["median"]).all() and (v["median"] <= v.q3).all()
    assert (v.q3 <= v.whisker_high).all()


def test_box_stats_whiskers():
    values = pd.DataFrame({"k": 0, "value": [0.0] + [0.5] * 8 + [0.52, 1.0]})
    b = cp.box_stats(values, ["k"]).iloc[0]
    assert b["q1"] == b["median"] == 0.5 and b["whisker_low"] == 0.5 and b["whisker_high"] == 0.5
    assert b["outliers"] == 3                                                         # 0.0, 0.52 and 1.0


def test_onepass_dist(tmp_path):
    _onepass_run(tmp_path / "run")
    cp.main(["--plots", "onepass_dist", "--onepass", str(tmp_path / "run"), "--out", str(tmp_path / "plots")])
    assert (tmp_path / "plots" / "onepass_dist.png").stat().st_size > 10_000
    v = pd.read_csv(tmp_path / "plots" / "onepass_dist.csv", dtype={"board": str})
    for th in (False, True):
        four = v[(v.n == 4) & (v.thinking == th)]
        assert four["rank"].tolist() == [1, 2] and four.board.tolist() == ["2,4,1,3", "3,1,4,2"]
        assert four.share.tolist() == [18 / 20, 15 / 20]
        assert v[(v.n == 5) & (v.thinking == th)].share.tolist() == [5 / 20]
    six = v[v.n == 6]
    assert six.thinking.all() and six["count"].tolist() == [1]                       # repeated board counted once


def _multi_turn_run(d):
    """3 trajectories x 3 turns per (thinking, n): trajectory i has found min(i + turn, total) solutions after turn
    (0-based); n 6 thinking off finds nothing."""
    totals = {4: 2, 5: 10, 6: 4}
    rows = [{"n": n, "thinking": th, "i": i, "turn": t,
             "n_found": 0 if (n == 6 and not th) else min(i + t, totals[n])}
            for th in (False, True) for n in totals for i in range(3) for t in range(3)]
    os.makedirs(d)
    pd.DataFrame(rows).to_parquet(os.path.join(d, "replies.parquet"), index=False)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"model": "Qwen/Qwen3-8B", "samples": 3, "temperature": 1.0, "turns": 3}, f)


def test_multi_turn_onepass(tmp_path):
    _multi_turn_run(tmp_path / "run")
    cp.main(["--plots", "multi_turn_onepass", "--multi_turn", str(tmp_path / "run"), "--out", str(tmp_path / "plots")])
    assert (tmp_path / "plots" / "multi_turn_onepass.png").stat().st_size > 10_000
    v = pd.read_csv(tmp_path / "plots" / "multi_turn_onepass.csv")
    assert len(v) == 2 * 3 * 3 and (v.trajectories == 3).all()
    five = v[(v.n == 5) & v.thinking].set_index("turn")
    assert five.index.tolist() == [1, 2, 3]                                        # turns count from 1
    assert five.min_found.tolist() == [0, 1, 2] and five.max_found.tolist() == [2, 3, 4]
    assert five.mean_found.tolist() == [1, 2, 3] and five.mean_share.tolist() == [0.1, 0.2, 0.3]
    four = v[(v.n == 4) & ~v.thinking].set_index("turn")
    assert four.max_found.tolist() == [2, 2, 2] and four.max_share.tolist() == [1, 1, 1]   # capped at all 2
    assert (v[(v.n == 6) & ~v.thinking].max_found == 0).all()
    assert (v.total_solutions == v.n.map({4: 2, 5: 10, 6: 4})).all()
