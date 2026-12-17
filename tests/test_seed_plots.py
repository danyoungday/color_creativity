"""analysis/seeds/seed_plots.py on a small synthetic n = 7 seed_yield result and baselines (CPU, Agg)."""
import importlib.util
import json
import os

import pandas as pd
import pytest

from nqueens.queens import canonical, n_conflicts, parse_key, solution_classes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("seed_plots", os.path.join(ROOT, "analysis", "seeds", "seed_plots.py"))
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

S = (1, 3, 5, 7, 2, 4, 6)          # class 0
SHIFT = (6, 1, 3, 5, 7, 2, 4)      # S with its rows shifted down 1: class 5
SAME = (2, 4, 6, 1, 3, 5, 7)       # S with its columns shifted right 1: still class 0
NEAR = (5, 3, 1, 7, 2, 4, 6)       # S with rows 1 and 3 swapped (1 conflict)
OTHER = (1, 4, 7, 3, 6, 2, 5)      # a class-1 solution, 7 queens from NEAR
CLS = {c: i for i, c in enumerate(solution_classes(7))}


def test_moves_and_relations():
    assert sp.row_shift(S, 1) == SHIFT and sp.col_shift(S, 1) == SAME
    assert sp.describe_move(NEAR, S) == "swap rows 1 and 3"
    assert sp.describe_move(S, SHIFT) == "rows shifted down 1, wrapping"
    # (on S, a "stripe" solution, rows up 1 = columns right 2, and the first match is named)
    assert sp.describe_move(S, sp.row_shift(S, 6)) == "columns shifted right 2, wrapping"
    assert sp.describe_move((1, 1, 2, 3, 4, 5, 6), (1, 2, 3, 4, 5, 6, 1)) == "rows shifted up 1, wrapping"
    assert sp.describe_move(S, S) == "copy"
    assert sp.relation(NEAR, S) == "edit"
    assert sp.relation(S, SHIFT) == "shift"
    assert sp.relation(S, S) == sp.relation(S, SAME) == "same_class"   # a copy, or a shift that stays in the class
    assert sp.relation(NEAR, OTHER) == "unrelated"
    assert sp.relation(None, S) == "unrelated"                         # the root has no seed
    assert sp.outcome(S, None, "malformed", True) == "ran_out"
    assert sp.outcome(S, NEAR, "board", False) == "no_solution"
    assert sp.distance(NEAR) == 2 and sp.distance(S) == 0
    assert sp.attacking_pairs(NEAR) == [(2, 5)]                        # rows 3 and 6 (columns 1, 4): a diagonal
    assert sp.attacking_pairs((1, 1, 2)) == [(0, 1), (1, 2)]           # same column; diagonal
    assert sp.list_text((1, 2, 3), {1}) == r"$[1,\ \mathbf{2},\ 3]$"


def _row(p, k, group, seed, board, forced=False):
    b = parse_key(board) if board else None
    status = "malformed" if b is None else ("solution" if n_conflicts(b) == 0 else "board")
    return {"p": p, "k": k, "group": group, "seed": seed, "board": board, "status": status,
            "cls": CLS[canonical(b)] if status == "solution" else -1, "forced": forced}


@pytest.fixture
def run(tmp_path):
    """A seed_yield folder (root, the valid seed S, the near miss NEAR; 4 replies each) and three baseline folders."""
    s, near = ",".join(map(str, S)), ",".join(map(str, NEAR))
    rows = [_row(0, 0, "root", "", s), _row(0, 1, "root", "", s), _row(0, 2, "root", "", "", forced=True),
            _row(0, 3, "root", "", "1,1,1,1,1,1,1"),
            _row(1, 0, "solution", s, ",".join(map(str, SHIFT))), _row(1, 1, "solution", s, ",".join(map(str, SHIFT))),
            _row(1, 2, "solution", s, s), _row(1, 3, "solution", s, "", forced=True),
            _row(2, 0, "near_miss", near, s), _row(2, 1, "near_miss", near, ",".join(map(str, OTHER))),
            _row(2, 2, "near_miss", near, near), _row(2, 3, "near_miss", near, "", forced=True)]
    run_dir = tmp_path / "seed_yield" / "fake_n7_reference"
    os.makedirs(run_dir)
    pd.DataFrame(rows).to_parquet(run_dir / "replies.parquet")
    prompt = ("Place {n} queens. Here is a board: {example}. Using it as a reference, give a different board where no "
              "two queens attack each other. Reply with only a list.")
    with open(run_dir / "config.json", "w") as f:
        json.dump({"model": "Qwen/Fake", "n": 7, "replies": 4, "thinking": "on", "max_tokens": 100,
                   "answer_tokens": 10, "example_prompt": prompt}, f)
    base = {}
    for name in ("strength", "onepass", "multi_turn"):
        base[name] = tmp_path / name
        os.makedirs(base[name])
    # strength: S three times, NEAR twice at n 7; an n 8 board that must not count
    pd.DataFrame({"n": [7, 7, 7, 7, 7, 8], "thinking": [True] * 6, "board": [s, s, s, near, near, "1,1,1,1,1,1,1,1"],
                  "status": ["solution"] * 3 + ["board", "board", "board"]}).to_parquet(base["strength"] /
                                                                                     "replies.parquet")
    # a one-pass reply counts a class once: S and SAME (both class 0) -> 1; NEAR -> 1
    same = ",".join(map(str, SAME))
    pd.DataFrame({"n": [7], "correct": [f"{s};{same}"], "wrong": [near]}).to_parquet(base["onepass"] / "replies.parquet")
    # a multi-turn trajectory (thinking, i) counts a board once over its turns: OTHER (class 1) in two trajectories,
    # one listing it in both turns -> 2; seven 1s in both turns of one trajectory -> 1; an n 8 row that must not count
    other, ones = ",".join(map(str, OTHER)), ",".join(["1"] * 7)
    pd.DataFrame({"n": [7, 7, 7, 8], "thinking": ["on", "on", "off", "on"], "i": [0, 0, 0, 0], "turn": [0, 1, 0, 0],
                  "correct": [other, other, other, ""], "wrong": [ones, ones, None, ""]}).to_parquet(
        base["multi_turn"] / "replies.parquet")
    return run_dir, (str(base["strength"]), str(base["onepass"]), str(base["multi_turn"]))


def test_baseline_counts(run):
    _, baselines = run
    per_class, per_wrong = sp.baseline_counts(7, *baselines)
    assert len(per_class) == 6 and per_class[0] == 4 and per_class[1] == 2 and per_class.sum() == 6
    assert per_wrong[",".join(map(str, NEAR))] == 3 and per_wrong[",".join(["1"] * 7)] == 1


def test_yield_values(run):
    run_dir, _ = run
    replies, _ = sp.load_run(str(run_dir))
    v = sp.yield_values(replies, 7).set_index("p")
    assert v.loc[0, ["unrelated", "no_solution", "ran_out", "solutions", "classes", "c0"]].tolist() == [2, 1, 1, 2, 1, 2]
    assert v.loc[1, ["shift", "same_class", "ran_out", "solutions", "classes", "c0", "c5"]].tolist() == [2, 1, 1, 3, 2, 1, 2]
    assert v.loc[2, ["edit", "unrelated", "no_solution", "ran_out", "solutions"]].tolist() == [1, 1, 1, 1, 2]
    assert v.loc[1, "seed_class"] == 0 and v.loc[2, "seed_class"] == -1 and v.loc[2, "seed_distance"] == 2
    outcomes = [name for name, *_ in sp.OUTCOMES]
    assert (v[outcomes].sum(axis=1) == v.replies).all()                 # every reply in exactly one segment


def test_gallery_values(run):
    run_dir, baselines = run
    replies, _ = sp.load_run(str(run_dir))
    per_class, per_wrong = sp.baseline_counts(7, *baselines)
    s, near = ",".join(map(str, S)), ",".join(map(str, NEAR))
    g = sp.gallery_values(replies, [(near, [s]), (s, [",".join(map(str, SHIFT))])], 7, per_class, per_wrong)
    assert g.move.tolist() == ["swap rows 1 and 3", "rows shifted down 1, wrapping"]
    assert g["count"].tolist() == [1, 2] and g.replies.tolist() == [4, 4]
    assert g.seed_baseline.tolist() == [3, 4] and g.reply_baseline.tolist() == [4, 0]   # class 5: never produced
    assert g.reply_class.tolist() == [0, 5] and g.outcome.tolist() == ["edit", "shift"]
    with pytest.raises(ValueError, match="no reply"):
        sp.gallery_values(replies, [(near, [",".join(map(str, SHIFT))])], 7, per_class, per_wrong)
    with pytest.raises(ValueError, match="not a seed"):
        sp.gallery_values(replies, [(",".join(map(str, OTHER)), [s])], 7, per_class, per_wrong)


def test_figures(run, tmp_path, monkeypatch):
    run_dir, baselines = run
    out = tmp_path / "plots"
    os.makedirs(out)
    s, near = ",".join(map(str, S)), ",".join(map(str, NEAR))
    sp.cp.style()
    boards = sp.plot_boards(str(run_dir), [(near, [s, ",".join(map(str, OTHER))]), (s, [",".join(map(str, SHIFT))])],
                            baselines, str(out))
    assert os.path.basename(boards) == "seed_yield_fake_n7_reference_boards.png" and os.path.getsize(boards) > 0
    assert len(pd.read_csv(boards.replace(".png", ".csv"))) == 3
    path = sp.plot_yield(str(run_dir), baselines, str(out))
    table = pd.read_csv(path.replace(".png", ".csv"))
    assert table.p.tolist() == [0, 1, 2, -1] and table.set_index("p").loc[-1, "c0"] == 4   # last row: the baselines

    # main: a run without a gallery can still make the yield figure
    args = ["--run", str(run_dir), "--strength", baselines[0], "--onepass", baselines[1], "--multi_turn", baselines[2],
            "--out", str(out)]
    with pytest.raises(SystemExit, match="no gallery"):
        sp.main(args)
    os.remove(path)
    sp.main(args + ["--plots", "yield"])
    assert os.path.exists(path)
    monkeypatch.setitem(sp.GALLERIES, "fake_n7_reference", [(near, [s])])
    sp.main(args)
    assert len(pd.read_csv(boards.replace(".png", ".csv"))) == 1
