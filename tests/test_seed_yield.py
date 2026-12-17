"""analysis/seeds/seed_yield.py with a fake model: seed file checks, class bookkeeping, sharding."""
import importlib.util
import os

import pandas as pd
import pytest

from nqueens import sampling
from nqueens.llm import EXAMPLE_PROMPT, ROOT_PROMPT, make_reply, user_message
from nqueens.queens import canonical, format_board, n_conflicts, solution_classes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("seed_yield", os.path.join(ROOT, "analysis", "seeds", "seed_yield.py"))
sy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sy)
PILOT = os.path.join(ROOT, "configs", "seeds", "n7_pilot.yaml")
PILOT9 = os.path.join(ROOT, "configs", "seeds", "n9_pilot.yaml")


class FakeQueensLLM:
    """Reply k (from the seed) is, by k % 4: the board shown (the first solution for the root), its left-right mirror,
    a solution of another class (the next class after a valid board's, else class 1), or no board."""
    calls = []              # (examples, seeds) per propose() call, across instances
    messages = []           # the user message each request would get, across calls
    fail_on_call = None     # raise on this call number (0-based), to simulate a crash

    def __init__(self, model, example_prompt=EXAMPLE_PROMPT, **kw):
        self.example_prompt = example_prompt

    def propose(self, n, examples, seeds, enable_thinking=None, max_tokens=None, progress=False):
        if FakeQueensLLM.fail_on_call == len(FakeQueensLLM.calls):
            FakeQueensLLM.fail_on_call = None
            raise RuntimeError("simulated crash")
        FakeQueensLLM.calls.append((list(examples), list(seeds)))
        FakeQueensLLM.messages += [user_message(n, ex, ROOT_PROMPT, self.example_prompt) for ex in examples]
        classes = solution_classes(n)
        out = []
        for ex, s in zip(examples, seeds):
            shown = ex if ex is not None else classes[0]
            kind = (s % sy.STRIDE) % 4
            if kind == 0:
                board = shown
            elif kind == 1:
                board = tuple(n + 1 - c for c in shown)
            elif kind == 2:
                c = classes.index(canonical(shown)) if n_conflicts(shown) == 0 else 0
                board = classes[(c + 1) % len(classes)]
            text = ("hmm </think>\n" if enable_thinking else "") + (format_board(board) if kind < 3 else "no idea")
            out.append(make_reply(text, n, bool(enable_thinking), n_tokens=len(text), finish_reason="stop"))
        return out


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    monkeypatch.setattr(sampling, "QueensLLM", FakeQueensLLM)
    FakeQueensLLM.calls, FakeQueensLLM.messages, FakeQueensLLM.fail_on_call = [], [], None


def args(tmp_path, *extra):
    return ["--seeds", PILOT, "--replies", "8", "--out", str(tmp_path), *extra]


def test_pilot_seed_file():
    n, seeds = sy.load_seeds(PILOT)
    assert n == 7 and len(seeds) == 8
    assert [s["group"] for s in seeds] == ["solution"] * 2 + ["near_miss"] * 2 + ["model"] * 2 + ["random"] * 2
    assert [n_conflicts(s["board"]) for s in seeds] == [0, 0, 1, 2, 3, 1, 7, 5]


def test_n9_seed_file():
    n, seeds = sy.load_seeds(PILOT9)
    assert n == 9 and len(seeds) == 8
    assert [s["group"] for s in seeds] == ["solution"] * 2 + ["near_miss"] * 2 + ["model"] * 2 + ["random"] * 2
    assert [n_conflicts(s["board"]) for s in seeds] == [0, 0, 1, 1, 1, 3, 7, 7]
    classes = solution_classes(9)
    assert [classes.index(canonical(s["board"])) for s in seeds[:2]] == [11, 14]


def test_n9_more_seed_file():
    n, seeds = sy.load_seeds(os.path.join(ROOT, "configs", "seeds", "n9_more.yaml"))
    assert n == 9 and [s["group"] for s in seeds] == [g for g in sy.GROUPS for _ in range(5)]   # grouped, 5 each
    _, pilot = sy.load_seeds(PILOT9)
    for g in sy.GROUPS:                                                         # the pilot's seeds lead their group
        assert [s["board"] for s in pilot if s["group"] == g] == [s["board"] for s in seeds if s["group"] == g][:2]
    classes = solution_classes(9)
    assert [classes.index(canonical(s["board"])) for s in seeds[:5]] == [11, 14, 40, 0, 13]
    assert [n_conflicts(s["board"]) for s in seeds[5:]] == [1, 1, 4, 2, 3, 1, 3, 2, 2, 5, 7, 7, 3, 4, 6]


def test_prompt_arms(tmp_path):
    board_args, _ = sy.parse_args(["--seeds", PILOT])
    ref_args, _ = sy.parse_args(["--seeds", PILOT, "--prompt", "reference"])
    assert board_args.out.endswith("Qwen3-8B_n7_T1_on_n7_pilot")                 # the pilot's folder: unchanged
    assert ref_args.out == board_args.out + "_reference"
    assert sy.run_meta(board_args, [])["example_prompt"] == EXAMPLE_PROMPT       # so the pilot's shards still merge
    assert sy.PROMPTS["reference"] != EXAMPLE_PROMPT

    sy.main(["--seeds", PILOT9, "--replies", "2", "--prompt", "reference", "--out", str(tmp_path / "ref")])
    msgs = FakeQueensLLM.messages
    assert msgs[:2] == [ROOT_PROMPT.format(n=9)] * 2                             # root: no board, no extra sentence
    assert all(sy.REFERENCE_SENTENCE in m and "Here is a board: [" in m for m in msgs[2:])
    assert msgs[2].endswith(sy.REFERENCE_SENTENCE + " Reply with only a list of 9 numbers, where the i-th number is "
                            "the column (1 to 9) of the queen in row i.")
    FakeQueensLLM.messages = []
    sy.main(["--seeds", PILOT9, "--replies", "2", "--out", str(tmp_path / "board")])
    assert not any(sy.REFERENCE_SENTENCE in m for m in FakeQueensLLM.messages)
    table = pd.read_csv(tmp_path / "board" / "yield.csv")
    assert [f"c{i}" for i in range(46)] == [c for c in table.columns if c.startswith("c") and c[1:].isdigit()]


@pytest.mark.parametrize("group,board,match", [
    ("solution", [5, 3, 1, 7, 2, 4, 6], "does not fit group"),        # invalid board in the solution group
    ("near_miss", [1, 3, 5, 7, 2, 4, 6], "does not fit group"),       # a solution in an invalid group
    ("random", [1, 2, 3], "not a board"),
    ("bogus", [1, 3, 5, 7, 2, 4, 6], "is not one of"),
])
def test_bad_seed_files(tmp_path, group, board, match):
    p = tmp_path / "s.yaml"
    p.write_text(f"n: 7\nseeds:\n  - group: {group}\n    board: {board}\n")
    with pytest.raises(ValueError, match=match):
        sy.load_seeds(str(p))


def test_yield_bookkeeping(tmp_path):
    table = sy.main(args(tmp_path)).set_index("group")
    r = pd.read_parquet(tmp_path / "replies.parquet")
    assert len(r) == 9 * 8 and len(table) == 9
    assert (table.replies == 8).all() and (table.well_formed == 0.75).all()
    sol = table.loc["solution"]
    assert (sol["yield"] == 0.75).all() and (sol.new_yield == 0.25).all()           # copy and mirror earn nothing
    assert (sol.copy_rate == 0.25).all() and (sol.image_rate == 0.25).all() and (sol.classes_reached == 1).all()
    bad = table[table.index != "solution"].drop("root")
    assert (bad["yield"] == 0.25).all() and (bad.new_yield == 0.25).all() and (bad.copy_rate == 0.25).all()
    root = table.loc["root"]
    assert root["yield"] == 0.75 and root.new_yield == 0.75 and root.copy_rate == 0 and root["c0"] == 4
    assert root["c1"] == 2 and root.classes_reached == 2
    assert table.seed_conflicts.fillna(-1).tolist() == [-1, 0, 0, 1, 2, 3, 1, 7, 5]
    assert table.seed_distance.fillna(-1).tolist() == [-1, 0, 0, 2, 2, 2, 3, 4, 3]
    assert table.seed_class.tolist() == [-1, 0, 4, -1, -1, -1, -1, -1, -1]
    copies = r[r.is_copy]
    assert (copies.hamming_to_seed == 0).all() and r[r.group == "root"].hamming_to_seed.isna().all()
    assert (r[r.is_image_of_seed].hamming_to_seed > 0).all()
    seeds = [s for _, ss in FakeQueensLLM.calls for s in ss]
    assert seeds == [sy.reply_seed(0, p, k) for p in range(9) for k in range(8)]


def test_sharded_with_crash_equals_single(tmp_path):
    single = sy.main(args(tmp_path / "one"))
    three = args(tmp_path / "three", "--n_shards", "3")
    FakeQueensLLM.calls, FakeQueensLLM.fail_on_call = [], 0
    with pytest.raises(RuntimeError):
        sy.main(three + ["--shard", "0"])
    sy.main(three + ["--shard", "1"])
    sy.main(three + ["--shard", "2"])
    with pytest.raises(FileNotFoundError, match="shard 0 of 3 is missing"):
        sy.main(three + ["--merge"])
    FakeQueensLLM.calls = []
    sy.main(three + ["--shard", "0"])                       # only the crashed shard is generated again
    assert len(FakeQueensLLM.calls) == 1 and len(FakeQueensLLM.calls[0][0]) == 24
    merged = sy.main(three + ["--merge"])
    pd.testing.assert_frame_equal(single, merged)
    a, b = (pd.read_parquet(tmp_path / d / "replies.parquet") for d in ("one", "three"))
    pd.testing.assert_frame_equal(a, b)
    FakeQueensLLM.calls = []
    sy.main(three + ["--shard", "1"])                       # finished shard: kept, no calls
    assert FakeQueensLLM.calls == []
    with pytest.raises(ValueError, match="different arguments"):
        sy.main(three + ["--merge", "--temperature", "0.5"])
