"""Figures from a seed_yield.py result (CPU), written to $RESULTS/plots/seed/.

    python analysis/seeds/seed_plots.py                                       # the n = 9 reference run
    python analysis/seeds/seed_plots.py --run $RESULTS/seed_yield/<tag> --plots yield

seed_yield_<tag>_boards.png: a gallery of hand-picked seeds and replies (GALLERIES[<tag>]). Each seed board is drawn
above the replies it led to, with an arrow naming the move (a row swap, a cyclic shift, ...) and how many of the seed's
replies gave exactly that board. Queens that attack each other are red and joined by a line. When at most 2 queens
moved, a dashed circle marks where a moved queen was and the changed rows are bold in the list under the board. Tags
give each board's case and how often the baselines produced it (a wrong board) or its class (a solution). Columns are
captioned bad -> good etc. (bad = invalid board, good = solution).

seed_yield_<tag>_yield.png: one row per prompt (the root, then the seeds in file order), two panels:
    (a) the prompt's replies by outcome. A solution is an edit of the seed (at most 2 queens moved: a row swap), a
        shift of the seed (its rows or columns moved cyclically, or those of a rotation / reflection of it), the
        seed's own class (a copy, rotation or reflection of a valid seed), or unrelated (anything else, and every root
        solution); a non-solution either finished thinking or ran out and was forced to answer.
    (b) its solutions by symmetry class. One column per class, ordered by how many baseline replies gave the class
        (most first; the classes the baselines never produced form a block at the right; the strip above shows the
        baseline counts); cell = replies in that class; a valid seed's own class is outlined.

Baselines = the n-board replies of check_strength.py (solutions and wrong boards) and check_onepass.py and the
multi_turn_onepass.py trajectories, both thinking modes; a reply or trajectory counts a board, and a class, once, as
configs/seeds/n9_more.yaml's notes do (n9_pilot.yaml's notes counted every multi-turn turn and every board of a class).
Each figure gets a CSV beside it with the plotted values.
"""
import argparse
import importlib.util
import json
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Rectangle  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from nqueens.queens import (BOARD, SOLUTION, all_solutions, canonical, images, n_conflicts, parse_key,  # noqa: E402
                            solution_classes)

_spec = importlib.util.spec_from_file_location("check_plots", os.path.join(ROOT, "analysis", "baseline",
                                                                         "check_plots.py"))
cp = importlib.util.module_from_spec(_spec)      # shared style, colors and save() of the baseline figures
_spec.loader.exec_module(cp)
INK, INK_2, AXIS, SURFACE = cp.INK, cp.INK_2, cp.AXIS, cp.SURFACE

DEFAULT_RUN = os.path.join(cp.RESULTS, "seed_yield", "Qwen3-8B_n9_T1_on_n9_pilot_reference")

# Hand-picked (seed, [replies]) for a run's gallery, key = the run folder's name. A seed with two replies forks. Each
# reply must be among the seed's replies in that run (checked).
GALLERIES = {
    "Qwen3-8B_n9_T1_on_n9_pilot_reference": [
        ("1,5,8,6,3,7,2,4,9", ["2,5,8,6,3,7,1,4,9", "5,1,8,6,3,7,2,4,9"]),    # the model's own favourite mistake: the
                                                                              # same swap fails (rows 1, 7) and works
        ("6,4,1,7,9,2,3,5,8", ["6,4,1,7,9,2,8,5,3", "2,4,1,7,9,6,3,5,8"]),    # one near miss, two different repairs
        ("2,4,1,7,9,6,3,5,8", ["8,2,4,1,7,9,6,3,5"]),                         # a shift into a never-produced class
        ("5,1,8,6,3,7,2,4,9", ["4,1,8,6,3,7,2,5,9"]),                         # asked for a different board, breaks it
    ],
    "Qwen3-8B_n9_T1_on_n9_more_reference": [
        ("1,5,8,6,3,7,2,4,9", ["2,5,8,6,3,7,1,4,9", "5,1,8,6,3,7,2,4,9"]),    # as in the pilot: swap rows 1, 7 fails
                                                                              # (2/32), rows 1, 2 works (14/32)
        ("4,7,8,1,5,2,9,3,6", ["4,7,1,8,5,2,9,3,6"]),                         # 4 conflicts, yet repaired by one swap
        ("6,4,1,7,9,2,3,5,8", ["6,4,1,7,9,2,8,5,3", "2,4,1,7,9,6,3,5,8"]),    # both pilot repairs again, one into a
                                                                              # never-produced class (14)
        ("2,4,1,7,9,6,3,5,8", ["3,5,2,8,1,7,4,6,9", "8,2,4,1,7,9,6,3,5"]),    # shifts: columns (11/32) and rows into
                                                                              # never-produced class 35 (1/32)
        ("5,1,8,6,3,7,2,4,9", ["5,1,8,6,3,9,2,4,7"]),                         # a valid seed broken by a swap
    ],
}

QUEEN = "♛"                                   # black chess queen (DejaVu Sans has it)
CONFLICT = "#dc3c3d"                               # dataviz status "critical"; always with a line and the legend text
LIGHT_SQUARE, DARK_SQUARE = "#ffffff", "#efefef"
CASES = {"root": "no board", "solution": "valid board", "near_miss": "near miss", "model": "the model's own wrong board",
         "random": "random board"}
# Reply outcomes in bar order: (name, legend label, color, hatch). Solutions take the categorical slots 1-4 in the
# palette's order (validated for neighbouring pairs, as in a stack); no solution is grey, hatched when forced.
OUTCOMES = [("edit", "solution: edit of the seed (≤ 2 queens moved)", "#257de0", None),
            ("shift", "solution: cyclic shift of the seed", "#f47230", None),
            ("unrelated", "solution: unrelated to the seed (and every no-board one)", "#00b894", None),
            ("same_class", "solution: the seed's own class (copy, rotation, reflection)", "#f2a600", None),
            ("no_solution", "no solution", "#d4d4d4", None),
            ("ran_out", "no solution: ran out of thinking, forced to answer", "#9a9a9a", "////")]
# Replies per class: sequential blue (dataviz steps 200, 300, 400, 500, 650); bins (lowest, highest or None).
COUNT_BINS = [(1, 1, "#9dc8f7"), (2, 2, "#6aabf1"), (3, 4, "#338ced"), (5, 7, "#2370cd"), (8, None, "#0f4a96")]
EMPTY_CELL = "#f3f3f3"
WHITE_TEXT_FROM = 5                                # counts on the two darkest bins are written in white


# ---------------------------------------------------------------- boards and moves

def row_shift(board, a: int) -> tuple:
    """Every queen moves down a rows, the bottom ones wrapping to the top."""
    n = len(board)
    return tuple(board[(i - a) % n] for i in range(n))


def col_shift(board, a: int) -> tuple:
    """Every queen moves right a columns, wrapping."""
    n = len(board)
    return tuple((c - 1 + a) % n + 1 for c in board)


def hamming(a, b) -> int:
    """Queens (rows) in which two boards differ."""
    return sum(u != v for u, v in zip(a, b))


def shifts(seed) -> set:
    """Cyclic row and column shifts (by 1..n-1) of the seed and of its rotations and reflections."""
    n = len(seed)
    return {f(im, a) for im in images(seed) for a in range(1, n) for f in (row_shift, col_shift)}


def distance(board) -> int:
    """Queens to move to reach the nearest solution (0 = a solution)."""
    return min(hamming(board, s) for s in all_solutions(len(board)))


def relation(seed, board) -> str:
    """How a solution relates to the seed it was shown: same_class, edit, shift or unrelated (no seed: unrelated)."""
    if seed is None:
        return "unrelated"
    if n_conflicts(seed) == 0 and canonical(board) == canonical(seed):
        return "same_class"
    if hamming(seed, board) <= 2:
        return "edit"
    if board in shifts(seed):
        return "shift"
    return "unrelated"


def outcome(seed, board, status: str, forced: bool) -> str:
    """A reply's bar segment (OUTCOMES name)."""
    if status == SOLUTION:
        return relation(seed, board)
    return "ran_out" if forced else "no_solution"


def describe_move(seed, board) -> str:
    """The move from seed to board in words."""
    n = len(seed)
    diff = [i for i in range(n) if seed[i] != board[i]]
    if not diff:
        return "copy"
    if len(diff) == 2 and (seed[diff[0]], seed[diff[1]]) == (board[diff[1]], board[diff[0]]):
        return f"swap rows {diff[0] + 1} and {diff[1] + 1}"
    for a in range(1, n):
        if board == row_shift(seed, a):
            return f"rows shifted {'down' if a <= n // 2 else 'up'} {min(a, n - a)}, wrapping"
        if board == col_shift(seed, a):
            return f"columns shifted {'right' if a <= n // 2 else 'left'} {min(a, n - a)}, wrapping"
    if board in images(seed):
        return "rotation / reflection"
    if board in shifts(seed):
        return "shift of a rotation / reflection"
    return f"{len(diff)} queens moved"


def attacking_pairs(board) -> list[tuple[int, int]]:
    """Row pairs (i, j), i < j, whose queens attack each other."""
    n = len(board)
    return [(i, j) for i in range(n) for j in range(i + 1, n)
            if board[i] == board[j] or abs(board[i] - board[j]) == j - i]


# ---------------------------------------------------------------- data

def load_run(run_dir: str) -> tuple[pd.DataFrame, dict]:
    replies = pd.read_parquet(os.path.join(run_dir, "replies.parquet"),
                              columns=["p", "k", "group", "seed", "board", "status", "cls", "forced"])
    replies["seed"] = replies.seed.fillna("").astype(str)
    replies["board"] = replies.board.fillna("").astype(str)
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    return replies, cfg


def _keys(cell) -> set:
    """The board keys in a ';'-joined replies.parquet cell (correct / wrong)."""
    return {k for k in cell.split(";") if k} if isinstance(cell, str) else set()


def baseline_counts(n: int, strength: str, onepass: str, multi_turn: str) -> tuple[pd.Series, pd.Series]:
    """(baseline units per solution class id, indexed 0..; baseline units per wrong board key) at board size n.
    A unit is a check_strength reply (one board), a check_onepass reply, or a multi_turn_onepass trajectory (all its
    turns together: later turns repeat the boards given in their prompt). A unit counts a board, and a class, once,
    as configs/seeds/n9_more.yaml's notes do."""
    s = pd.read_parquet(os.path.join(strength, "replies.parquet"), columns=["n", "board", "status"])
    s = s[s.n == n]
    units = [({b}, set()) if st == SOLUTION else (set(), {b}) for b, st in zip(s.board, s.status)
             if st in (SOLUTION, BOARD)]
    o = pd.read_parquet(os.path.join(onepass, "replies.parquet"), columns=["n", "correct", "wrong"])
    o = o[o.n == n]
    units += [(_keys(c), _keys(w)) for c, w in zip(o.correct, o.wrong)]
    m = pd.read_parquet(os.path.join(multi_turn, "replies.parquet"), columns=["n", "thinking", "i", "correct", "wrong"])
    m = m[m.n == n]
    units += [(set().union(*map(_keys, g.correct)), set().union(*map(_keys, g.wrong)))
              for _, g in m.groupby(["thinking", "i"])]
    cid = {c: i for i, c in enumerate(solution_classes(n))}
    classes = [c for correct, _ in units for c in {cid[canonical(parse_key(k))] for k in correct}]
    per_class = pd.Series(classes, dtype=int).value_counts().reindex(range(len(cid)), fill_value=0)
    return per_class, pd.Series([k for _, wrong in units for k in wrong], dtype=object).value_counts()


def yield_values(replies: pd.DataFrame, n: int) -> pd.DataFrame:
    """One row per prompt: seed facts, replies per outcome, solutions, classes, and replies per class c0.."""
    classes = solution_classes(n)
    cid = {c: i for i, c in enumerate(classes)}
    rows = []
    for p, g in replies.groupby("p", sort=True):
        key = g.seed.iloc[0]
        seed = parse_key(key)
        valid = seed is not None and n_conflicts(seed) == 0
        kinds = [outcome(seed, parse_key(b), s, bool(f)) for b, s, f in zip(g.board, g.status, g.forced)]
        sol = g[g.status == SOLUTION]
        row = {"p": int(p), "group": g.group.iloc[0], "seed": key,
               "seed_conflicts": n_conflicts(seed) if seed is not None else -1,
               "seed_distance": distance(seed) if seed is not None else -1,
               "seed_class": cid[canonical(seed)] if valid else -1, "replies": len(g)}
        row.update({name: kinds.count(name) for name, *_ in OUTCOMES})
        row.update({"solutions": len(sol), "classes": int(sol.cls.nunique())})
        row.update({f"c{i}": int((sol.cls == i).sum()) for i in range(len(classes))})
        rows.append(row)
    return pd.DataFrame(rows)


def gallery_values(replies: pd.DataFrame, gallery: list, n: int, per_class: pd.Series,
                   per_wrong: pd.Series) -> pd.DataFrame:
    """One row per gallery arrow: seed and reply facts, the move, and how many of the seed's replies gave the reply.
    baseline = baseline replies that gave the board's class (a solution) or the board itself (otherwise)."""
    cid = {c: i for i, c in enumerate(solution_classes(n))}

    def facts(board, prefix):
        k = n_conflicts(board)
        cls = cid[canonical(board)] if k == 0 else -1
        return {f"{prefix}_conflicts": k, f"{prefix}_class": cls,
                f"{prefix}_baseline": int(per_class[cls]) if k == 0 else int(per_wrong.get(",".join(map(str, board)), 0))}

    rows = []
    for seed_key, reply_keys in gallery:
        mine = replies[replies.seed == seed_key]
        if mine.empty:
            raise ValueError(f"gallery seed {seed_key} is not a seed of this run")
        seed = parse_key(seed_key)
        for key in reply_keys:
            count = int((mine.board == key).sum())
            if not count:
                raise ValueError(f"no reply to seed {seed_key} is the gallery's {key}")
            board = parse_key(key)
            rows.append({"seed": seed_key, "group": mine.group.iloc[0], **facts(seed, "seed"),
                         "seed_distance": distance(seed), "reply": key, **facts(board, "reply"),
                         "move": describe_move(seed, board),
                         "outcome": outcome(seed, board, SOLUTION if n_conflicts(board) == 0 else BOARD, False),
                         "count": count, "replies": len(mine)})
    return pd.DataFrame(rows)


def class_order(per_class: pd.Series) -> list[int]:
    """Class ids by baseline replies, most first (ties: lower id first); never-produced classes last."""
    return sorted(per_class.index, key=lambda c: (-per_class[c], c))


# ---------------------------------------------------------------- text

def plural(k: int, word: str, words: str | None = None) -> str:
    return f"{k} {word if k == 1 else (words or word + 's')}"


def baseline_text(valid: bool, count: int, top: int, reply: bool = False) -> str:
    if valid:
        if count == 0:
            return ("new: " if reply else "") + "class never produced in the baselines"
        if count == top:
            return f"the model's most common class ({count} baseline replies)"
        return f"class given by {plural(count, 'baseline reply', 'baseline replies')}"
    return "never given in the baselines" if count == 0 else f"the model gave it in {count} baseline replies"


def seed_tag(row, top: int) -> list[tuple[str, str, str]]:
    """(text, color, weight) lines above a seed board."""
    if row.seed_conflicts == 0:
        return [(f"Valid board, class {row.seed_class}", INK, "bold"),
                (baseline_text(True, row.seed_baseline, top), INK_2, "normal")]
    head = {"near_miss": "Near miss", "model": "The model's own wrong board", "random": "Random board"}
    return [(head.get(row.group, row.group), INK, "bold"),
            (f"{plural(row.seed_conflicts, 'conflict')}, {row.seed_distance} queens from a solution", INK_2, "normal"),
            (baseline_text(False, row.seed_baseline, top), INK_2, "normal")]


def reply_tag(row, top: int) -> list[tuple[str, str, str]]:
    """(text, color, weight) lines under a reply board."""
    if row.reply_conflicts == 0:
        new = row.reply_baseline == 0
        return [(f"Solution, class {row.reply_class}", INK, "bold"),
                (baseline_text(True, row.reply_baseline, top, reply=True), INK if new else INK_2, "bold" if new else "normal")]
    return [(f"Not a solution: {plural(row.reply_conflicts, 'conflict')}", INK, "bold"),
            (baseline_text(False, row.reply_baseline, top), INK_2, "normal")]


def list_text(board, changed: set) -> str:
    """The board as the model writes it, changed rows bold (mathtext)."""
    return "$[" + r",\ ".join(rf"\mathbf{{{c}}}" if i in changed else str(c) for i, c in enumerate(board)) + "]$"


def prompt_sentence(cfg: dict) -> str:
    """The prompt's text from "Here is a board" to the reply format, the board written [..]."""
    t = cfg["example_prompt"]
    start, end = t.find("Here is a board"), t.find(" Reply with only")
    return t[start:end].replace("{example}", "[..]") if 0 <= start < end else t


# ---------------------------------------------------------------- drawing

def draw_board(ax, board, cell_pt: float, ghosts=()) -> None:
    """A board in ax (row 1 at the top): checkered squares, row / column numbers, queens (red if attacked, a red line
    per attacking pair) and dashed circles at the ghosts' (row, column) squares."""
    n = len(board)
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for r in range(n):
        for c in range(n):
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=DARK_SQUARE if (r + c) % 2 else LIGHT_SQUARE, linewidth=0))
    ax.add_patch(Rectangle((0, 0), n, n, fill=False, edgecolor=AXIS, linewidth=0.8))
    for i in range(n):
        ax.text(-0.25, i + 0.5, str(i + 1), ha="right", va="center", fontsize=6.5, color=INK_2, clip_on=False)
        ax.text(i + 0.5, -0.2, str(i + 1), ha="center", va="bottom", fontsize=6.5, color=INK_2, clip_on=False)
    pairs = attacking_pairs(board)
    for i, j in pairs:
        ax.plot([board[i] - 0.5, board[j] - 0.5], [i + 0.5, j + 0.5], color=CONFLICT, linewidth=1.4, zorder=2,
                solid_capstyle="round")
    attacked = {i for p in pairs for i in p}
    for r, c in ghosts:
        ax.add_patch(Circle((c - 0.5, r + 0.5), 0.36, fill=False, edgecolor=INK_2, linewidth=0.9,
                            linestyle=(0, (2, 1.5)), zorder=2))
    for i, c in enumerate(board):
        ax.text(c - 0.5, i + 0.55, QUEEN, ha="center", va="center", fontsize=0.8 * cell_pt,
                color=CONFLICT if i in attacked else INK, zorder=3)


def text_lines(fig, inches, x: float, y: float, lines) -> None:
    """Tag lines centered at x, from y (inches) down; the first (the heading) larger."""
    yy = y
    for k, (text, color, weight) in enumerate(lines):
        fig.text(x, yy, text, ha="center", va="top", color=color, fontsize=9 if k == 0 else 7.5, fontweight=weight,
                 transform=inches)
        yy -= 0.2 if k == 0 else 0.16


def plot_boards(run_dir: str, gallery: list, baselines: tuple, out_dir: str, name: str | None = None) -> str:
    replies, cfg = load_run(run_dir)
    n = int(cfg["n"])
    per_class, per_wrong = baseline_counts(n, *baselines)
    values = gallery_values(replies, gallery, n, per_class, per_wrong)
    top = int(per_class.max())

    B, COL, M = 1.95, 2.8, 0.45                         # board side, column width, side margin (inches)
    H_TITLE, H_CAP, H_SEEDTAG, H_LIST, H_ARROW, H_REPLYTAG, H_FOOT = 0.95, 0.42, 0.78, 0.32, 1.25, 0.6, 0.62
    cols = len(values)
    W = 2 * M + cols * COL
    H = H_TITLE + H_CAP + H_SEEDTAG + B + H_LIST + H_ARROW + B + H_LIST + H_REPLYTAG + H_FOOT
    fig = plt.figure(figsize=(W, H))
    # positions in inches from the bottom left, through transFigure so that savefig's tight crop moves them with the
    # axes (fig.dpi_scale_trans would stay put)
    inches = Affine2D().scale(1 / W, 1 / H) + fig.transFigure
    cell_pt = B / n * 72

    def board_axes(cx, bottom):
        return fig.add_axes([(cx - B / 2) / W, bottom / H, B / W, B / H])

    x_col = [M + COL * (j + 0.5) for j in range(cols)]
    y_cap = H - H_TITLE - 0.12
    y_seed_top = H - H_TITLE - H_CAP - H_SEEDTAG
    y_seed = y_seed_top - B
    y_reply_top = y_seed - H_LIST - H_ARROW
    y_reply = y_reply_top - B

    # captions: bad / good -> bad / good per reply column, adjacent equal captions merged
    caps = [f"{'good' if r.seed_conflicts == 0 else 'bad'} → {'good' if r.reply_conflicts == 0 else 'bad'}"
            for r in values.itertuples()]
    j = 0
    while j < cols:
        k = j
        while k + 1 < cols and caps[k + 1] == caps[j]:
            k += 1
        x0, x1 = x_col[j] - COL / 2 + 0.18, x_col[k] + COL / 2 - 0.18
        fig.text((x0 + x1) / 2, y_cap, caps[j], ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK,
                 transform=inches)
        fig.add_artist(Line2D([x0, x1], [y_cap - 0.27] * 2, color=AXIS, linewidth=0.8, transform=inches))
        j = k + 1

    j = 0
    for seed_key, reply_keys in gallery:
        rows = values.iloc[j:j + len(reply_keys)]
        seed = parse_key(seed_key)
        cx = float(np.mean(x_col[j:j + len(reply_keys)]))
        text_lines(fig, inches, cx, y_seed_top + H_SEEDTAG - 0.06, seed_tag(rows.iloc[0], top))
        draw_board(board_axes(cx, y_seed), seed, cell_pt)
        fig.text(cx, y_seed - 0.08, list_text(seed, set()), ha="center", va="top", fontsize=8, color=INK,
                 transform=inches)
        for i, row in enumerate(rows.itertuples()):
            rx = x_col[j + i]
            board = parse_key(row.reply)
            edit = 0 < hamming(seed, board) <= 2
            changed = {r for r in range(n) if seed[r] != board[r]} if edit else set()
            draw_board(board_axes(rx, y_reply), board, cell_pt, ghosts=[(r, seed[r]) for r in changed])
            fig.text(rx, y_reply - 0.08, list_text(board, changed), ha="center", va="top", fontsize=8, color=INK,
                     transform=inches)
            text_lines(fig, inches, rx, y_reply - H_LIST - 0.02, reply_tag(row, top))
            # arrow from under the seed's list to above the reply's column numbers; label at 60% of the way
            a0, a1 = (cx, y_seed - H_LIST + 0.02), (rx, y_reply_top + 0.2)
            fig.add_artist(FancyArrowPatch(a0, a1, arrowstyle="-|>", mutation_scale=13, linewidth=1.3, color=INK_2,
                                           shrinkA=0, shrinkB=0, transform=inches))
            lx, ly = a0[0] + 0.6 * (a1[0] - a0[0]), a0[1] + 0.55 * (a1[1] - a0[1])
            box = {"boxstyle": "round,pad=0.25", "facecolor": SURFACE, "edgecolor": "none"}
            # wrapped so that the two labels of a fork (1.7 in apart) do not run into each other
            fig.text(lx, ly + 0.01, textwrap.fill(row.move, 24), ha="center", va="bottom", fontsize=8.5,
                     fontweight="bold", color=INK, linespacing=1.15,
                     bbox=box, transform=inches)
            fig.text(lx, ly - 0.01, f"{row.count} of {row.replies} replies", ha="center", va="top", fontsize=8,
                     color=INK_2, bbox=box, transform=inches)
        j += len(reply_keys)

    model = cfg["model"].split("/")[-1]
    fig.text(M, H - 0.25, f"{model}, n = {n}, thinking {cfg['thinking']}: boards shown in the prompt (top) and replies "
             "they led to (bottom)", ha="left", va="top", fontsize=12, fontweight="bold", color=INK,
             transform=inches)
    fig.text(M, H - 0.55, f"Prompt: “… {prompt_sentence(cfg)}”  {cfg['replies']} replies per board. "
             "Bad = an invalid board, good = a solution. Hand-picked examples.",
             ha="left", va="top", fontsize=8.5, color=INK_2, transform=inches)
    fig.text(M, 0.42, f"Red {QUEEN} joined by a red line: queens that attack each other.  Dashed circle and bold "
             "number: where a moved queen was, and the rows that changed (drawn when at most 2 queens moved).  "
             "Count on an arrow: replies to that board that gave exactly the board below.",
             ha="left", va="top", fontsize=7.5, color=INK_2, transform=inches)
    fig.text(M, 0.24, f"Classes: solutions up to rotation and reflection ({len(per_class)} at n = {n}).  Baselines: "
             f"every n = {n} reply of check_strength and check_onepass and trajectory of multi_turn_onepass (both "
             "thinking modes; each counts a board, and a class, once).", ha="left", va="top", fontsize=7.5, color=INK_2,
             transform=inches)
    name = name or f"seed_yield_{os.path.basename(os.path.normpath(run_dir))}"
    return cp.save(fig, values, os.path.join(out_dir, f"{name}_boards.png"))


def count_color(k: int) -> str:
    for lo, hi, color in COUNT_BINS:
        if k >= lo and (hi is None or k <= hi):
            return color
    return EMPTY_CELL


def row_positions(groups) -> list[float]:
    """y of each prompt row (0 = top), with half a row between groups."""
    ys, y, prev = [], 0.0, None
    for g in groups:
        if prev is not None:
            y += 1.0 + (0.5 if g != prev else 0.0)
        ys.append(y)
        prev = g
    return ys


def per_case_text(values: pd.DataFrame) -> str:
    """'k boards per case' (seed groups, root excluded), or each group's count when they differ."""
    sizes = values[values.group != "root"].groupby("group", sort=False).size()
    if sizes.nunique() == 1:
        return f"{plural(int(sizes.iloc[0]), 'board')} per case"
    return ", ".join(f"{plural(int(k), CASES.get(g, g) + ' seed')}" for g, k in sizes.items())


def row_label(row) -> str:
    if row.group == "root":
        return "no board\n(the baseline prompt)"
    head = f"valid board, class {row.seed_class}" if row.seed_conflicts == 0 else CASES.get(row.group, row.group)
    return f"{head}\n[{row.seed}]  d = {row.seed_distance}"


def plot_yield(run_dir: str, baselines: tuple, out_dir: str, name: str | None = None) -> str:
    replies, cfg = load_run(run_dir)
    n, K = int(cfg["n"]), int(cfg["replies"])
    values = yield_values(replies, n)
    per_class, _ = baseline_counts(n, *baselines)
    order = class_order(per_class)
    never = [c for c in order if per_class[c] == 0]
    xs = {c: i + (0.8 if per_class[c] == 0 else 0.0) for i, c in enumerate(order)}   # a gap before the never block
    ys = row_positions(values.group)
    seps = [(ys[i] + ys[i + 1]) / 2 for i in range(len(ys) - 1) if values.group[i] != values.group[i + 1]]

    unit = 0.42                                          # inches per row unit
    span = ys[-1] - ys[0] + 1.2
    W, H_TOP, H_STRIP, H_MAIN, H_BOTTOM = 16.0, 1.05, 0.75, span * unit, 1.45
    H = H_TOP + H_STRIP + 0.12 + H_MAIN + H_BOTTOM
    fig = plt.figure(figsize=(W, H))
    L_BAR, W_BAR, GAP, W_MAP = 2.55, 3.8, 1.45, 8.0       # inches: label room, bars, bar labels, map
    ax_bar = fig.add_axes([L_BAR / W, H_BOTTOM / H, W_BAR / W, H_MAIN / H])
    x_map = L_BAR + W_BAR + GAP
    ax_map = fig.add_axes([x_map / W, H_BOTTOM / H, W_MAP / W, H_MAIN / H], sharey=ax_bar)
    ax_strip = fig.add_axes([x_map / W, (H_BOTTOM + H_MAIN + 0.12) / H, W_MAP / W, H_STRIP / H], sharex=ax_map)
    ylim = (ys[-1] + 0.6, ys[0] - 0.6)

    # (a) outcomes
    for y, row in zip(ys, values.itertuples()):
        left = 0
        for key, _, color, hatch in OUTCOMES:
            w = getattr(row, key)
            if w:
                ax_bar.barh(y, w, left=left, height=0.68, color=color, edgecolor=SURFACE, linewidth=1.5, hatch=hatch)
            left += w
        ax_bar.text(row.replies + 0.3, y, f"{row.solutions}/{row.replies} solutions\n"
                    f"{plural(row.classes, 'class', 'classes')}", ha="left", va="center", fontsize=8, color=INK,
                    clip_on=False, linespacing=1.25)
    ax_bar.set_xlim(0, K)
    ax_bar.set_xticks(np.linspace(0, K, 5) if K % 4 == 0 else np.arange(0, K + 1, max(1, K // 4)))
    ax_bar.set_ylim(*ylim)
    ax_bar.set_yticks(ys, [row_label(r) for r in values.itertuples()], fontsize=8, color=INK)
    ax_bar.tick_params(axis="y", length=0, labelcolor=INK)
    ax_bar.grid(axis="y", visible=False)
    ax_bar.set_xlabel(f"replies (of {K})")
    ax_bar.set_title(f"(a) What each prompt's {K} replies gave", pad=(H_STRIP + 0.12) * 72 + 8)  # level with (b)
    for s in seps:
        ax_bar.axhline(s, color=AXIS, linewidth=0.6, xmin=-0.6, clip_on=False)
    handles = [Patch(facecolor=c, edgecolor=SURFACE, hatch=h, label=lab) for _, lab, c, h in OUTCOMES]
    ax_bar.legend(handles=handles, loc="lower left", bbox_to_anchor=(-L_BAR / W_BAR, 1 + 0.08 / H_MAIN), ncol=2,
                  fontsize=7.5, handlelength=1.6, columnspacing=1.4, borderaxespad=0)   # under the title

    # (b) class map
    for y, row in zip(ys, values.itertuples()):
        for c in order:
            k = getattr(row, f"c{c}")
            ax_map.add_patch(Rectangle((xs[c] - 0.43, y - 0.36), 0.86, 0.72, facecolor=count_color(k), linewidth=0))
            if k:
                ax_map.text(xs[c], y, str(k), ha="center", va="center", fontsize=6.5,
                            color=SURFACE if k >= WHITE_TEXT_FROM else INK)
        if row.seed_class >= 0:
            x = xs[row.seed_class]
            ax_map.add_patch(Rectangle((x - 0.5, y - 0.44), 1.0, 0.88, fill=False, edgecolor=INK, linewidth=1.3))
    for s in seps:
        ax_map.axhline(s, color=AXIS, linewidth=0.6)
    xmax = max(xs.values())
    ax_map.set_xlim(-0.7, xmax + 0.7)
    ax_map.set_xticks([xs[c] for c in order], [str(c) for c in order], fontsize=6)
    ax_map.tick_params(axis="x", length=0, pad=2)
    ax_map.tick_params(axis="y", left=False, labelleft=False)
    ax_map.grid(False)
    for side in ax_map.spines.values():
        side.set_visible(False)
    ax_map.set_xlabel("solution class id, ordered by how many baseline replies gave it (most first)")
    seed_rows = values[values.group != "root"]
    reached = sorted({c for c in range(len(per_class)) if seed_rows[f"c{c}"].sum()})
    root_classes = sorted({c for c in range(len(per_class)) if values[values.group == "root"][f"c{c}"].sum()})
    new = [c for c in reached if per_class[c] == 0]
    cell = [Patch(facecolor=col, label=f"{lo}" if hi == lo else (f"{lo}–{hi}" if hi else f"{lo}+"))
            for lo, hi, col in COUNT_BINS]
    cell.append(Patch(facecolor=SURFACE, edgecolor=INK, linewidth=1.3, label="the seed's own class"))
    ax_map.legend(handles=cell, loc="upper right", bbox_to_anchor=(1.0, -0.52 / H_MAIN), ncol=len(cell), fontsize=7.5,
                  title="replies in the class", title_fontsize=7.5, alignment="right", handlelength=1.2,
                  columnspacing=1.0)

    # baseline strip over the map
    ax_strip.bar([xs[c] for c in order], [per_class[c] for c in order], width=0.8, color="#b4b4b4", linewidth=0)
    ax_strip.set_ylim(0, per_class.max() * 1.05)
    ax_strip.set_yticks([0, int(per_class.max())])
    ax_strip.tick_params(axis="x", labelbottom=False, length=0)
    ax_strip.tick_params(axis="y", length=0, labelsize=7)
    ax_strip.grid(axis="x", visible=False)
    ax_strip.spines["left"].set_visible(False)
    ax_strip.set_ylabel("baseline\nreplies", fontsize=7.5, rotation=0, ha="right", va="center")
    if never:
        x0, x1 = xs[never[0]] - 0.45, xs[never[-1]] + 0.45
        ax_strip.annotate("", (x0, 0.1 * per_class.max()), (x1, 0.1 * per_class.max()),
                          arrowprops={"arrowstyle": "|-|,widthA=0.3,widthB=0.3", "color": INK_2, "linewidth": 0.8})
        ax_strip.text((x0 + x1) / 2, 0.2 * per_class.max(), f"never produced ({len(never)})", ha="center",
                      va="bottom", fontsize=7.5, color=INK_2)
    ax_strip.set_title(f"(b) Solution classes reached: no board {len(root_classes)}, the {len(seed_rows)} boards "
                       f"{len(reached)}" + (f" ({len(new)} never produced before: {', '.join(map(str, new))})"
                                            if new else ""), pad=8)

    model = cfg["model"].split("/")[-1]
    budget = f"{cfg['max_tokens']:,} thinking + {cfg['answer_tokens']:,} forced-answer tokens"
    fig.text(0.12 / W, 1 - 0.18 / H, f"{model}, n = {n}, thinking {cfg['thinking']}: what each board in the prompt "
             f"led to ({K} replies per prompt, {budget})", ha="left", va="top", fontsize=12, fontweight="bold",
             color=INK)
    fig.text(0.12 / W, 1 - 0.5 / H, f"Prompt: “… {prompt_sentence(cfg)}”  One run, {per_case_text(values)}; "
             "d = queens to move to reach the nearest solution (0 = valid).", ha="left", va="top", fontsize=8.5,
             color=INK_2)
    fig.text(0.12 / W, 0.18 / H, "Edit = at most 2 queens moved (a row swap).  Shift = the seed, or a rotation / "
             "reflection of it, with all rows or all columns moved cyclically.  Classes: solutions up to rotation and "
             f"reflection ({len(per_class)} at n = {n}).\nBaselines: every n = {n} reply of check_strength and "
             "check_onepass and trajectory of multi_turn_onepass (both thinking modes; each counts a class once).",
             ha="left", va="bottom", fontsize=7.5, color=INK_2, linespacing=1.4)

    csv = values.copy()
    base_row = {"p": -1, "group": "baselines", "seed": "", **{f"c{c}": int(per_class[c]) for c in per_class.index}}
    csv = pd.concat([csv, pd.DataFrame([base_row])], ignore_index=True)
    name = name or f"seed_yield_{os.path.basename(os.path.normpath(run_dir))}"
    return cp.save(fig, csv, os.path.join(out_dir, f"{name}_yield.png"))


PLOTS = ("boards", "yield")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=DEFAULT_RUN, help="a seed_yield.py result folder")
    ap.add_argument("--plots", nargs="+", choices=PLOTS, default=list(PLOTS), help="which figures to make")
    ap.add_argument("--strength", default=cp.DEFAULT_STRENGTH, help="baseline: a check_strength.py result folder")
    ap.add_argument("--onepass", default=cp.DEFAULT_ONEPASS, help="baseline: a check_onepass.py result folder")
    ap.add_argument("--multi_turn", default=cp.DEFAULT_MULTI_TURN, help="baseline: a multi_turn_onepass.py folder")
    ap.add_argument("--out", default=os.path.join(cp.RESULTS, "plots", "seed"))
    args = ap.parse_args(argv)
    tag = os.path.basename(os.path.normpath(args.run))
    if "boards" in args.plots and tag not in GALLERIES:
        raise SystemExit(f"no gallery for {tag}: add its (seed, replies) to GALLERIES, or pass --plots yield")
    cp.style()
    os.makedirs(args.out, exist_ok=True)
    baselines = (args.strength, args.onepass, args.multi_turn)
    if "boards" in args.plots:
        plot_boards(args.run, GALLERIES[tag], baselines, args.out)
    if "yield" in args.plots:
        plot_yield(args.run, baselines, args.out)


if __name__ == "__main__":
    main()
