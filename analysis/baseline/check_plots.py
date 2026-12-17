"""Figures from the baseline checks (check_strength.py, check_onepass.py, multi_turn_onepass.py), written to
$RESULTS/plots/baseline/ (CPU only).

    python analysis/baseline/check_plots.py
    python analysis/baseline/check_plots.py --plots onepass --onepass /data/danyoungday/results/nqueens/onepass/<run>

single.png (check_strength.py: one board per reply). One panel per thinking mode, the same 0-1 y axis, four groups
of bars with one bar per n:
    formatting  share of replies that parse to a board (well-formed)
    solve rate  share of replies that are a solution
    coverage    distinct solutions found / all solutions of that n
    tokens      mean reply length / the most a reply could use (max_tokens, + answer_tokens with budget forcing)

single_dist.png (check_strength.py): which solutions the replies hit, and how often. For each (mode, n) the distinct
solutions are ranked by how many replies gave them; group k holds every n's k-th most frequent solution (a different
board for each n), one bar per n, height = share of all replies. An n's bars add up to its solve rate; the CSV names
the board behind each bar.

onepass.png (check_onepass.py: all solutions in one reply). One panel per thinking mode, the same 0-1 y axis; for
each n, boxplots over replies of
    coverage    distinct solutions in the reply / all solutions of that n
    solve rate  share of the reply's distinct boards that are solutions (replies listing no board are left out;
                distinct, so a reply repeating one board hundreds of times counts it once)
    tokens      reply length / the most a reply could use

onepass_dist.png (check_onepass.py): which solutions the replies list, and how often. One row per n, one column per
thinking mode; a bar per solution that some reply listed, height = share of replies that list it (1 = every reply),
most often first. Shares do not add up to 1 (a reply lists many solutions). Each panel's title counts the solutions
found by any reply and the mean per reply; the CSV names the board behind each bar.

multi_turn_onepass.png (multi_turn_onepass.py): how many solutions a trajectory has found by each turn. One row per
n, one column per thinking mode, the same 0-1 y axis = solutions found so far / all solutions of that n; line = mean
over trajectories, band (and its edges) = min to max. Each panel's title gives the counts after the last turn.

Each figure gets a CSV beside it (same name, .csv): the plotted values for bars, the box statistics for boxplots.
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from nqueens.queens import all_solutions  # noqa: E402

RESULTS = "/data/danyoungday/results/nqueens"
DEFAULT_STRENGTH = os.path.join(RESULTS, "strength", "Qwen3-8B_T1_off-on")
DEFAULT_ONEPASS = os.path.join(RESULTS, "onepass", "Qwen3-8B_T1_off-on")
DEFAULT_MULTI_TURN = os.path.join(RESULTS, "multi_turn_onepass", "Qwen3-8B_T1_off-on")

# Style: the dataviz reference palette, light mode. Text in ink tokens, never a series color; hairline solid grid.
SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Board sizes n = 4..10: viridis, dark purple (n 4) -> green (n 10), sampled at 7 even steps of 0 .. 0.773, where
# viridis is still 2:1 on white (its pale-yellow end would wash out). Fixed per n, so an n has the same color in every
# figure whichever other n are present. Chosen over a one-hue blue ramp whose steps looked alike: the dataviz
# validator puts the closest neighbours at dE 9.6 (normal vision) / 8.2 (colour-blind, passes) vs 6.6 / 6.1 for the
# blue ramp; lightness still rises monotonically with n.
N_RAMP = ["#440154", "#472d7b", "#3a538b", "#2b748e", "#20938c", "#2db27d", "#69cd5b"]
FIRST_N = 4
# Unordered series: categorical slots in fixed order (blue, orange, aqua). The first three validate on every pair,
# not just neighbours. Orange and aqua are below 3:1 on white, so they always come with a legend and the CSV.
CATEGORICAL = ["#257de0", "#f47230", "#00b894"]

SINGLE_METRICS = [("formatting", "well_formed"), ("solve rate", "solution_rate"), ("coverage", "coverage"),
                  ("tokens", "token_share")]
ONEPASS_METRICS = [("coverage", "coverage"), ("solve rate", "precision"), ("tokens", "token_share")]


def n_color(n: int) -> str:
    """The color of board size n (the same in every figure)."""
    if not FIRST_N <= n < FIRST_N + len(N_RAMP):
        raise ValueError(f"n = {n}: colors cover n {FIRST_N}..{FIRST_N + len(N_RAMP) - 1}; extend N_RAMP")
    return N_RAMP[n - FIRST_N]


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK_2, "text.color": INK,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK_2, "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "figure.titlesize": 11, "figure.titleweight": "bold", "savefig.dpi": 160, "font.family": "sans-serif",
    })


def save(fig, values: pd.DataFrame, path: str) -> str:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    values.to_csv(os.path.splitext(path)[0] + ".csv", index=False)
    print(f"[plots] wrote {path} (+ .csv)")
    return path


def load_run(run_dir: str, table_name: str) -> tuple[pd.DataFrame, dict]:
    table = pd.read_csv(os.path.join(run_dir, table_name))
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    return table, cfg


def token_budget(cfg: dict, thinking: bool) -> int:
    """The most tokens a reply could use: max_tokens, plus answer_tokens when thinking with budget forcing."""
    return cfg["max_tokens_on"] + cfg.get("answer_tokens", 0) if thinking else cfg["max_tokens_off"]


def budget_text(cfg: dict, thinking: bool) -> str:
    if thinking and cfg.get("answer_tokens", 0):
        return f"max {cfg['max_tokens_on']:,} + {cfg['answer_tokens']:,} answer tokens"
    return f"max {token_budget(cfg, thinking):,} tokens"


def grouped_bars(ax, heights: dict, ns: list) -> None:
    """Groups at x = 0, 1, ...; inside each, one bar per n at a fixed slot. heights[n] = one height per group."""
    slot = 0.8 / len(ns)                                    # each group spans 0.8 of its unit
    for j, n in enumerate(ns):
        x = np.arange(len(heights[n])) - 0.4 + slot * (j + 0.5)
        ax.bar(x, heights[n], width=0.8 * slot, color=n_color(n), linewidth=0, label=f"n = {n}")


def bar_panel(ax, cfg: dict, thinking: bool, groups: list) -> None:
    ax.set_xticks(range(len(groups)), groups)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 5))
    ax.set_title(f"Thinking {'on' if thinking else 'off'} ({budget_text(cfg, thinking)})")


def single_values(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Long table (thinking, n, metric, value) of what single.png plots."""
    t = table.assign(thinking=table.thinking.astype(bool))
    t["token_share"] = t.mean_tokens / [token_budget(cfg, th) for th in t.thinking]
    rows = [{"thinking": bool(r.thinking), "n": int(r.n), "metric": label, "value": float(getattr(r, col))}
            for r in t.itertuples() for label, col in SINGLE_METRICS]
    return pd.DataFrame(rows)


def plot_single(strength_dir: str, out_dir: str) -> str:
    table, cfg = load_run(strength_dir, "strength.csv")
    values = single_values(table, cfg)
    ns = sorted(values.n.unique())
    modes = sorted(values.thinking.unique())               # False (off) first
    groups = [label for label, _ in SINGLE_METRICS]

    fig, axes = plt.subplots(1, len(modes), figsize=(5.2 * len(modes) + 1.2, 3.8), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, thinking in zip(axes[0], modes):
        sub = values[values.thinking == thinking].set_index(["n", "metric"]).value
        grouped_bars(ax, {n: [sub[(n, g)] for g in groups] for n in ns}, ns)
        bar_panel(ax, cfg, thinking, groups)
    axes[0][0].set_ylabel("proportion")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right upper")
    fig.suptitle(f"{cfg['model'].split('/')[-1]}, one board per reply: {cfg['samples']} samples per n, "
                 f"T = {cfg['temperature']:g}", x=0.01, ha="left")
    fig.supxlabel("formatting = well-formed replies, solve rate = correct replies, coverage = distinct solutions / "
                  "all solutions, tokens = mean reply length / max tokens", fontsize=8, color=INK_2)
    return save(fig, values, os.path.join(out_dir, "single.png"))


def rank_solutions(hits: pd.DataFrame, totals: pd.Series) -> pd.DataFrame:
    """(thinking, n, rank, board, count, replies, share) from hits = one row per (reply, solution it gave) and totals =
    replies per (thinking, n): each cell's distinct solutions, rank 1 = given by the most replies (ties broken by
    board key); share = count / the cell's replies."""
    v = hits.groupby(["thinking", "n", "board"]).size().rename("count").reset_index()
    v = v.sort_values(["thinking", "n", "count", "board"], ascending=[True, True, False, True], ignore_index=True)
    v["rank"] = v.groupby(["thinking", "n"]).cumcount() + 1
    v = v.join(totals.rename("replies"), on=["thinking", "n"])
    v["share"] = v["count"] / v.replies
    return v[["thinking", "n", "rank", "board", "count", "replies", "share"]]


def single_dist_values(replies: pd.DataFrame) -> pd.DataFrame:
    """rank_solutions for check_strength replies (one board each): share = replies that gave the solution."""
    sol = replies[replies.status == "solution"]
    return rank_solutions(sol[["thinking", "n", "board"]], replies.groupby(["thinking", "n"]).size())


def plot_single_dist(strength_dir: str, out_dir: str) -> str:
    with open(os.path.join(strength_dir, "config.json")) as f:
        cfg = json.load(f)
    replies = pd.read_parquet(os.path.join(strength_dir, "replies.parquet"),
                              columns=["thinking", "n", "board", "status"])
    replies["thinking"] = replies.thinking.astype(bool)
    values = single_dist_values(replies)
    ns = sorted(replies.n.unique())
    modes = sorted(replies.thinking.unique())
    ranks = list(range(1, int(values["rank"].max()) + 1)) if len(values) else [1]   # the same ranks in every panel

    fig, axes = plt.subplots(1, len(modes), figsize=(5.2 * len(modes) + 1.2, 3.8), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, thinking in zip(axes[0], modes):
        sub = values[values.thinking == thinking].set_index(["n", "rank"]).share
        grouped_bars(ax, {n: [sub.get((n, k), 0.0) for k in ranks] for n in ns}, ns)
        bar_panel(ax, cfg, thinking, [str(k) for k in ranks])
        ax.set_xlabel("solution rank within n (1 = the n's most frequent solution)")
    axes[0][0].set_ylabel("share of replies")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right upper")
    fig.suptitle(f"{cfg['model'].split('/')[-1]}, one board per reply: how often each solution comes up "
                 f"({cfg['samples']} samples per n, T = {cfg['temperature']:g})", x=0.01, ha="left")
    fig.supxlabel("bar = share of all replies that gave that solution; ranks are per n, so rank 1 is a different board "
                  "for each n; an n's bars add up to its solve rate; no bars = no solution found", fontsize=8,
                  color=INK_2)
    return save(fig, values, os.path.join(out_dir, "single_dist.png"))


def onepass_values(replies: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Long table (thinking, n, i, metric, value) of what onepass.png plots; replies with no solve rate dropped."""
    r = replies.assign(thinking=replies.thinking.astype(bool))
    r["token_share"] = r.n_tokens / [token_budget(cfg, th) for th in r.thinking]
    long = r.melt(id_vars=["thinking", "n", "i"], value_vars=[col for _, col in ONEPASS_METRICS],
                  var_name="metric", value_name="value")
    long["metric"] = long.metric.map({col: label for label, col in ONEPASS_METRICS})
    return long.dropna(subset=["value"]).reset_index(drop=True)


def box_stats(values: pd.DataFrame, keys: list) -> pd.DataFrame:
    """The table view of a boxplot: count, mean and five-number summary per box (whiskers at 1.5 IQR)."""
    def stats(v):
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        lo = v[v >= q1 - 1.5 * (q3 - q1)].min()
        hi = v[v <= q3 + 1.5 * (q3 - q1)].max()
        return pd.Series({"count": len(v), "mean": v.mean(), "whisker_low": lo, "q1": q1, "median": med, "q3": q3,
                          "whisker_high": hi, "outliers": int(((v < lo) | (v > hi)).sum())})
    return values.groupby(keys, sort=False).value.apply(stats).unstack().reset_index()


def plot_onepass(onepass_dir: str, out_dir: str) -> str:
    with open(os.path.join(onepass_dir, "config.json")) as f:
        cfg = json.load(f)
    replies = pd.read_parquet(os.path.join(onepass_dir, "replies.parquet"),
                              columns=["thinking", "n", "i", "n_tokens", "coverage", "precision"])
    values = onepass_values(replies, cfg)
    ns = sorted(values.n.unique())
    modes = sorted(values.thinking.unique())
    labels = [label for label, _ in ONEPASS_METRICS]
    slot = 0.8 / len(labels)

    fig, axes = plt.subplots(1, len(modes), figsize=(0.95 * len(ns) * len(modes) + 1.6, 3.8), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, thinking in zip(axes[0], modes):
        sub = values[values.thinking == thinking]
        for j, (label, color) in enumerate(zip(labels, CATEGORICAL)):
            data = [sub[(sub.n == n) & (sub.metric == label)].value.to_numpy() for n in ns]
            pos = np.arange(len(ns)) - 0.4 + slot * (j + 0.5)
            ax.boxplot(data, positions=pos, widths=0.75 * slot, patch_artist=True, whis=1.5, manage_ticks=False,
                       boxprops={"facecolor": matplotlib.colors.to_rgba(color, 0.18), "edgecolor": color,
                                 "linewidth": 1.0},
                       medianprops={"color": color, "linewidth": 2.0, "solid_capstyle": "butt"},
                       whiskerprops={"color": color, "linewidth": 1.0}, capprops={"color": color, "linewidth": 1.0},
                       flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": color,
                                   "markeredgewidth": 0, "alpha": 0.5})
            ax.plot([], [], color=color, linewidth=6, alpha=0.6, label=label)  # legend swatch
        ax.set_xticks(range(len(ns)), [str(n) for n in ns])
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.55, len(ns) - 0.45)
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks(np.linspace(0, 1, 5))
        ax.set_xlabel("board size n")
        ax.set_title(f"Thinking {'on' if thinking else 'off'} ({budget_text(cfg, thinking)})")
    axes[0][0].set_ylabel("proportion")
    handles, legend_labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside right upper")
    fig.suptitle(f"{cfg['model'].split('/')[-1]}, all solutions in one reply: {cfg['samples']} replies per n, "
                 f"T = {cfg['temperature']:g}", x=0.01, ha="left")
    fig.supxlabel("coverage = distinct solutions in the reply / all solutions, solve rate = share of the reply's "
                  "distinct boards that are solutions, tokens = reply length / max tokens. Box: quartiles and median; "
                  "whiskers: 1.5 IQR; dots: outliers", fontsize=8, color=INK_2)
    return save(fig, box_stats(values, ["thinking", "n", "metric"]), os.path.join(out_dir, "onepass.png"))


def onepass_dist_values(replies: pd.DataFrame) -> pd.DataFrame:
    """rank_solutions for check_onepass replies: share = replies that list the solution (each reply counts a board
    once). `correct` holds a reply's correct boards as ';'-joined board keys ("" = none)."""
    hits = replies.assign(board=replies.correct.str.split(";")).explode("board")
    hits = hits[hits.board.notna() & (hits.board != "")].drop_duplicates(["thinking", "n", "i", "board"])
    return rank_solutions(hits[["thinking", "n", "board"]], replies.groupby(["thinking", "n"]).size())


def plot_onepass_dist(onepass_dir: str, out_dir: str) -> str:
    with open(os.path.join(onepass_dir, "config.json")) as f:
        cfg = json.load(f)
    replies = pd.read_parquet(os.path.join(onepass_dir, "replies.parquet"),
                              columns=["thinking", "n", "i", "correct", "n_correct"])
    replies["thinking"] = replies.thinking.astype(bool)
    values = onepass_dist_values(replies)
    found = values.groupby(["thinking", "n"]).size()
    per_reply = replies.groupby(["thinking", "n"]).n_correct.mean()
    ns = sorted(replies.n.unique())
    modes = sorted(replies.thinking.unique())

    fig, axes = plt.subplots(len(ns), len(modes), figsize=(6.2 * len(modes), 1.75 * len(ns) + 1.0), sharey=True,
                             squeeze=False, layout="constrained")
    for row, n in zip(axes, ns):
        n_solutions = len(all_solutions(n))
        span = max([10] + [int(found.get((th, n), 0)) for th in modes])   # both modes of an n share the x range
        for ax, thinking in zip(row, modes):
            sub = values[(values.thinking == thinking) & (values.n == n)]
            ax.bar(sub["rank"], sub.share, width=0.8, color=n_color(n), linewidth=0)
            ax.set_xlim(0.4, span + 0.6)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.tick_params(axis="x", length=0)
            ax.grid(axis="x", visible=False)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.5, 1])
            ax.set_title(f"n = {n}, thinking {'on' if thinking else 'off'}: {len(sub)} of {n_solutions} solutions "
                         f"found, {per_reply[(thinking, n)]:.1f} per reply", fontsize=9)
        row[0].set_ylabel("share of replies")
    for ax in axes[-1]:
        ax.set_xlabel("solutions some reply listed, most often first")
    fig.suptitle(f"{cfg['model'].split('/')[-1]}, all solutions in one reply: how many replies list each solution "
                 f"({cfg['samples']} replies per n, T = {cfg['temperature']:g})", x=0.01, ha="left")
    fig.supxlabel("bar = share of replies that list that solution (1 = every reply); solutions no reply listed are not "
                  "drawn (the titles count them); the boards behind the bars are in onepass_dist.csv", fontsize=8,
                  color=INK_2)
    return save(fig, values, os.path.join(out_dir, "onepass_dist.png"))


def multi_turn_values(replies: pd.DataFrame) -> pd.DataFrame:
    """Per (thinking, n, turn): trajectories and the min / mean / max solutions found so far (n_found, cumulative),
    as counts and as shares of all solutions. Turns count from 1 (the first prompt, which lists nothing)."""
    v = (replies.groupby(["thinking", "n", "turn"]).n_found
         .agg(trajectories="size", min_found="min", mean_found="mean", max_found="max").reset_index())
    v["turn"] += 1
    totals = {n: len(all_solutions(n)) for n in v.n.unique()}
    v["total_solutions"] = v.n.map(totals)
    for stat in ("min", "mean", "max"):
        v[f"{stat}_share"] = v[f"{stat}_found"] / v.total_solutions
    return v


def plot_multi_turn_onepass(multi_turn_dir: str, out_dir: str) -> str:
    with open(os.path.join(multi_turn_dir, "config.json")) as f:
        cfg = json.load(f)
    replies = pd.read_parquet(os.path.join(multi_turn_dir, "replies.parquet"),
                              columns=["thinking", "n", "i", "turn", "n_found"])
    replies["thinking"] = replies.thinking.astype(bool)
    values = multi_turn_values(replies)
    ns = sorted(values.n.unique())
    modes = sorted(values.thinking.unique())
    turns = sorted(values.turn.unique())

    fig, axes = plt.subplots(len(ns), len(modes), figsize=(6.2 * len(modes), 1.75 * len(ns) + 1.0), sharex=True,
                             sharey=True, squeeze=False, layout="constrained")
    for row, n in zip(axes, ns):
        color = n_color(n)
        for ax, thinking in zip(row, modes):
            sub = values[(values.thinking == thinking) & (values.n == n)].sort_values("turn")
            ax.fill_between(sub.turn, sub.min_share, sub.max_share, color=color, alpha=0.15, linewidth=0)
            for edge in ("min_share", "max_share"):
                ax.plot(sub.turn, sub[edge], color=color, linewidth=0.8, alpha=0.7)
            ax.plot(sub.turn, sub.mean_share, color=color, linewidth=2.0, marker="o", markersize=3.5)
            last = sub.iloc[-1]
            ax.set_title(f"n = {n}, thinking {'on' if thinking else 'off'}: after {int(last.turn)} turns "
                         f"{last.mean_found:.1f} of {int(last.total_solutions)} found (min {int(last.min_found)}, "
                         f"max {int(last.max_found)})", fontsize=9)
            ax.set_xticks(turns)
            ax.set_xlim(turns[0] - 0.3, turns[-1] + 0.3)
            ax.tick_params(axis="x", length=0)
            ax.grid(axis="x", visible=False)
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks([0, 0.5, 1])
        row[0].set_ylabel("found / all")
    for ax in axes[-1]:
        ax.set_xlabel("turn")
    handles = [Line2D([], [], color=INK_2, linewidth=2.0, marker="o", markersize=3.5),
               Patch(facecolor=matplotlib.colors.to_rgba(INK_2, 0.15), edgecolor=INK_2, linewidth=0.8)]
    fig.legend(handles, ["mean over trajectories", "min to max"], loc="outside right upper")
    fig.suptitle(f"{cfg['model'].split('/')[-1]}, multi-turn one pass: solutions a trajectory has found by each turn "
                 f"({cfg['samples']} trajectories per n, T = {cfg['temperature']:g})", x=0.01, ha="left")
    fig.supxlabel("y = solutions found so far / all solutions of that n (each turn's prompt lists the trajectory's "
                  "solutions so far); counts per turn are in multi_turn_onepass.csv", fontsize=8, color=INK_2)
    return save(fig, values, os.path.join(out_dir, "multi_turn_onepass.png"))


# name -> (the argument naming its input folder, plot function)
PLOTS = {"single": ("strength", plot_single), "single_dist": ("strength", plot_single_dist),
         "onepass": ("onepass", plot_onepass), "onepass_dist": ("onepass", plot_onepass_dist),
         "multi_turn_onepass": ("multi_turn", plot_multi_turn_onepass)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strength", default=DEFAULT_STRENGTH, help="a check_strength.py result folder")
    ap.add_argument("--onepass", default=DEFAULT_ONEPASS, help="a check_onepass.py result folder")
    ap.add_argument("--multi_turn", default=DEFAULT_MULTI_TURN, help="a multi_turn_onepass.py result folder")
    ap.add_argument("--plots", nargs="+", choices=list(PLOTS), default=list(PLOTS), help="which figures to make")
    ap.add_argument("--out", default=os.path.join(RESULTS, "plots", "baseline"))
    args = ap.parse_args(argv)
    style()
    os.makedirs(args.out, exist_ok=True)
    for name in args.plots:
        arg, plot = PLOTS[name]
        plot(getattr(args, arg), args.out)


if __name__ == "__main__":
    main()
