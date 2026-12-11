"""Accessibility and fertility across sampling temperatures, from several simulations of one table.

    python analysis/temperature.py --sims /data/danyoungday/results/color_creativity/sims/qwen3-8b_T*_uniform

Each --sims directory is one temperature (same table, e × B grid, seeds and parent policy). Writes to --out (default
<output_directory>/sims/compare_T_<policy>/):
  accessibility_by_T.csv            per color and T: exact exploration accessibility A_T(c) = P_T(root reply = c),
                                    its rank, exact fertility, most likely child and copy probability
  accessibility_rank_by_T.png       rank-frequency of A_T for five temperatures
  accessibility_distribution_by_T.csv  per T, e and B, over every call of the runs (exploration and exploitation):
                                    colors generated in any run, effective number of colors exp(H) of the call
                                    frequency, Gini over all names, Sosa & Gero's r = d_b / d_t on call frequency and
                                    on discovery probability, mean fluency
  accessibility_distribution_B<B>.png  T × e heatmaps of the first two, for each budget in --budgets (r stays in the
                                    CSV: it compares only colors generated at least once, so a run that only ever says
                                    blue/green/red scores as "even")
  fertility_by_T.png                exact fertility against own accessibility, four temperatures
Fertility here is exact, from the table: the mean -log10 A_T(child) under P_T(child | parent), leaving out replies
that copy the parent and off-list replies (higher = rarer children). A color whose replies are mostly off-list has
few children to average over, so the figure and rankings keep only parents with at least MIN_VALID of their replies
on the list (the CSV keeps all, with `valid_children_mass`). analysis/connectivity.py measures fertility instead on
the children actually discovered in runs.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb  # noqa: E402

from color_creativity.metrics import Sim, decile_ratio, gini  # noqa: E402
from color_creativity.plots import (INK, INK_2, MUTED, RING, SEQUENTIAL, SURFACE, budget_label, e_axis,  # noqa: E402
                                    ordinal, save, style)

RANK_TEMPS = (0.5, 0.7, 1.0, 1.5, 2.0)
FERTILITY_TEMPS = (0.7, 1.0, 1.5, 2.0)
MIN_VALID = 0.5  # share of a parent's replies that are listed, non-copy colors, for its fertility to count


def exact_fertility(p: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Mean -log10 A(child) under P(child | parent) for every parent, copies and off-list mass excluded. p [K+1, K]."""
    q = p[1:].copy()
    np.fill_diagonal(q, 0.0)
    s = q.sum(axis=1)
    return (q @ -np.log10(np.maximum(a, 1e-300))) / np.where(s > 0, s, np.nan)


def effective_number(freq: np.ndarray) -> float:
    q = freq[freq > 0] / freq.sum()
    return float(np.exp(-(q * np.log(q)).sum())) if q.size else float("nan")


def load_sims(dirs):
    sims = sorted((Sim(d) for d in dirs), key=lambda s: s.config["temperature"])
    ref = sims[0]
    for s in sims[1:]:
        for key in ("table_dir", "selection_policy", "n_seeds", "seed_offset"):
            if s.config[key] != ref.config[key]:
                raise ValueError(f"{s.dir} and {ref.dir} differ in {key}")
        if s.e_values != ref.e_values or s.budgets != ref.budgets:
            raise ValueError(f"{s.dir} and {ref.dir} have different e or budget grids")
    temps = [s.config["temperature"] for s in sims]
    if len(set(temps)) != len(temps):
        raise ValueError(f"two simulations share a temperature: {temps}")
    return sims, temps


def heatmap(ax, values, temps, es, title, norm, cmap, mark_max=True):
    im = ax.imshow(values, origin="lower", aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    e_axis(ax, es)
    ax.set_yticks(range(len(temps)))
    ax.set_yticklabels([f"{t:g}" for t in temps])
    ax.grid(False)
    ax.set_title(title, fontsize=9)
    if mark_max:  # each temperature's best e: a ring, no number (values are in the CSV)
        for i, row in enumerate(values):
            if np.isfinite(row).any():
                j = int(np.nanargmax(row))
                lum = np.dot(to_rgb(cmap(norm(row[j]))), [0.299, 0.587, 0.114])
                ax.plot(j, i, marker="o", markersize=7, markerfacecolor="none", markeredgewidth=1.4,
                        markeredgecolor=INK if lum > 0.55 else SURFACE)
    return im


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sims", nargs="+", required=True, help="simulation directories, one per temperature")
    ap.add_argument("--out", default=None)
    ap.add_argument("--budgets", type=int, nargs="+", default=[10000, 100000], help="budgets to draw heatmaps for")
    args = ap.parse_args(argv)
    style()
    sims, temps = load_sims(args.sims)
    ref = sims[0]
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(ref.dir)),
                                   f"compare_T_{ref.config['selection_policy']}")
    os.makedirs(out, exist_ok=True)
    table, names, hexes, k = ref.table, ref.names, ref.hexes, len(ref.names)
    es, n_seeds = ref.e_values, ref.config["n_seeds"]
    model = (ref.config.get("table_meta") or {}).get("model_name") or "model"

    # --- exact, per color and T ---
    probs = {t: table.probs(t)[0] for t in temps}
    acc = {t: probs[t][0] for t in temps}
    fert = {t: exact_fertility(probs[t], acc[t]) for t in temps}
    counts = {t: (probs[t][1:].sum(axis=1) - np.diag(probs[t][1:])) >= MIN_VALID for t in temps}  # fertility counts
    rows = []
    for t in temps:
        p, a = probs[t], acc[t]
        child = p[1:].copy()
        np.fill_diagonal(child, 0.0)
        top = child.argmax(axis=1)
        rank = np.empty(k, int)
        rank[np.argsort(-a, kind="stable")] = np.arange(1, k + 1)
        rows.append(pd.DataFrame({
            "T": t, "name": names, "hex": hexes, "root_prob": a, "log10_root_prob": np.log10(np.maximum(a, 1e-300)),
            "rank": rank, "fertility_exact": fert[t], "top_child": [names[i] for i in top],
            "p_top_child": child[np.arange(k), top], "p_copy": p[np.arange(1, k + 1), np.arange(k)],
            "valid_mass": p[1:].sum(axis=1), "valid_children_mass": child.sum(axis=1)}))
    by_color = pd.concat(rows, ignore_index=True)
    by_color.to_csv(os.path.join(out, "accessibility_by_T.csv"), index=False)

    # --- rank-frequency of exploration accessibility ---
    shown = [t for t in RANK_TEMPS if t in temps] or temps[:: max(1, len(temps) // 5)][:5]
    fig, ax = plt.subplots(figsize=(6.8, 4.2), layout="constrained")
    observable = 1.0 / (n_seeds * max(ref.budgets))
    ax.axhline(observable, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1,
               label=f"1 / ({n_seeds:,} runs × {max(ref.budgets):,} calls)")
    x = np.arange(1, k + 1)
    for col, t in zip(ordinal(len(shown)), shown):
        y = np.sort(acc[t])[::-1]
        ax.plot(x, y, color=col, label=f"T = {t:g}")
        ax.annotate(f"T = {t:g}", (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7.5,
                    color=INK_2, va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.9, k * 2.2)
    ax.set_xlabel("rank of color")
    ax.set_ylabel("A_T(c) = P(reply to 'Name a color.' is c)")
    ax.set_title("Exploration accessibility of the 949 xkcd colors by temperature", pad=16)
    ax.text(0, 1.02, f"{model} · exact, from the table · dashed: least probability a full exploration run "
            "would see once", transform=ax.transAxes, fontsize=7.5, color=INK_2, va="bottom")
    ax.legend(loc="lower left")
    save(fig, os.path.join(out, "accessibility_rank_by_T.png"))

    # --- whole-run accessibility distribution per (T, e, B) ---
    dist = []
    for s, t in zip(sims, temps):
        edges, disc = s.edges, s["disc_step"]
        for c in s.conditions:
            i, b = c["index"], c["budget"]
            freq = edges[i].sum(axis=0) / float(n_seeds * b)
            found = disc[i] >= 0
            p_found = found.mean(axis=0)
            dist.append({"T": t, "e": c["e"], "budget": b, "colors_generated_any_run": int((freq > 0).sum()),
                         "effective_colors": effective_number(freq), "gini_call_freq": gini(freq),
                         "r_call_freq": decile_ratio(freq), "r_discovery": decile_ratio(p_found),
                         "mean_fluency": float(found.sum(axis=1).mean()), "valid_share": float(freq.sum())})
        s._edges = None  # free ~300 MB per simulation
    dist = pd.DataFrame(dist).sort_values(["budget", "T", "e"])
    dist.to_csv(os.path.join(out, "accessibility_distribution_by_T.csv"), index=False)

    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL)
    for b in [b for b in args.budgets if b in ref.budgets]:
        d = dist[dist.budget == b]
        grid = {col: d.pivot(index="T", columns="e", values=col).loc[temps, es].to_numpy(dtype=float)
                for col in ("colors_generated_any_run", "effective_colors")}
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.3), layout="constrained")
        panels = [("colors_generated_any_run", f"colors generated in any of {n_seeds:,} runs (of {k})",
                   LogNorm(1, k)),
                  ("effective_colors", "effective number of colors, exp(entropy of call frequency)",
                   LogNorm(1, max(2.0, np.nanmax(grid["effective_colors"]))))]
        for ax, (col, title, norm) in zip(axes, panels):
            im = heatmap(ax, grid[col], temps, es, title, norm, cmap)
            cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
            cb.outline.set_visible(False)
            cb.ax.tick_params(labelsize=7)
        axes[0].set_ylabel("temperature T")
        fig.suptitle(f"How evenly colors come up over a whole run, by T and e · {budget_label(b)}", x=0.01, ha="left")
        fig.text(0.01, -0.02, f"{model} · {ref.config['selection_policy']} parents · frequency of each color over "
                 "every call (exploration + exploitation), pooled over runs · ring: each T's largest value",
                 fontsize=7.5, color=INK_2)
        save(fig, os.path.join(out, f"accessibility_distribution_B{b}.png"))

    # --- exact fertility against own accessibility ---
    ft = [t for t in FERTILITY_TEMPS if t in temps] or temps[-4:]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.6), layout="constrained", squeeze=False)
    labels = []
    for ax, t in zip(axes.flat, ft):
        a, f = np.log10(np.maximum(acc[t], 1e-300)), fert[t]
        ok = np.isfinite(f) & counts[t]
        ax.scatter(a[ok], f[ok], s=13, c=[hexes[i] for i in np.flatnonzero(ok)], edgecolors=[RING],
                   linewidths=0.4)
        common = ok & (acc[t] >= np.quantile(acc[t], 0.9))
        labels.append((ax, [(names[i], a[i], f[i]) for i in np.flatnonzero(common)[np.argsort(-f[common])][:3]]))
        ax.set_title(f"T = {t:g}  ·  {k - int(ok.sum())} colors with < {MIN_VALID:.0%} listed replies left out",
                     fontsize=9)
        ax.set_xlabel("own accessibility, log10 A_T(color)")
        ax.set_ylabel("fertility, mean -log10 A_T(child)")
    for ax in list(axes.flat)[len(ft):]:
        ax.set_visible(False)
    fig.canvas.draw()  # final layout: labels go in one column right of their points, stacked, with leader lines
    for ax, items in labels:
        pts = [(name, *ax.transData.transform((x, y)), x, y) for name, x, y in items]
        if not pts:
            continue
        col_x = max(p[1] for p in pts) + 14
        prev = None
        for name, px, py, x, y in sorted(pts, key=lambda p: -p[2]):
            ly = py if prev is None else min(py, prev - 11)
            prev = ly
            ax.annotate(name, (x, y), xytext=((col_x - px) * 72 / fig.dpi, (ly - py) * 72 / fig.dpi),
                        textcoords="offset points", fontsize=7, color=INK_2, va="center",
                        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.5, shrinkA=0, shrinkB=3))
    fig.suptitle("Fertility: how accessible a color's children are, by temperature", x=0.01, ha="left")
    fig.text(0.01, -0.015, f"{model} · exact, from the table: children weighted by P_T(child | parent), copies and "
             "off-list replies left out · higher = rarer children · labels: most fertile of the 10% most accessible "
             "colors · axes differ per panel", fontsize=7.5, color=INK_2)
    save(fig, os.path.join(out, "fertility_by_T.png"))

    # --- console summary ---
    print(f"  {len(temps)} temperatures: {temps}")
    for t in temps:
        a = acc[t]
        top3 = ", ".join(f"{names[i]} {a[i]:.3g}" for i in np.argsort(-a)[:3])
        f = np.where(counts[t], fert[t], np.nan)
        best = np.argsort(-np.nan_to_num(f, nan=-1))[:3]
        print(f"  T={t:g}: top root {top3}; colors with A > 1e-8: {(a > 1e-8).sum()}; median log10 A "
              f"{np.median(np.log10(a)):.1f}; fertility median {np.nanmedian(f):.1f}, most fertile "
              + ", ".join(f"{names[i]} ({f[i]:.1f})" for i in best))


if __name__ == "__main__":
    main()
