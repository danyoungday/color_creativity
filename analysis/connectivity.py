"""Connectivity, fertility and "bad ideas".

    python analysis/connectivity.py --sim /data/danyoungday/results/color_creativity/sims/qwen3-8b_T1.0_uniform \
        [--e 0.25 --budget 10000]

Sosa & Gero: connectivity traces how concepts lead to new solutions during exploitation (with "connectivity
variance": solutions that lead to many solutions vs dead ends); the fertility of an idea is the accessibility of
the ideas it leads to (common → rare is "the holy grail of ideation"); bad ideas are low-value ideas that lead to
uncommon ones via a small variation. Accessibility here is A(c) = exact P(root reply = c) at the simulation's
temperature, the limit of the simulated exploration frequency (rare colors are often never seen by exploration).
Writes to <sim>/figures/:
  connectivity_by_color.csv      per color (chosen condition): expansions, discoveries, yield, dead-end rate,
                                 fertility (mean -log10 A of its discovered children)
  connectivity_by_condition.csv  per condition: coefficient of variation of discovery out-degree, dead-end share
  connectivity_cv_vs_e.png       connectivity variance against e per budget
  fertility_quadrants.png        own accessibility vs fertility, nodes in their own color
  holy_grail_edges.csv           observed common → rare edges ranked by steps saved:
                                 1/A(child) - (1/A(parent) + 1/P(child | parent))
  bad_ideas.csv                  commonplace parents (top-decile A) with rare, close children
                                 (CIEDE2000 <= 10 or one changed word)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import closest, default_budget, describe, out_dir, parser, root_accessibility, subtitle

from color_creativity.metrics import Sim, discovery_outdegree, word_edit_distance
from color_creativity.plots import AXIS, INK_2, MUTED, RING, budget_label, e_axis, line_with_band, ordinal, save, style
from color_creativity.xkcd import delta_e2000, hex_to_rgb, srgb_to_lab

MIN_EXPANSIONS_DEAD_END = 5


def per_run_connectivity(n_exp, disc_parent, k):
    outdeg = discovery_outdegree(disc_parent, k)
    expansions = n_exp[:, 1:]
    cv, dead = [], []
    for s in range(outdeg.shape[0]):
        used = expansions[s] > 0
        x = outdeg[s][used]
        cv.append(x.std() / x.mean() if used.any() and x.mean() > 0 else np.nan)
        tried = expansions[s] >= MIN_EXPANSIONS_DEAD_END
        dead.append(((outdeg[s] == 0) & tried).sum() / tried.sum() if tried.any() else np.nan)
    return outdeg, expansions, np.array(cv), np.array(dead)


def main(argv=None):
    ap = parser(__doc__)
    ap.add_argument("--e", type=float, default=0.25)
    ap.add_argument("--budget", type=int, default=None)
    args = ap.parse_args(argv)
    style()
    sim = Sim(args.sim)
    out = out_dir(sim, args.out)
    k, es, budgets = len(sim.names), sim.e_values, sim.budgets
    # Only guards exact zeros: root probabilities reach 1e-54 at T = 0.5 (median ~1e-16 at T = 1), so any larger
    # floor would give every rare child the same surprisal and flatten fertility.
    a0 = np.maximum(root_accessibility(sim), 1e-300)
    lab = srgb_to_lab(hex_to_rgb(sim.hexes))

    # --- connectivity variance for every condition ---
    rows = []
    for c in sim.conditions:
        _, _, cv, dead = per_run_connectivity(sim["n_exp"][c["index"]], sim["disc_parent"][c["index"]], k)
        rows.append({"e": c["e"], "budget": c["budget"], "outdegree_cv_mean": np.nanmean(cv) if np.isfinite(cv).any()
                     else np.nan, "dead_end_share_mean": np.nanmean(dead) if np.isfinite(dead).any() else np.nan})
    cond = pd.DataFrame(rows).sort_values(["budget", "e"])
    cond.to_csv(os.path.join(out, "connectivity_by_condition.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7.0, 3.8), layout="constrained")
    for col, b in zip(ordinal(len(budgets)), budgets):
        d = cond[cond.budget == b]
        y = d.outdegree_cv_mean.values
        line_with_band(ax, np.arange(len(es)), y, y, y, col, label=budget_label(b))
    e_axis(ax, es)
    ax.set_ylabel("CV of discoveries per expanded color")
    ax.set_title("Connectivity variance", pad=16)
    subtitle(ax, "high: a few colors lead to many new ones while the rest are dead ends")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside right upper")
    save(fig, os.path.join(out, "connectivity_cv_vs_e.png"))

    # --- per-color stats for one condition ---
    e = closest(es, args.e)
    b = args.budget or default_budget(sim)
    ci = sim.index(e, b)
    ds, dp = sim["disc_step"][ci], sim["disc_parent"][ci]
    outdeg, expansions, _, _ = per_run_connectivity(sim["n_exp"][ci], dp, k)
    tried = expansions >= MIN_EXPANSIONS_DEAD_END
    found_mask = ds >= 0
    parents = dp[found_mask].astype(np.int64)        # rows (0 = root)
    children = np.nonzero(found_mask)[1]
    surprisal = -np.log10(a0[children])
    n_child = np.bincount(parents, minlength=k + 1)[1:]
    fert = np.bincount(parents, weights=surprisal, minlength=k + 1)[1:] / np.maximum(n_child, 1)
    t1, t2 = np.quantile(a0, [1 / 3, 2 / 3])
    rare_child = np.bincount(parents, weights=(a0[children] <= t1).astype(float), minlength=k + 1)[1:]
    per_color = pd.DataFrame({
        "name": sim.names, "hex": sim.hexes, "root_prob": a0,
        "expansions": expansions.sum(axis=0), "discoveries": outdeg.sum(axis=0),
        "yield": outdeg.sum(axis=0) / np.maximum(expansions.sum(axis=0), 1),
        "dead_end_rate": ((outdeg == 0) & tried).sum(axis=0) / np.maximum(tried.sum(axis=0), 1),
        "seeds_tried": tried.sum(axis=0), "children_pooled": n_child,
        "fertility_mean_child_surprisal": np.where(n_child > 0, fert, np.nan),
        "share_children_rare": np.where(n_child > 0, rare_child / np.maximum(n_child, 1), np.nan),
    })
    per_color.sort_values("discoveries", ascending=False).to_csv(os.path.join(out, "connectivity_by_color.csv"),
                                                                 index=False)

    # --- fertility quadrants ---
    keep = n_child >= 3
    fig, ax = plt.subplots(figsize=(6.8, 5.2), layout="constrained")
    x, y = np.log10(a0[keep]), fert[keep]
    size = 10 + 50 * np.log10(1 + expansions.sum(axis=0)[keep]) / max(np.log10(1 + expansions.sum(axis=0).max()), 1)
    ax.scatter(x, y, s=size, c=[sim.hexes[i] for i in np.flatnonzero(keep)], edgecolors=[RING], linewidths=0.5)
    if keep.any():
        mx, my = np.median(x), np.median(y)
        pad = 0.15 * max(y.max() - y.min(), 1e-6)
        ax.set_ylim(y.min() - pad, y.max() + pad)  # room for the quadrant names in the corners
        ax.axvline(mx, color=AXIS, linewidth=0.8, zorder=0)
        ax.axhline(my, color=AXIS, linewidth=0.8, zorder=0)
        for (tx, ty, ha, va, text) in [(0.99, 0.99, "right", "top", "common → rare (holy grail)"),
                                       (0.01, 0.99, "left", "top", "rare → rare"),
                                       (0.99, 0.01, "right", "bottom", "common → common"),
                                       (0.01, 0.01, "left", "bottom", "rare → common")]:
            ax.text(tx, ty, text, transform=ax.transAxes, ha=ha, va=va, fontsize=7.5, color=MUTED)
        idx = np.flatnonzero(keep)
        hi_x, lo_x = idx[x >= mx], idx[x < mx]
        label = list(hi_x[np.argsort(-fert[hi_x])[:3]]) + list(lo_x[np.argsort(-fert[lo_x])[:3]])
        for i in label:
            ax.annotate(sim.names[i], (np.log10(a0[i]), fert[i]), xytext=(4, 3), textcoords="offset points",
                        fontsize=7, color=INK_2)
    ax.set_xlabel("own accessibility, log10 P(root reply = color)")
    ax.set_ylabel("fertility: mean -log10 accessibility of its new children")
    ax.set_title("Which colors lead to rare colors", pad=16)
    subtitle(ax, f"{describe(sim)} · e = {e:g}, {budget_label(b)} · colors with ≥ 3 discoveries pooled over seeds")
    save(fig, os.path.join(out, "fertility_quadrants.png"))

    # --- holy-grail edges and bad ideas (observed transitions, exact probabilities) ---
    p_t, _ = sim.table.probs(sim.config["temperature"])
    edges = sim.edges[ci]
    rows_, cols_ = np.nonzero(edges[1:] > 0)  # parent name index, child index (exploit transitions only)
    sel = (rows_ != cols_) & (a0[rows_] >= t2) & (a0[cols_] <= t1)
    hp, hc = rows_[sel], cols_[sel]
    trans = p_t[hp + 1, hc]
    steps_saved = 1 / a0[hc] - (1 / a0[hp] + 1 / np.maximum(trans, 1e-300))
    grail = pd.DataFrame({"parent": [sim.names[i] for i in hp], "child": [sim.names[i] for i in hc],
                          "count": edges[hp + 1, hc], "parent_root_prob": a0[hp], "child_root_prob": a0[hc],
                          "p_child_given_parent": trans, "steps_saved": steps_saved,
                          "delta_e2000": delta_e2000(lab[hp], lab[hc]),
                          "word_distance": [word_edit_distance(sim.names[i], sim.names[j]) for i, j in zip(hp, hc)]})
    grail = grail.sort_values("steps_saved", ascending=False)
    grail.head(500).to_csv(os.path.join(out, "holy_grail_edges.csv"), index=False)

    top_decile = a0 >= np.quantile(a0, 0.9)
    close = (grail.delta_e2000 <= 10) | (grail.word_distance <= 1)
    bad = grail[close & grail.parent.isin([sim.names[i] for i in np.flatnonzero(top_decile)])]
    summary = (bad.groupby("parent").agg(rare_close_children=("child", "nunique"), transitions=("count", "sum"),
                                          best_steps_saved=("steps_saved", "max"),
                                          examples=("child", lambda c: ", ".join(list(c)[:5])))
               .sort_values(["rare_close_children", "transitions"], ascending=False))
    summary.to_csv(os.path.join(out, "bad_ideas.csv"))
    print(f"  condition e = {e:g}, B = {b}: {int(keep.sum())} colors with ≥ 3 discoveries; "
          f"{len(grail)} observed common → rare edges")
    if len(summary):
        print("  commonplace parents with rare, close children:\n" + summary.head(10).to_string())


if __name__ == "__main__":
    main()
