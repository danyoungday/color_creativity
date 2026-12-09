"""Accessibility: how often each color comes up under exploration, and how e reshapes that distribution.

    python analysis/accessibility.py --sim /data/danyoungday/results/color_creativity/sims/qwen3-8b_T1.0_uniform

Sosa & Gero: "accessibility ... is given by the mean frequency of solutions found in exploration over repeated
cases", summarized by r = d_b / d_t (bottom-decile over top-decile mean accessibility; 1 = uniform, → 0 = a few
gems in a haystack). Writes to <sim>/figures/:
  accessibility_by_color.csv     per color: simulated exploration frequency (e = 1, largest budget) and the exact
                                 root probability from the table it converges to
  discovery_probability.csv      per color and condition: share of seeds that found it within the budget
  accessibility_distribution.csv r and Gini per condition, on call frequency and on discovery probability
  rank_frequency.png             rank-frequency of exploration accessibility (simulated vs exact)
  r_vs_e.png                     r against e per budget
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import describe, out_dir, parser, root_accessibility, subtitle

from color_creativity.metrics import Sim, call_frequency, decile_ratio, discovery_probability, gini
from color_creativity.plots import CATEGORICAL, budget_label, e_axis, legend_outside, line_with_band, ordinal, save, style


def main(argv=None):
    args = parser(__doc__).parse_args(argv)
    style()
    sim = Sim(args.sim)
    out = out_dir(sim, args.out)
    es, budgets, s = sim.e_values, sim.budgets, sim.config["n_seeds"]
    a0 = root_accessibility(sim)

    by_color = pd.DataFrame({"name": sim.names, "hex": sim.hexes, "root_prob_exact": a0})
    if 1.0 in es:
        bmax = max(budgets)
        freq = call_frequency(sim.edges[sim.index(1.0, bmax)], s, bmax)
        by_color["explore_freq_sim"] = freq
    by_color.sort_values("root_prob_exact", ascending=False).to_csv(
        os.path.join(out, "accessibility_by_color.csv"), index=False)

    disc_rows, dist_rows = [], []
    for c in sim.conditions:
        i, e, b = c["index"], c["e"], c["budget"]
        p_found = discovery_probability(sim["disc_step"][i])
        freq_c = call_frequency(sim.edges[i], s, b)
        disc_rows += [{"name": n, "e": e, "budget": b, "p_found": float(p)} for n, p in zip(sim.names, p_found) if p > 0]
        dist_rows.append({"e": e, "budget": b, "r_call_freq": decile_ratio(freq_c), "r_discovery": decile_ratio(p_found),
                          "gini_call_freq": gini(freq_c), "gini_discovery": gini(p_found),
                          "colors_found_in_any_run": int((p_found > 0).sum())})
    pd.DataFrame(disc_rows).to_csv(os.path.join(out, "discovery_probability.csv"), index=False)
    dist = pd.DataFrame(dist_rows).sort_values(["budget", "e"])
    dist.to_csv(os.path.join(out, "accessibility_distribution.csv"), index=False)
    print(f"  wrote accessibility tables to {out}")

    # --- rank-frequency: simulated exploration vs exact root probabilities ---
    fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
    exact = np.sort(a0)[::-1]
    ax.plot(np.arange(1, len(exact) + 1), exact, color=CATEGORICAL[0], label="exact (table)")
    if "explore_freq_sim" in by_color:
        sim_f = np.sort(by_color.explore_freq_sim.values)[::-1]
        sim_f = sim_f[sim_f > 0]
        ax.plot(np.arange(1, len(sim_f) + 1), sim_f, linestyle="none", marker="o", markersize=3.5,
                color=CATEGORICAL[1], markeredgewidth=0, label=f"simulated (e = 1, B = {max(budgets):,} × {s:,})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("rank")
    ax.set_ylabel("P(reply to 'Name a color.')")
    ax.set_title("Accessibility under exploration", pad=16)
    subtitle(ax, f"{describe(sim)} · xkcd names get {a0.sum():.1%} of root replies")
    ax.legend(loc="lower left")
    save(fig, os.path.join(out, "rank_frequency.png"))

    # --- r vs e per budget ---
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), squeeze=False, layout="constrained")
    colors = ordinal(len(budgets))
    for ax, col_name, title in zip(axes[0], ["r_call_freq", "r_discovery"],
                                   ["r on call frequency", "r on discovery probability"]):
        for col, b in zip(colors, budgets):
            d = dist[dist.budget == b]
            line_with_band(ax, np.arange(len(es)), d[col_name].values, d[col_name].values, d[col_name].values, col,
                           label=budget_label(b))
        e_axis(ax, es)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=9)
    axes[0][0].set_ylabel("r = d_b / d_t  (1 = uniform)")
    legend_outside(fig, axes[0][1])
    fig.suptitle("Accessibility distribution by exploration share", x=0.01, ha="left")
    save(fig, os.path.join(out, "r_vs_e.png"))
    print(f"  r at e = 1 on exact root probabilities over all {len(a0)} names: {decile_ratio(a0):.2e}")


if __name__ == "__main__":
    main()
