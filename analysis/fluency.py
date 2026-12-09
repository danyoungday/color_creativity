"""Ideational fluency: distinct xkcd colors found within the budget, by exploration share e and budget B.

    python analysis/fluency.py --sim /data/danyoungday/results/color_creativity/sims/qwen3-8b_T1.0_uniform \
        [--compare /data/danyoungday/results/color_creativity/sims/<other> ...]

Writes to <sim>/figures/:
  fluency_by_condition.csv     mean F with 95% CI, concept-level F, ratio to e=1 (paired bootstrap CI), valid and
                               copy rates, fallback steps
  fluency_ratio_vs_e.png       F(e) / F(e=1) per budget: the paper's headline (25/75 gave >90% more ideas)
  fluency_vs_e_by_budget.png   absolute F(e) per budget, best e marked
  discovery_trajectories.png   colors found by step t within the phased runs (kink at the explore→exploit switch)
  best_e_vs_budget.png         which e maximizes fluency as the budget grows (paired bootstrap 10-90% range)
  closed_form_check.csv        simulated F at e=1 vs the exact Σ_c 1-(1-A(c))^B from the table
  fluency_by_sim.png/.csv      with --compare: F(e) for several simulations (e.g. temperatures)
"""
import os

import numpy as np
import pandas as pd
from _common import default_budget, describe, out_dir, parser, pick_es, root_accessibility, subtitle

from color_creativity.metrics import Sim, concept_fluency, concept_ids, fluency, mean_ci
from color_creativity.plots import (AXIS, CATEGORICAL, SERIES_1, budget_label, e_axis, legend_outside,
                                    line_with_band, mark_point, ordinal, save, style)


def bootstrap_ratio(f: np.ndarray, base: np.ndarray, rng, n: int = 1000):
    idx = rng.integers(0, len(f), size=(n, len(f)))
    r = f[idx].mean(axis=1) / np.maximum(base[idx].mean(axis=1), 1e-12)
    return np.percentile(r, [2.5, 97.5])


def main(argv=None):
    ap = parser(__doc__)
    ap.add_argument("--compare", nargs="*", default=[], help="more sim dirs to overlay (same e grid)")
    args = ap.parse_args(argv)
    style()
    sim = Sim(args.sim)
    out = out_dir(sim, args.out)
    es, budgets, s = sim.e_values, sim.budgets, sim.config["n_seeds"]
    cid, n_concepts = concept_ids(sim.names)
    rng = np.random.default_rng(0)

    fl = {(c["e"], c["budget"]): fluency(sim["disc_step"][c["index"]]) for c in sim.conditions}
    rows = []
    for c in sim.conditions:
        i, e, b = c["index"], c["e"], c["budget"]
        f = fl[(e, b)]
        m, lo, hi = mean_ci(f)
        exploit = np.maximum(b - sim["n_exp"][i][:, 0], 1)
        row = {"e": e, "budget": b, "n_explore": c["n_explore"], "fluency_mean": m, "fluency_lo": lo,
               "fluency_hi": hi, "fluency_sd": f.std(ddof=1),
               "concept_fluency_mean": concept_fluency(sim["disc_step"][i], cid, n_concepts).mean(),
               "valid_rate": float((1 - sim["n_off"][i] / b).mean()),
               "copy_rate_exploit": float((sim["n_copy"][i] / exploit).mean()),
               "fallback_steps_mean": float(sim["n_fallback"][i].mean())}
        if (1.0, b) in fl:
            base = fl[(1.0, b)]
            d = f - base
            dm, dlo, dhi = mean_ci(d)
            rlo, rhi = bootstrap_ratio(f, base, rng)
            row.update({"diff_vs_e1_mean": dm, "diff_vs_e1_lo": dlo, "diff_vs_e1_hi": dhi,
                        "ratio_vs_e1": f.mean() / max(base.mean(), 1e-12), "ratio_lo": rlo, "ratio_hi": rhi})
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["budget", "e"])
    df.to_csv(os.path.join(out, "fluency_by_condition.csv"), index=False)
    print(f"  wrote {os.path.join(out, 'fluency_by_condition.csv')}")

    # --- headline: ratio to pure exploration, one line per budget ---
    if "ratio_vs_e1" in df:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
        colors = ordinal(len(budgets))
        for col, b in zip(colors, budgets):
            d = df[df.budget == b]
            line_with_band(ax, np.arange(len(es)), d.ratio_vs_e1.values, d.ratio_lo.values, d.ratio_hi.values, col,
                           label=budget_label(b))
        ax.axhline(1.0, color=AXIS, linewidth=0.8, zorder=0)
        e_axis(ax, es)
        ax.set_ylabel("fluency ÷ fluency at e = 1")
        ax.set_title("Fluency relative to pure exploration", pad=16)
        subtitle(ax, describe(sim))
        legend_outside(fig, ax)
        save(fig, os.path.join(out, "fluency_ratio_vs_e.png"))

    # --- absolute fluency per budget (independent y scales) ---
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(budgets), figsize=(3.2 * len(budgets), 3.4), squeeze=False, layout="constrained")
    for ax, b in zip(axes[0], budgets):
        d = df[df.budget == b]
        x = np.arange(len(es))
        line_with_band(ax, x, d.fluency_mean.values, d.fluency_lo.values, d.fluency_hi.values, SERIES_1)
        j = int(np.argmax(d.fluency_mean.values))
        mark_point(ax, x[j], d.fluency_mean.values[j])
        e_axis(ax, es)
        ax.tick_params(axis="x", labelsize=6.5, rotation=90)
        ax.set_title(f"{budget_label(b)} · best e = {es[j]:g}", fontsize=9)
    axes[0][0].set_ylabel("distinct xkcd colors found")
    fig.suptitle("Fluency by exploration share", x=0.01, ha="left")
    save(fig, os.path.join(out, "fluency_vs_e_by_budget.png"))

    # --- discovery trajectories inside the phased runs ---
    show = pick_es(es, [0.0, 0.05, 0.25, 0.5, 1.0])
    colors = ordinal(len(show))
    fig, axes = plt.subplots(1, len(budgets), figsize=(3.2 * len(budgets) + 1.0, 3.4), squeeze=False,
                             layout="constrained")
    traj = []
    for ax, b in zip(axes[0], budgets):
        t_grid = np.unique(np.round(np.logspace(0, np.log10(b), 48)).astype(int))
        for col, e in zip(colors, show):
            ds = sim["disc_step"][sim.index(e, b)]
            steps = np.sort(ds[ds >= 0])
            mean_found = np.searchsorted(steps, t_grid, side="left") / s
            ax.plot(t_grid, mean_found, color=col, label=f"e = {e:g}")
            traj += [{"budget": b, "e": e, "t": int(t), "mean_found": float(v)} for t, v in zip(t_grid, mean_found)]
        ax.set_xscale("log")
        ax.set_xlabel("step t")
        ax.set_title(budget_label(b), fontsize=9)
    axes[0][0].set_ylabel("colors found by step t (mean)")
    legend_outside(fig, axes[0][0])
    fig.suptitle("How the found set grows within a run", x=0.01, ha="left")
    save(fig, os.path.join(out, "discovery_trajectories.png"))
    pd.DataFrame(traj).to_csv(os.path.join(out, "discovery_trajectories.csv"), index=False)

    # --- best e vs budget (paired bootstrap over seeds) ---
    best = []
    for b in budgets:
        mat = np.stack([fl[(e, b)] for e in es])  # [n_e, S]
        idx = rng.integers(0, s, size=(500, s))
        boot = np.argmax(mat[:, idx].mean(axis=2), axis=0)
        best.append({"budget": b, "best_e": es[int(np.argmax(mat.mean(axis=1)))],
                     "best_e_p10": es[int(np.percentile(boot, 10))], "best_e_p90": es[int(np.percentile(boot, 90))]})
    bdf = pd.DataFrame(best)
    bdf.to_csv(os.path.join(out, "best_e_vs_budget.csv"), index=False)
    fig, ax = plt.subplots(figsize=(4.8, 3.2), layout="constrained")
    pos = {e: i for i, e in enumerate(es)}
    y = [pos[v] for v in bdf.best_e]
    ax.errorbar(bdf.budget, y, yerr=[np.maximum(np.subtract(y, [pos[v] for v in bdf.best_e_p10]), 0),
                                     np.maximum(np.subtract([pos[v] for v in bdf.best_e_p90], y), 0)],
                color=SERIES_1, marker="o", markersize=5, capsize=0, linewidth=1.6, elinewidth=1.0)
    ax.set_xscale("log")
    ax.set_yticks(range(len(es)))
    ax.set_yticklabels([f"{e:g}" for e in es])
    ax.set_xlabel("budget B (calls per run)")
    ax.set_ylabel("e with the most colors found")
    ax.set_title("Best exploration share by budget", pad=16)
    subtitle(ax, "bars: 10th-90th percentile over paired bootstrap resamples of seeds")
    save(fig, os.path.join(out, "best_e_vs_budget.png"))

    # --- closed-form cross-check at e = 1 ---
    if 1.0 in es:
        a0 = root_accessibility(sim)
        chk = [{"budget": b, "simulated": fl[(1.0, b)].mean(), "closed_form": float((1 - (1 - a0) ** b).sum()),
                "sim_se": fl[(1.0, b)].std(ddof=1) / np.sqrt(s)} for b in budgets]
        cdf = pd.DataFrame(chk)
        cdf["z"] = (cdf.simulated - cdf.closed_form) / cdf.sim_se.replace(0, np.nan)
        cdf.to_csv(os.path.join(out, "closed_form_check.csv"), index=False)
        print("  closed-form check (e = 1):\n" + cdf.to_string(index=False))

    # --- compare simulations (e.g. temperatures) ---
    if args.compare:
        sims = [sim] + [Sim(d) for d in args.compare]
        shared = sorted(set.intersection(*[set(x.budgets) for x in sims]))
        fig, axes = plt.subplots(1, len(shared), figsize=(3.4 * len(shared) + 1.5, 3.4), squeeze=False,
                                 layout="constrained")
        recs = []
        for ax, b in zip(axes[0], shared):
            for col, x in zip(CATEGORICAL, sims):
                xs = [e for e in x.e_values if e in es]
                stats = [mean_ci(fluency(x["disc_step"][x.index(e, b)])) for e in xs]
                line_with_band(ax, [es.index(e) for e in xs], [m for m, _, _ in stats], [lo for _, lo, _ in stats],
                               [hi for _, _, hi in stats], col, label=x.label)
                recs += [{"sim": x.dir, "label": x.label, "budget": b, "e": e, "fluency_mean": m, "lo": lo, "hi": hi}
                         for e, (m, lo, hi) in zip(xs, stats)]
            e_axis(ax, es)
            ax.tick_params(axis="x", labelsize=6.5, rotation=90)
            ax.set_title(budget_label(b), fontsize=9)
        axes[0][0].set_ylabel("distinct xkcd colors found")
        legend_outside(fig, axes[0][0])
        fig.suptitle("Fluency across simulations", x=0.01, ha="left")
        save(fig, os.path.join(out, "fluency_by_sim.png"))
        pd.DataFrame(recs).to_csv(os.path.join(out, "fluency_by_sim.csv"), index=False)

    b = default_budget(sim)
    d = df[df.budget == b]
    if "ratio_vs_e1" in d:
        j = int(np.argmax(d.fluency_mean.values))
        print(f"  B={b}: best e={es[j]:g} finds {d.fluency_mean.values[j]:.1f} colors "
              f"({d.ratio_vs_e1.values[j]:.2f}x pure exploration)")


if __name__ == "__main__":
    main()
