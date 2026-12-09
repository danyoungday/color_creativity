"""How the idea graph grows: discovery graphs over time, coverage of color space, and an interactive graph.

    python analysis/graph_growth.py --sim /data/danyoungday/results/color_creativity/sims/qwen3-8b_T1.0_uniform \
        [--seed 0 --budget 10000]

Nodes are drawn at their CIELAB a*b* position, filled with their own xkcd color and sized by accessibility (exact
root probability); an edge points from the color (or the root prompt) that first produced a color. Writes to
<sim>/figures/:
  graph_growth_seed<s>_B<B>.png   small multiples: rows e, columns snapshots in time, one seed
  graph_growth_seed<s>_B<B>.csv   the colors in those graphs: e, step found, parent
  coverage_map_B<B>.png           all 949 colors; filled = found in some run (size ∝ share of runs), ring = never
  aggregate_graph_e<e>_B<B>.html  every transition across all seeds (pyvis; hover for names and counts)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import closest, default_budget, describe, out_dir, parser, pick_es, root_accessibility

from color_creativity.graph import discovery_graph, draw_coverage, draw_discovery, export_pyvis, node_sizes
from color_creativity.metrics import Sim, discovery_probability
from color_creativity.plots import budget_label, save, style


def main(argv=None):
    ap = parser(__doc__)
    ap.add_argument("--seed", type=int, default=0, help="seed index within the simulation")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--e", type=float, nargs="+", default=[0.05, 0.25, 1.0])
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--min-count", type=int, default=2, help="drop transitions seen fewer times (HTML graph)")
    args = ap.parse_args(argv)
    style()
    sim = Sim(args.sim)
    out = out_dir(sim, args.out)
    b = args.budget or default_budget(sim)
    es = pick_es(sim.e_values, args.e, k=len(args.e))
    a0 = root_accessibility(sim)
    sizes = node_sizes(a0)
    snaps = sorted({max(1, b // 100), max(1, b // 10), b})

    fig, axes = plt.subplots(len(es), len(snaps), figsize=(3.0 * len(snaps), 3.1 * len(es)), squeeze=False,
                             layout="constrained")
    recs = []
    for r, e in enumerate(es):
        ci = sim.index(e, b)
        ds, dp = sim["disc_step"][ci][args.seed], sim["disc_parent"][ci][args.seed]
        for c, t in enumerate(snaps):
            g = discovery_graph(ds, dp, t)
            draw_discovery(axes[r][c], g, sim.hexes, sizes,
                           title=f"e = {e:g} · t = {t:,} · {g.number_of_nodes() - 1} colors")
        for col in np.flatnonzero(ds >= 0):
            p = int(dp[col])
            recs.append({"e": e, "color": sim.names[col], "hex": sim.hexes[col], "step": int(ds[col]),
                         "parent": "root" if p == 0 else sim.names[p - 1]})
    fig.suptitle(f"Discovery graphs, seed {args.seed}, {budget_label(b)}  ·  {describe(sim)}", x=0.01, ha="left",
                 fontsize=9.5)
    save(fig, os.path.join(out, f"graph_growth_seed{args.seed}_B{b}.png"))
    pd.DataFrame(recs).sort_values(["e", "step"]).to_csv(
        os.path.join(out, f"graph_growth_seed{args.seed}_B{b}.csv"), index=False)

    fig, axes = plt.subplots(1, len(es), figsize=(3.4 * len(es), 3.5), squeeze=False, layout="constrained")
    for ax, e in zip(axes[0], es):
        p_found = discovery_probability(sim["disc_step"][sim.index(e, b)])
        draw_coverage(ax, sim.hexes, p_found, title=f"e = {e:g} · {int((p_found > 0).sum())} of {len(p_found)} found")
    fig.suptitle(f"Which colors are reachable, {budget_label(b)}", x=0.01, ha="left", fontsize=9.5)
    save(fig, os.path.join(out, f"coverage_map_B{b}.png"))

    if not args.no_html:
        e = closest(sim.e_values, 0.25)
        export_pyvis(sim.edges[sim.index(e, b)], sim.names, sim.hexes, a0,
                     os.path.join(out, f"aggregate_graph_e{e:g}_B{b}.html"), min_count=args.min_count)


if __name__ == "__main__":
    main()
