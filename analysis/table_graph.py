"""The reply-probability table itself, before any simulation: as a matrix and as a directed graph.

    python analysis/table_graph.py --table /data/danyoungday/results/color_creativity/tables/qwen3-8b_example \
        [--temperatures 0.7 1.0 1.5 2.0] [--min-p 0.1]

Row r of the table is the reply distribution after prompt r (0 = "Name a color." alone, r = xkcd name r-1 as the
example). Writes to <table>/figures/ (or --out):
  table_matrix.png       log10 P_T(reply = column | prompt = row) for all 950 prompts × 949 colors, one panel per
                         temperature; rows and columns share one hue order (greys last), so the diagonal is "repeat
                         the example" and a dark column is a color that many prompts lead to
  table_graph.png        every transition with P_T >= --min-p as an arrow parent → child (copies left out), one panel
                         per temperature; nodes at their CIELAB a*b* position (the layout of graph_growth.py), in
                         their own color, sized by in-weight = sum of P_T(color | example) over the 949 examples
  table_graph_T<T>.html  the same graph, interactive (pyvis): hover a node for its top children, an edge for P
  table_edges.csv        the drawn edges per temperature; table_nodes.csv: in-weight, A_T and top child per color
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

from color_creativity.graph import lab_ab, pyvis_graph  # noqa: E402
from color_creativity.plots import INK, INK_2, MUTED, RING, SEQUENTIAL, SURFACE, save, style  # noqa: E402
from color_creativity.tableio import load_table  # noqa: E402
from color_creativity.xkcd import hex_to_rgb, srgb_to_lab  # noqa: E402

ROOT_XY = (-115.0, 115.0)
LOG_FLOOR = -6.0  # matrix color scale: everything below 1e-6 is drawn as the lightest step


def hue_order(hexes) -> np.ndarray:
    """Colors by CIELAB hue angle; near-greys (chroma < 12) last, dark to light."""
    lab = srgb_to_lab(hex_to_rgb(hexes))
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
    return np.argsort(np.where(chroma < 12, 1000 + lab[:, 0], hue), kind="stable")


def no_copies(p: np.ndarray) -> np.ndarray:
    k = p.shape[1]
    q = p.copy()
    q[np.arange(1, k + 1), np.arange(k)] = 0.0
    return q


def draw_matrix(ax, p, order, hexes, cmap, t):
    rows = np.r_[0, order + 1]
    m = np.log10(np.maximum(p[np.ix_(rows, order)], 1e-300))
    im = ax.imshow(m, cmap=cmap, vmin=LOG_FLOOR, vmax=0, interpolation="antialiased", aspect="auto")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    strip = np.array([to_rgb(hexes[i]) for i in order])
    top = ax.inset_axes([0, 1.005, 1, 0.022])
    top.imshow(strip[None], aspect="auto", interpolation="nearest")
    left = ax.inset_axes([-0.027, 0, 0.022, 1])
    left.imshow(np.r_[[to_rgb(INK)], strip][:, None], aspect="auto", interpolation="nearest")
    for a in (top, left):
        a.set_axis_off()
    ax.set_title(f"T = {t:g}", fontsize=9, pad=12)
    return im


def draw_graph(ax, q, ab, hexes, names, in_w, min_p, t):
    rows, cols = np.nonzero(q >= min_p)
    for r, c in sorted(zip(rows, cols), key=lambda rc: q[rc]):  # strongest edges drawn last, on top
        w = q[r, c]
        start = ROOT_XY if r == 0 else tuple(ab[r - 1])
        ax.add_patch(FancyArrowPatch(start, tuple(ab[c]), arrowstyle="-|>", mutation_scale=4,
                                     connectionstyle="arc3,rad=0.12", shrinkA=1.5, shrinkB=2.5,
                                     linewidth=0.25 + 1.0 * w, color=INK_2, alpha=0.08 + 0.45 * w, zorder=1))
    size = 5 + 150 * np.sqrt(in_w / in_w.max())
    ax.scatter(ab[:, 0], ab[:, 1], s=size, c=hexes, edgecolors=[RING], linewidths=0.4, zorder=2)
    ax.scatter([ROOT_XY[0]], [ROOT_XY[1]], marker="*", s=90, c=INK, zorder=3)
    halo = [pe.withStroke(linewidth=3, foreground=SURFACE)]
    ax.annotate('"Name a color."', ROOT_XY, xytext=(7, -3), textcoords="offset points", fontsize=7, color=INK_2,
                path_effects=halo)
    for i in np.argsort(-in_w)[:6]:
        ax.annotate(names[i], tuple(ab[i]), xytext=(6, 4), textcoords="offset points", fontsize=7, color=INK,
                    path_effects=halo, zorder=4)
    ax.set_xlim(-125, 105)
    ax.set_ylim(-115, 125)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"T = {t:g} · {len(rows):,} edges with P ≥ {min_p:g}", fontsize=9, loc="left")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True)
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.7, 1.0, 1.5, 2.0])
    ap.add_argument("--min-p", type=float, default=0.1, help="draw transitions at least this likely")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-html", action="store_true")
    args = ap.parse_args(argv)
    style()
    table = load_table(args.table)
    out = args.out or os.path.join(table.dir, "figures")
    os.makedirs(out, exist_ok=True)
    names, hexes, k = table.names, table.hexes, table.n_names
    model = table.meta.get("model_name", "model")
    temps = [t for t in args.temperatures if np.isclose(table.temperatures, t).any()]
    probs = {t: table.probs(t)[0] for t in temps}
    q = {t: no_copies(probs[t]) for t in temps}
    in_w = {t: q[t][1:].sum(axis=0) for t in temps}
    order, ab = hue_order(hexes), lab_ab(hexes)

    nodes, edges = [], []
    for t in temps:
        top = q[t][1:].argmax(axis=1)
        nodes.append(pd.DataFrame({"T": t, "name": names, "hex": hexes, "in_weight": in_w[t],
                                   "root_prob": probs[t][0], "top_child": [names[i] for i in top],
                                   "p_top_child": q[t][1 + np.arange(k), top]}))
        rows, cols = np.nonzero(q[t] >= args.min_p)
        edges.append(pd.DataFrame({"T": t, "parent": ["(no example)" if r == 0 else names[r - 1] for r in rows],
                                   "child": [names[c] for c in cols], "p": q[t][rows, cols]}))
    pd.concat(nodes).sort_values(["T", "in_weight"], ascending=[True, False]).to_csv(
        os.path.join(out, "table_nodes.csv"), index=False)
    pd.concat(edges).sort_values(["T", "p"], ascending=[True, False]).to_csv(
        os.path.join(out, "table_edges.csv"), index=False)

    ncol = 2 if len(temps) > 1 else 1
    nrow = int(np.ceil(len(temps) / ncol))
    cmap = LinearSegmentedColormap.from_list("seq_blue", [SURFACE] + SEQUENTIAL)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol + 1.0, 5.4 * nrow), squeeze=False, layout="constrained")
    for ax, t in zip(axes.flat, temps):
        im = draw_matrix(ax, probs[t], order, hexes, cmap, t)
    for ax in list(axes.flat)[len(temps):]:
        ax.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02, ticks=np.arange(LOG_FLOOR, 0.5, 1))
    cb.set_label("log10 P(reply | prompt)", color=INK_2)
    cb.outline.set_visible(False)
    fig.suptitle(f"The whole reply table: {k + 1} prompts × {k} replies", x=0.01, ha="left")
    fig.text(0.01, -0.02, f"{model} · rows = prompt (top row: no example, then each color as the example), columns = "
             f"reply, both in hue order (strips show the colors; greys last) · below 1e-6 drawn as 1e-6",
             fontsize=7.5, color=INK_2)
    save(fig, os.path.join(out, "table_matrix.png"))

    fig, axes = plt.subplots(nrow, ncol, figsize=(5.6 * ncol, 5.8 * nrow), squeeze=False, layout="constrained")
    for ax, t in zip(axes.flat, temps):
        draw_graph(ax, q[t], ab, hexes, names, in_w[t], args.min_p, t)
    for ax in list(axes.flat)[len(temps):]:
        ax.set_visible(False)
    fig.suptitle("The whole table as a directed graph: example → reply", x=0.01, ha="left")
    fig.text(0.01, -0.02, f"{model} · arrows: P(reply | example) ≥ {args.min_p:g}, darker = likelier, copies left "
             "out · nodes at CIELAB a* (green → red) × b* (blue → yellow), sized by in-weight (summed P over all "
             "examples) · labels: six largest", fontsize=7.5, color=INK_2)
    save(fig, os.path.join(out, "table_graph.png"))

    if not args.no_html:
        for t in temps:
            w, p = in_w[t], q[t]
            pyvis_graph(p, names, hexes, 4 + 24 * np.sqrt(w / w.max()),
                        os.path.join(out, f"table_graph_T{t:g}.html"), args.min_p,
                        node_note=lambda n, p=p, w=w: f"in-weight {w[n]:.2f} · top replies: " + ", ".join(
                            f"{names[i]} {p[n + 1, i]:.2f}" for i in np.argsort(-p[n + 1])[:5]),
                        edge_note=lambda v: f"P = {v:.3f}", root_label="Name a color.")
    print("  most-reached colors (in-weight, of 949 examples): " + "; ".join(
        f"T={t:g}: " + ", ".join(f"{names[i]} {in_w[t][i]:.0f}" for i in np.argsort(-in_w[t])[:5]) for t in temps))


if __name__ == "__main__":
    main()
