"""Discovery graphs: which color first produced which, drawn in CIELAB a*b* with nodes in their own color.

Row conventions as in simulate.py: parent row 0 is the root prompt, row r > 0 is xkcd name r-1.
"""
import networkx as nx
import numpy as np

from .plots import AXIS, INK, INK_2, MUTED, RING
from .xkcd import hex_to_rgb, srgb_to_lab

ROOT = "root"


def discovery_graph(disc_step: np.ndarray, disc_parent: np.ndarray, t_max: int | None = None) -> nx.DiGraph:
    """Colors found within the first t_max steps of one run, with an edge from the node that first produced each."""
    g = nx.DiGraph()
    g.add_node(ROOT)
    found = disc_step >= 0
    if t_max is not None:
        found &= disc_step < t_max
    for c in np.flatnonzero(found):
        g.add_node(int(c), step=int(disc_step[c]))
    for c in np.flatnonzero(found):
        p = int(disc_parent[c])
        g.add_edge(ROOT if p == 0 else p - 1, int(c))
    return g


def lab_ab(hexes) -> np.ndarray:
    return srgb_to_lab(hex_to_rgb(hexes))[:, 1:]


def node_sizes(accessibility: np.ndarray, lo: float = 8.0, hi: float = 90.0, floor: float = 1e-7) -> np.ndarray:
    """Marker areas ∝ log accessibility (common colors drawn larger)."""
    la = np.log10(np.maximum(accessibility, floor))
    span = max(la.max() - la.min(), 1e-9)
    return lo + (hi - lo) * (la - la.min()) / span


def draw_discovery(ax, g: nx.DiGraph, hexes, sizes, root_xy=(-115.0, 115.0), title: str | None = None):
    ab = lab_ab(hexes)
    pos = {n: (root_xy if n == ROOT else tuple(ab[n])) for n in g.nodes}
    for u, v in g.edges:
        (x0, y0), (x1, y1) = pos[u], pos[v]
        ax.plot([x0, x1], [y0, y1], color=AXIS, linewidth=0.5, alpha=0.8, zorder=1)
    nodes = [n for n in g.nodes if n != ROOT]
    if nodes:
        ax.scatter(ab[nodes, 0], ab[nodes, 1], s=sizes[nodes], c=[hexes[n] for n in nodes], edgecolors=[RING],
                   linewidths=0.5, zorder=2)
    ax.scatter([root_xy[0]], [root_xy[1]], marker="*", s=90, c=INK, zorder=3)
    ax.annotate("root", root_xy, xytext=(6, -2), textcoords="offset points", fontsize=7, color=INK_2)
    ax.set_xlim(-125, 105)
    ax.set_ylim(-115, 125)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")


def draw_coverage(ax, hexes, found_prob: np.ndarray, title: str | None = None):
    """All colors at their a*b* position: found ones filled in their own color (size ∝ share of runs that found
    them), never-found ones as small hollow rings."""
    ab = lab_ab(hexes)
    never = found_prob <= 0
    ax.scatter(ab[never, 0], ab[never, 1], s=6, facecolors="none", edgecolors=MUTED, linewidths=0.4, zorder=1)
    hit = ~never
    ax.scatter(ab[hit, 0], ab[hit, 1], s=6 + 60 * found_prob[hit], c=[hexes[i] for i in np.flatnonzero(hit)],
               edgecolors=[RING], linewidths=0.4, zorder=2)
    ax.set_xlim(-105, 105)
    ax.set_ylim(-115, 105)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")


def export_pyvis(edges_c: np.ndarray, names, hexes, accessibility: np.ndarray, path: str, min_count: int = 2,
                 max_edges: int = 3000):
    """Interactive aggregate transition graph (self-contained HTML): nodes at their a*b* position, edge width ∝
    how often the transition happened across all seeds (self-loops dropped)."""
    pyvis_graph(edges_c.astype(np.int64), names, hexes, node_sizes(accessibility, lo=4, hi=22), path, min_count,
                max_edges, node_note=lambda n: f"accessibility {accessibility[n]:.2e}",
                edge_note=lambda w: f"{int(w)}")


def pyvis_graph(weights: np.ndarray, names, hexes, sizes: np.ndarray, path: str, threshold: float,
                max_edges: int = 3000, node_note=None, edge_note=None, root_label: str = "root"):
    """Directed graph over the root + K colors as self-contained HTML, physics off: nodes at their a*b* position in
    their own color, edge width ∝ weight. weights [K+1, K], row 0 = root, row r = color r-1; self-loops (copying the
    example) and weights below `threshold` are dropped, then the `max_edges` heaviest are kept."""
    from pyvis.network import Network

    k = len(names)
    w = weights.copy()
    w[np.arange(1, k + 1), np.arange(k)] = 0
    rows, cols = np.nonzero(w >= threshold)
    order = np.argsort(-w[rows, cols], kind="stable")[:max_edges]
    rows, cols = rows[order], cols[order]
    ab = lab_ab(hexes)
    net = Network(height="900px", width="100%", directed=True, bgcolor="#fcfcfb", font_color=INK,
                  cdn_resources="in_line")
    net.toggle_physics(False)
    keep = sorted(set(cols.tolist()) | {r - 1 for r in rows.tolist() if r > 0})
    net.add_node(ROOT, label=root_label, color=INK, shape="star", x=-115 * 6, y=-115 * 6, size=18)
    for n in keep:
        note = f", {node_note(n)}" if node_note else ""
        net.add_node(int(n), label=names[n], color=hexes[n], x=float(ab[n, 0] * 6), y=float(-ab[n, 1] * 6),
                     size=float(sizes[n]), title=f"{names[n]} ({hexes[n]}){note}")
    for r, c in zip(rows.tolist(), cols.tolist()):
        val = w[r, c].item()
        net.add_edge(ROOT if r == 0 else r - 1, int(c), value=val, color=AXIS,
                     title=f"{root_label if r == 0 else names[r - 1]} → {names[c]}: "
                           f"{edge_note(val) if edge_note else val}")
    net.write_html(path, open_browser=False, notebook=False)
    print(f"  wrote {path}")
