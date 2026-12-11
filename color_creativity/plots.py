"""Shared figure style for the analysis scripts (static matplotlib PNGs + a CSV table beside each figure).

Colors follow the dataviz reference palette: light chart surface, text in ink tokens (never the series color),
solid hairline grid. Ordered series (e values, budgets) use one blue ramp, light → dark, starting no lighter than
step 250; the 4- and 5-step ramps below pass the palette validator's ordinal checks. A single series uses
categorical slot 1. Network nodes are filled with each color's own xkcd hex (the data), with a hairline ring so
pale colors stay visible on the surface.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
RING = (11 / 255, 11 / 255, 11 / 255, 0.30)
SERIES_1 = "#2a78d6"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE_STEPS = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
              "#0d366b"]  # steps 250..700
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # blue 100..700, heatmaps
ORDINAL = {
    1: [SERIES_1],
    2: ["#86b6ef", "#0d366b"],
    3: ["#86b6ef", "#2a78d6", "#0d366b"],
    4: ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"],             # validated (--ordinal, light)
    5: ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"],  # validated (--ordinal, light)
}


def ordinal(n: int) -> list:
    """n ordered colors, light → dark. Past 5, adjacent classes blur: prefer fewer series or small multiples."""
    if n in ORDINAL:
        return ORDINAL[n]
    idx = np.round(np.linspace(0, len(BLUE_STEPS) - 1, n)).astype(int)
    return [BLUE_STEPS[i] for i in idx]


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK_2, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "legend.fontsize": 8, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "figure.titlesize": 11, "figure.titleweight": "bold", "savefig.dpi": 160,
        "font.family": "sans-serif",
    })


def line_with_band(ax, x, mean, lo, hi, color, label=None, marker="o"):
    ax.fill_between(x, lo, hi, color=color, alpha=0.10, linewidth=0)
    ax.plot(x, mean, color=color, label=label, marker=marker, markersize=4.5, markeredgecolor=SURFACE,
            markeredgewidth=1.0)


def mark_point(ax, x, y, color=SERIES_1):
    """Emphasize one point (e.g. the best e) with a larger marker and a surface ring."""
    ax.plot([x], [y], marker="o", markersize=7, color=color, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=5)


def legend_outside(fig, ax):
    """One legend for a figure, outside the plot area (constrained layout makes room for it)."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right upper")


def e_axis(ax, e_values):
    """e on evenly spaced categorical positions (the grid is roughly log-spaced and includes 0)."""
    ax.set_xticks(range(len(e_values)))
    ax.set_xticklabels([f"{e:g}" for e in e_values])
    ax.set_xlabel("exploration share e")
    ax.grid(axis="x", visible=False)


def save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def budget_label(b: int) -> str:
    exp = np.log10(b)
    return rf"B = $10^{{{int(exp)}}}$" if float(exp).is_integer() else f"B = {b:,}"
