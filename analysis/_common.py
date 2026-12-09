"""Shared bits for the analysis scripts (run them from the repo root: python analysis/<script>.py --sim ...)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from color_creativity.metrics import Sim  # noqa: E402
from color_creativity.plots import INK_2  # noqa: E402


def parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--sim", required=True, help="<output_directory>/sims/<experiment_name>")
    ap.add_argument("--out", default=None, help="output directory (default: <sim>/figures)")
    return ap


def out_dir(sim: Sim, out: str | None) -> str:
    path = out or os.path.join(sim.dir, "figures")
    os.makedirs(path, exist_ok=True)
    return path


def closest(values, target: float) -> float:
    values = list(values)
    return values[int(np.argmin([abs(v - target) for v in values]))]


def pick_es(available, targets, k: int = 5) -> list:
    """Up to k available e values closest to the targets (deduplicated, ascending)."""
    picked = sorted({closest(available, t) for t in targets})
    return picked[:k]


def default_budget(sim: Sim, prefer: int = 10000) -> int:
    budgets = sim.budgets
    return prefer if prefer in budgets else max(budgets)


def root_accessibility(sim: Sim) -> np.ndarray:
    """Exact P(root reply = color) at the simulation's temperature: the limit of the simulated exploration
    frequency (accessibility.py plots the two side by side)."""
    p, _ = sim.table.probs(sim.config["temperature"])
    return p[0]


def describe(sim: Sim) -> str:
    model = (sim.config.get("table_meta") or {}).get("model_name") or "model"
    return f"{model} · T = {sim.config['temperature']:g} · {sim.config['selection_policy']} parents · " \
           f"{sim.config['n_seeds']:,} paired seeds"


def subtitle(ax, text: str):
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=7.5, color=INK_2, va="bottom")
