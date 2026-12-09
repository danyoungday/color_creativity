"""Metrics on simulation outputs: Sosa & Gero's fluency, accessibility, connectivity and fertility.

Conventions: `disc_step[..., c]` is the step at which color c was first found (-1 = never), `disc_parent[..., c]`
the table row that produced it (0 = root, r = name r-1), `n_exp[..., r]` how many calls used row r.
"""
import json
import os
import re

import numpy as np

from .tableio import load_table


class Sim:
    """A finished simulation directory (<output_directory>/sims/<experiment_name>/)."""

    def __init__(self, sim_dir: str):
        if not os.path.exists(os.path.join(sim_dir, "DONE")):
            raise FileNotFoundError(f"{sim_dir} has no DONE marker")
        self.dir = sim_dir
        with open(os.path.join(sim_dir, "config.json")) as f:
            self.config = json.load(f)
        self.conditions = self.config["conditions"]
        self._runs = np.load(os.path.join(sim_dir, "runs.npz"))
        self._edges = None
        self._traces = None
        self._table = None
        with open(os.path.join(self.config["table_dir"], "colors.json")) as f:
            colors = json.load(f)
        self.names, self.hexes = colors["names"], colors["hex"]

    def __getitem__(self, key):
        return self._runs[key]

    @property
    def edges(self) -> np.ndarray:
        if self._edges is None:
            self._edges = np.load(os.path.join(self.dir, "edges.npz"))["edges"]
        return self._edges

    @property
    def table(self):
        if self._table is None:
            self._table = load_table(self.config["table_dir"])
        return self._table

    def trace(self, ci: int):
        """(rows, outcomes) arrays [n_trace_seeds, B] for a traced condition, else None."""
        path = os.path.join(self.dir, "traces.npz")
        if not os.path.exists(path):
            return None
        if self._traces is None:
            self._traces = np.load(path)
        if f"row_{ci}" not in self._traces:
            return None
        return self._traces[f"row_{ci}"], self._traces[f"out_{ci}"]

    @property
    def e_values(self) -> list:
        return sorted({c["e"] for c in self.conditions})

    @property
    def budgets(self) -> list:
        return sorted({c["budget"] for c in self.conditions})

    def index(self, e: float, budget: int) -> int:
        for c in self.conditions:
            if abs(c["e"] - e) < 1e-12 and c["budget"] == budget:
                return c["index"]
        raise KeyError(f"no condition e={e}, B={budget}")

    @property
    def label(self) -> str:
        return f"T={self.config['temperature']:g}, {self.config['selection_policy']}"


def fluency(disc_step: np.ndarray, t: int | None = None) -> np.ndarray:
    """Distinct colors found (within the first t steps if given), along the last axis."""
    found = disc_step >= 0
    if t is not None:
        found &= disc_step < t
    return found.sum(axis=-1)


def mean_ci(x: np.ndarray, axis: int = -1, z: float = 1.96):
    """Mean and normal-approximation 95% CI (mean, lo, hi) over `axis`."""
    x = np.asarray(x, dtype=float)
    m = x.mean(axis=axis)
    n = x.shape[axis]
    half = z * x.std(axis=axis, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(m)
    return m, m - half, m + half


def concept_ids(names) -> tuple[np.ndarray, int]:
    """Merge spelling variants: names that agree once spaces, slashes and apostrophes are removed."""
    keys = [re.sub(r"[^a-z]", "", n) for n in names]
    uniq = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    return np.array([uniq[k] for k in keys]), len(uniq)


def concept_fluency(disc_step: np.ndarray, cid: np.ndarray, n_concepts: int) -> np.ndarray:
    found = disc_step >= 0                       # [..., K]
    hit = np.zeros(found.shape[:-1] + (n_concepts,), dtype=bool)
    for c in range(found.shape[-1]):
        hit[..., cid[c]] |= found[..., c]
    return hit.sum(axis=-1)


def call_frequency(edges_c: np.ndarray, n_seeds: int, budget: int) -> np.ndarray:
    """Mean share of calls that returned each color (column sums of a condition's edge counts)."""
    return edges_c.sum(axis=0) / float(n_seeds * budget)


def discovery_probability(disc_step_c: np.ndarray) -> np.ndarray:
    """Share of seeds in which each color was found within the budget. disc_step_c [S, K] -> [K]."""
    return (disc_step_c >= 0).mean(axis=0)


def decile_ratio(acc: np.ndarray) -> float:
    """Sosa & Gero's r = d_b / d_t over colors with accessibility > 0 (bottom vs top decile means)."""
    a = np.sort(np.asarray(acc, dtype=float)[np.asarray(acc) > 0])
    if len(a) == 0:
        return float("nan")
    n = max(1, int(round(0.1 * len(a))))
    return float(a[:n].mean() / a[-n:].mean())


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def discovery_outdegree(disc_parent_c: np.ndarray, k: int) -> np.ndarray:
    """Colors each name was first to produce, per run. disc_parent_c [S, K] -> [S, K] (root excluded)."""
    s = disc_parent_c.shape[0]
    out = np.zeros((s, k + 1), dtype=np.int32)
    for i in range(s):
        rows = disc_parent_c[i][disc_parent_c[i] >= 0].astype(np.int64)
        out[i] = np.bincount(rows, minlength=k + 1)
    return out[:, 1:]


def word_edit_distance(a: str, b: str) -> int:
    """Levenshtein distance over words (split on spaces and slashes)."""
    wa, wb = re.split(r"[ /]", a), re.split(r"[ /]", b)
    d = list(range(len(wb) + 1))
    for i, x in enumerate(wa, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(wb, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]
