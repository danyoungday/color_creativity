"""Stages 2-3 end to end on a synthetic 949-name table in the real on-disk format."""
import importlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

import run as entry
from color_creativity.tableio import mark_done, write_table
from color_creativity.xkcd import xkcd_hex, xkcd_lab, xkcd_names

ANALYSIS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis")


def synthetic_table(path, temps=(0.7, 1.0)):
    """Zipf-like root row; each row favors perceptually close colors, with some copying and off-list mass."""
    names, hexes, lab = xkcd_names(), xkcd_hex(), xkcd_lab()
    k = len(names)
    rng = np.random.default_rng(0)
    root = np.zeros(k)
    root[rng.permutation(k)] = 1.0 / np.arange(1, k + 1) ** 1.6
    root = 0.85 * root / root.sum()
    dist = np.linalg.norm(lab[:, None, :] - lab[None, :, :], axis=-1)
    near = np.exp(-dist / 8.0)
    np.fill_diagonal(near, 0.0)
    rows = 0.6 * near / near.sum(axis=1, keepdims=True) + 0.1 * np.eye(k) + 0.1 / k
    p1 = np.vstack([root, rows])  # [k+1, k] at T=1, valid mass 0.85 / 0.8
    logp = []
    for t in temps:
        q = p1 ** (1.0 / t)
        q = q / q.sum(axis=1, keepdims=True) * p1.sum(axis=1, keepdims=True)
        logp.append(np.log(q))
    prompts = ["root"] + [f"example {n}" for n in names]
    write_table(path, np.array(logp), list(temps), names, hexes, prompts, {"model_name": "synthetic"})
    mark_done(path)


@pytest.fixture(scope="module")
def sim_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    table_dir = root / "tables" / "synthetic"
    synthetic_table(str(table_dir))
    cfg = {"stage": "simulate", "table_dir": str(table_dir), "temperature": 1.0, "selection_policy": "uniform",
           "e_grid": [0.0, 0.05, 0.25, 1.0], "budgets": [100, 1000], "n_seeds": 40, "n_trace_seeds": 2,
           "experiment_name": "synth", "output_directory": str(root), "n_threads": 4}
    path = root / "sim.yaml"
    path.write_text(yaml.safe_dump(cfg))
    parsed = entry.parse_config(["--config", str(path), "--n_seeds", "7"])
    assert parsed["n_seeds"] == 7 and parsed["patience"] == 3  # defaults < file < CLI
    with pytest.raises(SystemExit) as exc:
        entry.parse_config(["--config", str(path), "--help"])
    assert exc.value.code == 0
    out = entry.main(["--config", str(path)])
    assert out == os.path.join(str(root), "sims", "synth")
    assert entry.main(["--config", str(path)]) == out  # finished simulations are not rerun
    return out


def test_simulation_outputs(sim_dir):
    z = np.load(os.path.join(sim_dir, "runs.npz"))
    assert z["disc_step"].shape == (8, 40, 949)
    assert np.all(z["n_exp"].sum(axis=2) == z["cond_budget"][:, None])
    assert os.path.exists(os.path.join(sim_dir, "traces.npz"))


@pytest.mark.parametrize("script", ["fluency", "accessibility", "connectivity", "graph_growth"])
def test_analysis_scripts_run(sim_dir, script):
    sys.path.insert(0, ANALYSIS)
    try:
        importlib.import_module(script).main(["--sim", sim_dir])
    finally:
        sys.path.remove(ANALYSIS)
    figs = os.path.join(sim_dir, "figures")
    expected = {
        "fluency": ["fluency_by_condition.csv", "fluency_ratio_vs_e.png", "fluency_vs_e_by_budget.png",
                    "discovery_trajectories.png", "best_e_vs_budget.png", "closed_form_check.csv"],
        "accessibility": ["accessibility_by_color.csv", "accessibility_distribution.csv", "rank_frequency.png",
                          "r_vs_e.png"],
        "connectivity": ["connectivity_by_color.csv", "connectivity_by_condition.csv", "fertility_quadrants.png",
                         "holy_grail_edges.csv", "bad_ideas.csv"],
        "graph_growth": ["graph_growth_seed0_B1000.png", "coverage_map_B1000.png", "aggregate_graph_e0.25_B1000.html"],
    }[script]
    for f in expected:
        assert os.path.exists(os.path.join(figs, f)), f
    if script == "fluency":
        chk = pd.read_csv(os.path.join(figs, "closed_form_check.csv"))
        assert np.all(np.abs(chk.z) < 5), chk


def test_table_graph_runs(sim_dir, tmp_path):
    with open(os.path.join(sim_dir, "config.json")) as f:
        table_dir = json.load(f)["table_dir"]
    sys.path.insert(0, ANALYSIS)
    try:
        importlib.import_module("table_graph").main(["--table", table_dir, "--temperatures", "1.0", "--min-p", "0.05",
                                                     "--out", str(tmp_path)])
    finally:
        sys.path.remove(ANALYSIS)
    for f in ["table_matrix.png", "table_graph.png", "table_graph_T1.html", "table_nodes.csv", "table_edges.csv"]:
        assert os.path.exists(tmp_path / f), f
    edges = pd.read_csv(tmp_path / "table_edges.csv")
    assert len(edges) > 0 and edges.p.min() >= 0.05 and (edges.parent != edges.child).all()


def test_temperature_comparison_runs(sim_dir, tmp_path):
    sys.path.insert(0, ANALYSIS)
    try:
        importlib.import_module("temperature").main(["--sims", sim_dir, "--out", str(tmp_path), "--budgets", "1000"])
    finally:
        sys.path.remove(ANALYSIS)
    for f in ["accessibility_by_T.csv", "accessibility_rank_by_T.png", "accessibility_distribution_by_T.csv",
              "accessibility_distribution_B1000.png", "fertility_by_T.png"]:
        assert os.path.exists(tmp_path / f), f
    by_color = pd.read_csv(tmp_path / "accessibility_by_T.csv")
    assert len(by_color) == 949 and np.all(by_color["rank"].between(1, 949))
