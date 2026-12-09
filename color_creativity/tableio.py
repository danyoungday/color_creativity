"""On-disk format of a cached reply-probability table: {output_directory}/tables/{table_name}/

    meta.json             model, revision, dtype, prompts, variant spec, temperature grid, versions, timings
    colors.json           {"names": [...949...], "hex": [...]}   (column order; row r>0 uses name r-1)
    prompts.json          rendered prompt string per row
    logp.npz              logp[T, row, name] = log P_T(reply parses to name | row)   (float64)
                          temperatures[T]
    candidates.parquet    cand_idx, name_id, text, n_tokens      (the scored surface strings)
    variant_logp_T1.npy   float32 [rows, candidates]: per-candidate log-prob at T=1 (diagnostics)
    samples.parquet       validation samples (T=1)
    validation.json       coverage / agreement report
    DONE                  written last; loaders refuse a table without it
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Table:
    dir: str
    logp: np.ndarray          # [nT, rows, K]
    temperatures: np.ndarray  # [nT]
    names: list
    hexes: list
    prompts: list
    meta: dict = field(default_factory=dict)

    @property
    def n_names(self) -> int:
        return self.logp.shape[2]

    @property
    def n_rows(self) -> int:
        return self.logp.shape[1]

    def t_index(self, temperature: float) -> int:
        hits = np.flatnonzero(np.isclose(self.temperatures, temperature, rtol=0, atol=1e-9))
        if len(hits) == 0:
            raise ValueError(f"temperature {temperature} not in this table's grid {self.temperatures.tolist()}; "
                             "rebuild the table with it added to `temperatures`")
        return int(hits[0])

    def probs(self, temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """(P [rows, K], off_list [rows]) at a grid temperature; each row of [P, off] sums to 1."""
        p = np.exp(self.logp[self.t_index(temperature)])
        total = p.sum(axis=1)
        over = total > 1.0
        if np.any(total > 1.0 + 1e-4):
            worst = float(total.max())
            print(f"[table] warning: name probabilities sum to {worst:.6f} > 1 in some rows; renormalizing")
        p[over] /= total[over, None]
        off = np.clip(1.0 - p.sum(axis=1), 0.0, 1.0)
        return p, off


def write_table(path, logp, temperatures, names, hexes, prompts, meta, candidates=None, variant_logp_t1=None):
    os.makedirs(path, exist_ok=True)
    np.savez(os.path.join(path, "logp.npz"), logp=np.asarray(logp, dtype=np.float64),
             temperatures=np.asarray(temperatures, dtype=np.float64))
    with open(os.path.join(path, "colors.json"), "w") as f:
        json.dump({"names": list(names), "hex": list(hexes)}, f)
    with open(os.path.join(path, "prompts.json"), "w") as f:
        json.dump(list(prompts), f)
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    if candidates is not None:
        candidates.to_parquet(os.path.join(path, "candidates.parquet"), index=False)
    if variant_logp_t1 is not None:
        np.save(os.path.join(path, "variant_logp_T1.npy"), np.asarray(variant_logp_t1, dtype=np.float32))


def mark_done(path):
    import datetime

    with open(os.path.join(path, "DONE"), "w") as f:
        f.write(datetime.datetime.now().isoformat() + "\n")


def is_done(path) -> bool:
    return os.path.exists(os.path.join(path, "DONE"))


def load_table(path, require_done: bool = True) -> Table:
    if require_done and not is_done(path):
        raise FileNotFoundError(f"{path} has no DONE marker: the table job did not finish")
    z = np.load(os.path.join(path, "logp.npz"))
    with open(os.path.join(path, "colors.json")) as f:
        colors = json.load(f)
    with open(os.path.join(path, "prompts.json")) as f:
        prompts = json.load(f)
    meta = {}
    if os.path.exists(os.path.join(path, "meta.json")):
        with open(os.path.join(path, "meta.json")) as f:
            meta = json.load(f)
    return Table(dir=path, logp=z["logp"], temperatures=z["temperatures"], names=colors["names"],
                 hexes=colors["hex"], prompts=prompts, meta=meta)
