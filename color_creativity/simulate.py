"""Stage 2 (CPU): simulate ideation runs by sampling from a cached table.

    python run.py --config configs/simulate/qwen3_8b_T1.0_uniform.yaml

Each run is the expansion algorithm with the model call replaced by a draw from the table row of the prompt it
would have sent (row 0 = root, row i+1 = name i as the example) at temperature T. The model has no memory between
calls and a prompt is fully determined by its example, so this has the same distribution as prompting the model.

Phased schedule: the first max(1, ceil(e*B)) calls explore (root row); the rest exploit a found color picked by the
selection policy. An exploit step with nothing found yet (all earlier replies off-list) falls back to the root row
and is counted in `n_fallback`.

Paired seeds (common random numbers): the k-th use of row r in seed s draws u = hash(s, r, k), so the same seed
gets the same roll for the same (row, use) under every e and budget. Parent selection draws from its own stream.
`run_reference` is a plain-Python twin of the numba loop; tests require identical outputs.
"""
import json
import math
import os
import time

import numba as nb
import numpy as np

from .tableio import load_table

POLICIES = {"uniform": 0, "least_expanded": 1, "recent": 2}
SEL_STREAM = 1 << 32  # parent-selection stream; table rows use streams 0..K
_M64 = (1 << 64) - 1


# ---------------------------------------------------------------- counter-based RNG (splitmix64 finalizer)
@nb.njit(inline="always")
def _mix(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@nb.njit(inline="always")
def _hash3(a, b, c):
    z = _mix(a + np.uint64(0x9E3779B97F4A7C15))
    z = _mix(z ^ (b + np.uint64(0x632BE59BD9B4E019)))
    return _mix(z ^ (c + np.uint64(0x8CB92BA72F3D8DD7)))


@nb.njit(inline="always")
def _u01(h):
    return (h >> np.uint64(11)) * (1.0 / 9007199254740992.0)


def _mix_py(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


def _hash3_py(a, b, c):
    z = _mix_py((a + 0x9E3779B97F4A7C15) & _M64)
    z = _mix_py(z ^ ((b + 0x632BE59BD9B4E019) & _M64))
    return _mix_py(z ^ ((c + 0x8CB92BA72F3D8DD7) & _M64))


def _u01_py(h):
    return (h >> 11) * (1.0 / 9007199254740992.0)


@nb.njit(inline="always")
def _search(cdf_row, u):
    """First index i with cdf_row[i] > u (zero-probability outcomes are never returned)."""
    lo, hi = 0, cdf_row.shape[0] - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if cdf_row[mid] > u:
            hi = mid
        else:
            lo = mid + 1
    return lo


def build_cdf(p: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Row CDFs over K names + off-list (last outcome); last entry pinned to exactly 1."""
    cdf = np.cumsum(np.concatenate([p, off[:, None]], axis=1), axis=1)
    cdf[:, -1] = 1.0
    return np.ascontiguousarray(cdf)


def n_explore_for(e: float, budget: int) -> int:
    return int(min(budget, max(1, math.ceil(e * budget - 1e-9))))


# ---------------------------------------------------------------- one run (numba)
@nb.njit(cache=True)
def _run(cdf, seed, n_explore, budget, policy, patience, spe,
         disc_step, disc_parent, n_exp, counters, edges, trace_row, trace_out, do_trace):
    k = cdf.shape[1] - 1
    found = np.empty(k, np.int32)
    n_found = 0
    n_off = 0
    n_copy = 0
    n_fallback = 0
    sel = np.uint64(0)
    sd = np.uint64(seed)
    cur = -1
    fails = 0
    t = 0
    while t < budget:
        explore = t < n_explore
        if not explore and n_found == 0:
            explore = True
            n_fallback += 1
        if explore:
            row = 0
            m = 1
        else:
            if policy == 0:  # uniform over found colors
                u = _u01(_hash3(sd, np.uint64(SEL_STREAM), sel))
                sel += np.uint64(1)
                idx = int(u * n_found)
                if idx >= n_found:
                    idx = n_found - 1
                parent = found[idx]
            elif policy == 1:  # least expanded; ties uniform at random (in discovery order)
                u = _u01(_hash3(sd, np.uint64(SEL_STREAM), sel))
                sel += np.uint64(1)
                best = 2147483647
                ties = 0
                for i in range(n_found):
                    c = n_exp[found[i] + 1]
                    if c < best:
                        best = c
                        ties = 1
                    elif c == best:
                        ties += 1
                pick = int(u * ties)
                if pick >= ties:
                    pick = ties - 1
                parent = found[0]
                for i in range(n_found):
                    if n_exp[found[i] + 1] == best:
                        if pick == 0:
                            parent = found[i]
                            break
                        pick -= 1
            else:  # recent: newest color; back up one after `patience` exploit draws with nothing new
                if cur < 0 or cur >= n_found:
                    cur = n_found - 1
                parent = found[cur]
            row = parent + 1
            m = spe
        new_found = False
        for _ in range(m):
            if t >= budget:
                break
            kk = n_exp[row]
            n_exp[row] = kk + 1
            out = _search(cdf[row], _u01(_hash3(sd, np.uint64(row), np.uint64(kk))))
            if do_trace:
                trace_row[t] = row
                trace_out[t] = out
            if out == k:
                n_off += 1
            else:
                edges[row, out] += 1
                if row > 0 and out == row - 1:
                    n_copy += 1
                if disc_step[out] < 0:
                    disc_step[out] = t
                    disc_parent[out] = row
                    found[n_found] = out
                    n_found += 1
                    new_found = True
            t += 1
        if policy == 2:
            if new_found:
                cur = n_found - 1
                fails = 0
            elif not explore:
                fails += 1
                if fails >= patience:
                    fails = 0
                    cur -= 1
                    if cur < 0:
                        cur = n_found - 1
    counters[0] = n_off
    counters[1] = n_copy
    counters[2] = n_fallback


@nb.njit(parallel=True, cache=True)
def _run_many(cdf, seeds, n_explore, budget, policy, patience, spe,
              disc_step, disc_parent, n_exp, counters, edges_chunks, trace_row, trace_out, n_trace):
    n_seeds = seeds.shape[0]
    n_chunks = edges_chunks.shape[0]
    for c in nb.prange(n_chunks):
        for s in range(c, n_seeds, n_chunks):
            if s < n_trace:
                _run(cdf, seeds[s], n_explore, budget, policy, patience, spe, disc_step[s], disc_parent[s],
                     n_exp[s], counters[s], edges_chunks[c], trace_row[s], trace_out[s], True)
            else:
                _run(cdf, seeds[s], n_explore, budget, policy, patience, spe, disc_step[s], disc_parent[s],
                     n_exp[s], counters[s], edges_chunks[c], trace_row[0], trace_out[0], False)


def simulate_condition(cdf, seeds, e: float, budget: int, policy: int, patience: int = 3, spe: int = 1,
                       n_trace: int = 0, n_threads: int = 8) -> dict:
    k = cdf.shape[1] - 1
    s = len(seeds)
    disc_step = np.full((s, k), -1, np.int32)
    disc_parent = np.full((s, k), -1, np.int16)
    n_exp = np.zeros((s, k + 1), np.int32)
    counters = np.zeros((s, 3), np.int32)
    n_chunks = max(1, min(n_threads, s))
    edges = np.zeros((n_chunks, k + 1, k), np.int32)
    n_trace = min(n_trace, s)
    trace_row = np.zeros((max(n_trace, 1), budget if n_trace else 1), np.int16)
    trace_out = np.zeros_like(trace_row)
    _run_many(cdf, np.asarray(seeds, dtype=np.uint64), n_explore_for(e, budget), budget, policy, patience, spe,
              disc_step, disc_parent, n_exp, counters, edges, trace_row, trace_out, n_trace)
    out = {"disc_step": disc_step, "disc_parent": disc_parent, "n_exp": n_exp, "n_off": counters[:, 0],
           "n_copy": counters[:, 1], "n_fallback": counters[:, 2], "edges": edges.sum(axis=0, dtype=np.int64)}
    if n_trace:
        out["trace_row"], out["trace_out"] = trace_row, trace_out
    return out


# ---------------------------------------------------------------- plain-Python twin (tests)
def run_reference(cdf, seed: int, n_explore: int, budget: int, policy: int, patience: int = 3, spe: int = 1) -> dict:
    k = cdf.shape[1] - 1
    disc_step = np.full(k, -1, np.int32)
    disc_parent = np.full(k, -1, np.int16)
    n_exp = np.zeros(k + 1, np.int32)
    edges = np.zeros((k + 1, k), np.int64)
    found, n_off, n_copy, n_fallback, sel, cur, fails, t = [], 0, 0, 0, 0, -1, 0, 0
    trace_row, trace_out = [], []
    while t < budget:
        explore = t < n_explore
        if not explore and not found:
            explore, n_fallback = True, n_fallback + 1
        if explore:
            row, m = 0, 1
        else:
            if policy == 0:
                u = _u01_py(_hash3_py(seed, SEL_STREAM, sel))
                sel += 1
                parent = found[min(int(u * len(found)), len(found) - 1)]
            elif policy == 1:
                u = _u01_py(_hash3_py(seed, SEL_STREAM, sel))
                sel += 1
                best = min(n_exp[f + 1] for f in found)
                ties = [f for f in found if n_exp[f + 1] == best]
                parent = ties[min(int(u * len(ties)), len(ties) - 1)]
            else:
                if cur < 0 or cur >= len(found):
                    cur = len(found) - 1
                parent = found[cur]
            row, m = parent + 1, spe
        new_found = False
        for _ in range(m):
            if t >= budget:
                break
            kk = int(n_exp[row])
            n_exp[row] += 1
            out = int(np.searchsorted(cdf[row], _u01_py(_hash3_py(seed, row, kk)), side="right"))
            trace_row.append(row)
            trace_out.append(out)
            if out == k:
                n_off += 1
            else:
                edges[row, out] += 1
                n_copy += int(row > 0 and out == row - 1)
                if disc_step[out] < 0:
                    disc_step[out], disc_parent[out] = t, row
                    found.append(out)
                    new_found = True
            t += 1
        if policy == 2:
            if new_found:
                cur, fails = len(found) - 1, 0
            elif not explore:
                fails += 1
                if fails >= patience:
                    fails, cur = 0, cur - 1
                    if cur < 0:
                        cur = len(found) - 1
    return {"disc_step": disc_step, "disc_parent": disc_parent, "n_exp": n_exp, "n_off": n_off, "n_copy": n_copy,
            "n_fallback": n_fallback, "edges": edges, "trace_row": np.array(trace_row), "trace_out": np.array(trace_out)}


# ---------------------------------------------------------------- stage entrypoint
def main(cfg: dict) -> str:
    out_dir = os.path.join(cfg["output_directory"], "sims", cfg["experiment_name"])
    if os.path.exists(os.path.join(out_dir, "DONE")) and not cfg.get("overwrite", False):
        print(f"[simulate] {out_dir} is complete; nothing to do. Set overwrite: true to rerun.")
        return out_dir
    t0 = time.time()
    table = load_table(cfg["table_dir"])
    if table.n_rows != table.n_names + 1:
        raise ValueError(f"{cfg['table_dir']} has {table.n_rows} rows for {table.n_names} names: a partial (smoke) "
                         "table cannot be simulated")
    temperature = float(cfg.get("temperature", 1.0))
    p, off = table.probs(temperature)
    cdf = build_cdf(p, off)
    policy_name = cfg.get("selection_policy", "uniform")
    policy = POLICIES[policy_name]
    patience = int(cfg.get("patience", 3))
    spe = int(cfg.get("samples_per_expansion", 1))
    n_seeds = int(cfg.get("n_seeds", 1000))
    seeds = np.arange(int(cfg.get("seed_offset", 0)), int(cfg.get("seed_offset", 0)) + n_seeds, dtype=np.uint64)
    n_threads = int(cfg.get("n_threads") or min(16, os.cpu_count() or 1))
    nb.set_num_threads(min(n_threads, nb.config.NUMBA_NUM_THREADS))
    n_trace = int(cfg.get("n_trace_seeds", 5))
    trace_max = int(cfg.get("trace_max_budget", 10000))
    budgets = [int(b) for b in cfg["budgets"]]
    e_grid = [float(e) for e in cfg["e_grid"]]
    conds = [(e, b) for b in budgets for e in e_grid]
    k = table.n_names
    print(f"[simulate] table {cfg['table_dir']} ({table.meta.get('model_name')}), T={temperature}, "
          f"policy={policy_name}, {len(conds)} conditions x {n_seeds} seeds, {n_threads} threads")
    print(f"[simulate] valid mass at T={temperature}: root {1 - off[0]:.4f}, rows mean {1 - off[1:].mean():.4f}")

    disc_step = np.full((len(conds), n_seeds, k), -1, np.int32)
    disc_parent = np.full((len(conds), n_seeds, k), -1, np.int16)
    n_exp = np.zeros((len(conds), n_seeds, k + 1), np.int32)
    n_off = np.zeros((len(conds), n_seeds), np.int32)
    n_copy = np.zeros_like(n_off)
    n_fallback = np.zeros_like(n_off)
    edges = np.zeros((len(conds), k + 1, k), np.int64)
    traces = {}
    for ci, (e, b) in enumerate(conds):
        tc = time.time()
        res = simulate_condition(cdf, seeds, e, b, policy, patience, spe, n_trace if b <= trace_max else 0,
                                 n_threads)
        disc_step[ci], disc_parent[ci], n_exp[ci] = res["disc_step"], res["disc_parent"], res["n_exp"]
        n_off[ci], n_copy[ci], n_fallback[ci], edges[ci] = res["n_off"], res["n_copy"], res["n_fallback"], res["edges"]
        if "trace_row" in res:
            traces[f"row_{ci}"], traces[f"out_{ci}"] = res["trace_row"], res["trace_out"]
        f = (res["disc_step"] >= 0).sum(axis=1)
        print(f"[simulate] e={e:<5g} B={b:<7d} explore={n_explore_for(e, b):<6d} fluency {f.mean():7.2f} "
              f"(sd {f.std():.2f})  valid {1 - res['n_off'].mean() / b:.3f}  ({time.time() - tc:.1f}s)", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "runs.npz"), disc_step=disc_step, disc_parent=disc_parent,
                        n_exp=n_exp, n_off=n_off, n_copy=n_copy, n_fallback=n_fallback, seeds=seeds,
                        cond_e=np.array([c[0] for c in conds]), cond_budget=np.array([c[1] for c in conds]),
                        cond_n_explore=np.array([n_explore_for(*c) for c in conds]))
    np.savez_compressed(os.path.join(out_dir, "edges.npz"), edges=edges.astype(np.int64))
    if traces:
        np.savez_compressed(os.path.join(out_dir, "traces.npz"), **traces)
    meta = {
        "stage": "simulate", "config": cfg, "table_dir": os.path.abspath(cfg["table_dir"]),
        "table_meta": {kk: table.meta.get(kk) for kk in ("model_name", "model_commit", "fingerprint", "table_name",
                                                         "root_prompt", "one_shot_prompt", "temperatures")},
        "temperature": temperature, "selection_policy": policy_name, "patience": patience,
        "samples_per_expansion": spe, "n_seeds": n_seeds, "seed_offset": int(seeds[0]),
        "conditions": [{"index": i, "e": c[0], "budget": c[1], "n_explore": n_explore_for(*c),
                        "traced": f"row_{i}" in traces} for i, c in enumerate(conds)],
        "n_trace_seeds": n_trace, "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    with open(os.path.join(out_dir, "DONE"), "w") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    print(f"[simulate] done: {out_dir} ({time.time() - t0:.0f}s)")
    return out_dir
