"""Stage 1 (GPU): build and cache the reply-probability table.

    bash run_local.sh configs/table/qwen3_8b.yaml                  (Slurm: sbatch submit.slurm <config>)
    GPUS=0,1,2,3 bash run_local.sh configs/table/qwen3_8b.yaml     (one shard per GPU, then a finishing pass)

For every prompt row (0 = root, i+1 = one-shot with xkcd name i as the example) and every xkcd name, compute
log P_T(reply parses to name) at each temperature T in a grid. Nothing is sampled for the table itself: every
surface variant of every name (variants.py), followed by the end-of-turn token, is teacher-forced, and per token we
keep log softmax(logits / T)[token] for each T. Temperature acts per token, so P_T of a whole reply cannot be
recovered later from its T=1 probability; storing the grid lets the simulation pick T.

Rows are checkpointed every `checkpoint_every` rows under rows/, so a resubmitted job resumes. Chunks are
independent, so `n_shards`/`shard` split them across processes (chunk i goes to shard i % n_shards); a shard only
scores, and a final n_shards: 1 pass finds every chunk on disk and assembles and validates. After scoring, real
T=1 samples from the same model check the table (coverage of the scored variants, per-row agreement, valid mass).
A DONE marker is written last.
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import Counter

import numpy as np
import pandas as pd

from .parse import MALFORMED, OFF_LIST, parse
from .prompts import render_rows
from .tableio import is_done, mark_done, write_table
from .variants import build_candidates
from .xkcd import xkcd_hex, xkcd_names

RESULT_KEYS = (  # config keys that change the table's numbers; a resumed job must match them
    "model_name", "model_revision", "dtype", "enable_thinking", "root_prompt", "one_shot_prompt", "example_case",
    "end_of_turn", "temperatures", "variant_cases", "variant_hyphen", "variant_gray", "variant_trailing",
    "variant_bold", "max_rows", "max_names",
)


def tempered_token_logprobs(logits, targets, temps, chunk: int = 4096):
    """log softmax(logits / T)[target] for every T. logits [N, V], targets [N] -> float32 [nT, N]."""
    import torch

    out = torch.empty((len(temps), logits.shape[0]), dtype=torch.float32, device=logits.device)
    for a in range(0, logits.shape[0], chunk):
        z = logits[a:a + chunk].float()
        chosen = z.gather(1, targets[a:a + chunk, None]).squeeze(1)
        for i, t in enumerate(temps):
            out[i, a:a + chunk] = chosen / t - torch.logsumexp(z / t, dim=1)
    return out


def tokenize_candidates(tokenizer, texts, end_of_turn: str, check_prefixes) -> list[list[int]]:
    """Token ids of each candidate reply followed by the end-of-turn token.

    Asserts that tokenizing prompt + candidate jointly gives prompt ids + candidate ids, for every candidate and
    every prefix in `check_prefixes`; otherwise teacher forcing would score a different string.
    """
    end_ids = tokenizer.encode(end_of_turn, add_special_tokens=False)
    if len(end_ids) != 1:
        raise ValueError(f"end_of_turn {end_of_turn!r} is not a single token: {end_ids}")
    cand = [ids + end_ids for ids in tokenizer(list(texts), add_special_tokens=False)["input_ids"]]
    for p in check_prefixes:
        p_ids = tokenizer.encode(p, add_special_tokens=False)
        joint = tokenizer([p + t + end_of_turn for t in texts], add_special_tokens=False)["input_ids"]
        bad = [t for t, c, j in zip(texts, cand, joint) if j != p_ids + c]
        if bad:
            raise AssertionError(f"{len(bad)} candidates tokenize differently after the prompt, e.g. {bad[:5]}")
    return cand


def score_row(model, prefix_ids, cand_ids, order, temps, batch_size: int, kv_reuse: bool, device: str,
              pad_id: int = 0) -> np.ndarray:
    """log P_T(candidate | prompt) for every candidate: float64 [nT, n_cands].

    kv_reuse: run the prompt once and repeat its KV cache across each batch of candidates; otherwise every
    candidate is scored as one full sequence (slow; used to check the fast path).
    """
    import torch

    n = len(cand_ids)
    out = np.empty((len(temps), n), dtype=np.float64)
    plen = len(prefix_ids)
    prefix = torch.tensor([prefix_ids], device=device)
    with torch.inference_mode():
        res = model(input_ids=prefix, use_cache=kv_reuse)
        last = res.logits[0, -1].float()
        first_lp = torch.stack([torch.log_softmax(last / t, dim=-1) for t in temps])  # [nT, V]
        cache = res.past_key_values if kv_reuse else None
        del res
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            seqs = [cand_ids[i] for i in idx]
            bs, longest = len(seqs), max(len(s) for s in seqs)
            ids = torch.full((bs, longest), pad_id, dtype=torch.long, device=device)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s, device=device)
            lens = torch.tensor([len(s) for s in seqs], device=device)
            total = first_lp[:, ids[:, 0]]  # [nT, bs]
            if longest > 1:
                inp = ids[:, :-1]
                if kv_reuse:
                    c = copy.deepcopy(cache)
                    c.batch_repeat_interleave(bs)
                    logits = model(input_ids=inp, past_key_values=c, use_cache=True).logits
                    del c
                else:
                    full = torch.cat([prefix.expand(bs, -1), inp], dim=1)
                    logits = model(input_ids=full, use_cache=False).logits[:, plen:]
                tgt = ids[:, 1:]
                mask = torch.arange(longest - 1, device=device)[None, :] < (lens[:, None] - 1)
                lp = tempered_token_logprobs(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), temps)
                total = total + (lp.reshape(len(temps), bs, longest - 1) * mask[None]).sum(-1)
                del logits, lp
            out[:, idx] = total.double().cpu().numpy()
    return out


def name_logp(variant_logp: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Sum variant probabilities per name (log space). variant_logp [..., n_cands] -> [..., K]."""
    return np.logaddexp.reduceat(variant_logp, starts, axis=-1)


def sample_replies(model, tokenizer, prefix_ids, n: int, batch_size: int, max_new_tokens: int, eos_ids,
                   pad_id: int, seed: int, device: str) -> tuple[list[str], list[bool]]:
    """n real replies at T=1 with no top-p/top-k truncation; text cut at the first end-of-turn token."""
    import torch
    from transformers import GenerationConfig

    gen = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, min_p=None, typical_p=1.0,
                           repetition_penalty=1.0, max_new_tokens=max_new_tokens, eos_token_id=list(eos_ids),
                           pad_token_id=pad_id)
    # generate() fills values equal to the library defaults (e.g. temperature=1.0, top_p=1.0) from the model's own
    # generation_config (Qwen3: T 0.6/0.7, top_p 0.8-0.95, top_k 20). Installing ours as the model's config means
    # there is nothing left to fill.
    model.generation_config = gen
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    eos = set(eos_ids)
    prefix = torch.tensor([prefix_ids], device=device)
    replies, stops = [], []
    with torch.inference_mode():
        while len(replies) < n:
            bs = min(batch_size, n - len(replies))
            inp = prefix.expand(bs, -1)
            seqs = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), generation_config=gen,
                                  use_model_defaults=False)
            for seq in seqs[:, len(prefix_ids):].tolist():
                cut = next((i for i, t in enumerate(seq) if t in eos), None)
                replies.append(tokenizer.decode(seq if cut is None else seq[:cut], skip_special_tokens=False))
                stops.append(-1 if cut is None else seq[cut])
    return replies, stops


def _tv_pvalue(counts: np.ndarray, p: np.ndarray, rng, n_sim: int = 200) -> tuple[float, float]:
    """Total variation between empirical counts and p, and the share of multinomial(n, p) draws at least as far."""
    n = counts.sum()
    tv = 0.5 * np.abs(counts / n - p).sum()
    sims = rng.multinomial(n, p, size=n_sim)
    tv_sim = 0.5 * np.abs(sims / n - p[None]).sum(axis=1)
    return float(tv), float((tv_sim >= tv - 1e-12).mean())


def validate(logp_t1: np.ndarray, rows, samples: pd.DataFrame, variant_sets, end_id: int, seed: int = 0) -> dict:
    """Compare real T=1 samples with the table rows they came from.

    A sample is covered when the table scored exactly that token sequence: its text is one of the name's variants
    and it stopped on the end-of-turn token (a reply ending in another EOS token is a different sequence).
    """
    rng = np.random.default_rng(seed)
    k = logp_t1.shape[1]
    per_row, pooled_valid, pooled_covered = [], 0, 0
    for r in rows:
        s = samples[samples.row == r]
        if len(s) == 0:
            continue
        status = s.status.to_numpy()
        valid = status >= 0
        covered = np.array([st >= 0 and stop == end_id and txt in variant_sets[st]
                            for st, txt, stop in zip(status, s.reply, s.stop_token)])
        outcome = np.where(covered, status, k)  # uncovered valid forms fall in the table's off-list mass
        counts = np.bincount(outcome, minlength=k + 1).astype(float)
        p = np.exp(logp_t1[r])
        p = p / max(p.sum(), 1.0)
        p_full = np.append(p, max(0.0, 1.0 - p.sum()))
        tv, pval = _tv_pvalue(counts, p_full, rng)
        uncovered = Counter(s.reply[valid & ~covered]).most_common(10)
        off = Counter(s.reply[status == OFF_LIST]).most_common(10)
        row = {
            "row": int(r), "n": int(len(s)),
            "valid_rate_sampled": float(valid.mean()), "valid_mass_table": float(p.sum()),
            "valid_gap_points": float(100 * (valid.mean() - p.sum())),
            "coverage": float(covered.sum() / max(valid.sum(), 1)),
            "malformed_rate": float((status == MALFORMED).mean()),
            "off_list_rate": float((status == OFF_LIST).mean()),
            "tv": tv, "tv_pvalue": pval,
            "top_uncovered": uncovered, "top_off_list": off,
        }
        if r > 0:
            row["copy_rate_sampled"] = float((status == r - 1).mean())
            row["copy_rate_table"] = float(p[r - 1])
        per_row.append(row)
        pooled_valid += int(valid.sum())
        pooled_covered += int(covered.sum())
    summary = {
        "coverage": pooled_covered / max(pooled_valid, 1),
        "max_abs_valid_gap_points": max((abs(x["valid_gap_points"]) for x in per_row), default=float("nan")),
        "min_tv_pvalue": min((x["tv_pvalue"] for x in per_row), default=float("nan")),
        "rows_with_tv_pvalue_below_0.01": sum(x["tv_pvalue"] < 0.01 for x in per_row),
        "n_rows_checked": len(per_row),
    }
    summary["coverage_ok"] = summary["coverage"] >= 0.98
    summary["valid_gap_ok"] = summary["max_abs_valid_gap_points"] <= 2.0
    return {"summary": summary, "rows": per_row}


def _fingerprint(cfg: dict) -> str:
    blob = json.dumps({k: cfg.get(k) for k in RESULT_KEYS}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _git_info() -> dict:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True,
                                    timeout=10).stdout.strip())
        return {"commit": head or None, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def main(cfg: dict) -> str:
    """Score every row chunk, assemble, validate. With n_shards > 1 this process scores only the chunks i with
    i % n_shards == shard and returns; run once more with n_shards: 1 (all chunks then exist) to assemble/validate."""
    n_shards, shard = int(cfg.get("n_shards", 1)), int(cfg.get("shard", 0))
    if n_shards < 1 or not 0 <= shard < n_shards:
        raise ValueError(f"need 0 <= shard < n_shards, got shard {shard}, n_shards {n_shards}")
    out_dir = os.path.join(cfg["output_directory"], "tables", cfg["table_name"])
    if is_done(out_dir) and not cfg.get("overwrite", False):
        print(f"[table] {out_dir} is complete (DONE present); nothing to do. Set overwrite: true to rebuild.")
        return out_dir
    if cfg.get("overwrite", False) and os.path.exists(out_dir):
        if n_shards > 1:
            raise ValueError("overwrite with n_shards > 1 would let shards delete each other's rows; clear the "
                             "table once with n_shards: 1 (or delete the directory) first")
        shutil.rmtree(out_dir)
    rows_dir = os.path.join(out_dir, "rows")
    os.makedirs(rows_dir, exist_ok=True)
    fp = _fingerprint(cfg)
    prog_path = os.path.join(out_dir, "progress.json")
    if os.path.exists(prog_path):
        with open(prog_path) as f:
            old = json.load(f)
        if old.get("fingerprint") != fp:
            raise RuntimeError(f"{out_dir} holds rows from a different config (fingerprint {old.get('fingerprint')} "
                               f"vs {fp}). Use a new table_name or overwrite: true.")
    tmp = f"{prog_path}.{os.getpid()}.tmp"  # atomic: concurrent shards may read it while another one writes
    with open(tmp, "w") as f:
        json.dump({"fingerprint": fp, "config": {k: cfg.get(k) for k in RESULT_KEYS}}, f, indent=2, default=str)
    os.replace(tmp, prog_path)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    device = cfg.get("device", "cuda")
    temps = [float(t) for t in cfg["temperatures"]]
    if not any(abs(t - 1.0) < 1e-9 for t in temps):
        raise ValueError("temperatures must include 1.0 (validation and diagnostics use it)")
    i_t1 = next(i for i, t in enumerate(temps) if abs(t - 1.0) < 1e-9)

    tok = AutoTokenizer.from_pretrained(cfg["model_name"], revision=cfg.get("model_revision"))
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], revision=cfg.get("model_revision"), dtype=getattr(torch, cfg.get("dtype", "bfloat16")),
        attn_implementation=cfg.get("attn_implementation", "sdpa"),
    ).to(device).eval()
    print(f"[table] model {cfg['model_name']} on {device} "
          f"({torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'}), dtype {cfg.get('dtype')}")

    all_names, all_hex = xkcd_names(), xkcd_hex()
    k = int(cfg.get("max_names") or len(all_names))
    names, hexes = all_names[:k], all_hex[:k]
    rows = list(range(min(k + 1, int(cfg.get("max_rows") or k + 1))))
    prompts = render_rows(tok, names, rows, cfg)
    end_of_turn = cfg.get("end_of_turn", "<|im_end|>")
    name_ids, texts = build_candidates(names, cfg)
    cand_ids = tokenize_candidates(tok, texts, end_of_turn, check_prefixes=prompts[:3])
    order = np.argsort([len(c) for c in cand_ids], kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(name_ids) != 0])
    assert len(starts) == k, "every name needs at least one candidate, grouped contiguously"
    prefix_ids = [tok.encode(p, add_special_tokens=False) for p in prompts]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    print(f"[table] {len(rows)} rows x {k} names, {len(texts)} candidate replies "
          f"(max {max(len(c) for c in cand_ids)} tokens), temperatures {temps}")
    print(f"[table] root prompt: {prompts[0]!r}")
    if len(prompts) > 1:
        print(f"[table] row 1 prompt: {prompts[1]!r}")

    # --- score, checkpointing chunks of rows ---
    ce = int(cfg.get("checkpoint_every", 50))
    bs = int(cfg.get("score_batch_size", 512))
    kv_reuse = bool(cfg.get("kv_reuse", True))
    chunks = [(a, min(a + ce, len(rows))) for a in range(0, len(rows), ce)]
    chunk_paths = [os.path.join(rows_dir, f"rows_{a:04d}_{b:04d}.npz") for a, b in chunks]
    todo = [i for i in range(len(chunks)) if i % n_shards == shard and not os.path.exists(chunk_paths[i])]
    if n_shards > 1:
        print(f"[table] shard {shard}/{n_shards}: {len(todo)} of {len(chunks)} chunks to score "
              f"({sum(chunks[i][1] - chunks[i][0] for i in todo)} rows)", flush=True)
    for n_done, i in enumerate(todo, 1):
        (a, b), path = chunks[i], chunk_paths[i]
        t0 = time.time()
        var = np.empty((len(temps), b - a, len(texts)), dtype=np.float64)
        for r in range(a, b):
            var[:, r - a] = score_row(model, prefix_ids[r], cand_ids, order, temps, bs, kv_reuse, device, pad_id)
        np.savez(path + ".tmp.npz", logp=name_logp(var, starts), var_t1=var[i_t1].astype(np.float32))
        os.replace(path + ".tmp.npz", path)
        dt = time.time() - t0
        left = sum(chunks[j][1] - chunks[j][0] for j in todo[n_done:])
        print(f"[table] rows {a}-{b - 1} done in {dt:.0f}s ({dt / (b - a):.2f}s/row); "
              f"{left} rows left{f' in shard {shard}' if n_shards > 1 else ''}, "
              f"ETA {left * dt / (b - a) / 60:.1f} min", flush=True)
    if n_shards > 1:
        print(f"[table] shard {shard}/{n_shards} finished scoring; assemble and validate with n_shards: 1")
        return out_dir
    missing = [os.path.basename(p) for p in chunk_paths if not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"{len(missing)} row chunks missing after scoring: {missing[:5]}")

    kv_check = None
    n_check = int(cfg.get("check_kv_reuse_rows", 0))
    if n_check > 0:
        diffs = []
        for r in rows[:n_check]:
            fast = score_row(model, prefix_ids[r], cand_ids, order, [1.0], bs, True, device, pad_id)
            slow = score_row(model, prefix_ids[r], cand_ids, order, [1.0], max(1, bs // 4), False, device, pad_id)
            fast_n, slow_n = name_logp(fast, starts)[0], name_logp(slow, starts)[0]
            keep = slow_n > -20
            diffs.append(float(np.abs(fast_n[keep] - slow_n[keep]).max()) if keep.any() else 0.0)
        kv_check = {"rows": n_check, "max_abs_logp_diff": max(diffs)}
        print(f"[table] KV-reuse vs full-sequence scoring, max |delta log p| over names with log p > -20: "
              f"{kv_check['max_abs_logp_diff']:.4f}")

    # --- assemble ---
    loaded = [np.load(c) for c in chunk_paths]  # exactly this config's chunks, in row order (no stray files)
    logp = np.concatenate([z["logp"] for z in loaded], axis=1)
    var_t1 = np.concatenate([z["var_t1"] for z in loaded], axis=0)
    assert logp.shape == (len(temps), len(rows), k), logp.shape
    candidates = pd.DataFrame({"cand_idx": np.arange(len(texts)), "name_id": name_ids, "text": texts,
                               "n_tokens": [len(c) for c in cand_ids]})
    meta = {
        "stage": "table", "table_name": cfg["table_name"], "fingerprint": fp,
        "model_name": cfg["model_name"], "model_revision": cfg.get("model_revision"),
        "model_commit": getattr(model.config, "_commit_hash", None),
        "dtype": cfg.get("dtype"), "device": device,
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        "enable_thinking": bool(cfg.get("enable_thinking", False)),
        "root_prompt": cfg.get("root_prompt"), "one_shot_prompt": cfg.get("one_shot_prompt"),
        "example_case": cfg.get("example_case", "sentence"), "end_of_turn": end_of_turn,
        "variant_spec": {kk: cfg.get(kk) for kk in RESULT_KEYS if kk.startswith("variant_")},
        "temperatures": temps, "n_rows": len(rows), "n_names": k, "n_candidates": len(texts),
        "full_table": len(rows) == k + 1, "score_batch_size": bs, "kv_reuse": kv_reuse, "kv_reuse_check": kv_check,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "git": _git_info(), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "score_seconds": round(time.time() - t_start, 1),
    }
    write_table(out_dir, logp, temps, names, hexes, prompts, meta, candidates, var_t1)
    total = np.exp(logp[i_t1]).sum(axis=1)
    print(f"[table] valid mass at T=1: root {total[0]:.4f}; rows mean {total.mean():.4f}, min {total.min():.4f}")

    # --- validation against real samples (T=1) ---
    n_root = int(cfg.get("validation_samples_root", 0))
    if n_root > 0:
        rng = np.random.default_rng(int(cfg.get("seed", 0)))
        avail = np.array(rows[1:])
        n_ex = min(int(cfg.get("validation_example_rows", 20)), len(avail))
        val_rows = [0]
        if n_ex > 0:
            root_p = np.exp(logp[i_t1, 0, avail - 1])
            top = list(avail[np.argsort(-root_p)[: (n_ex + 1) // 2]])
            rest = [r for r in avail if r not in top]
            extra = list(rng.choice(rest, size=min(n_ex - len(top), len(rest)), replace=False)) if rest else []
            val_rows += [int(r) for r in top + extra]
        end_id = tok.convert_tokens_to_ids(end_of_turn)
        model_eos = model.generation_config.eos_token_id  # read before sample_replies replaces the config
        model_eos = model_eos if isinstance(model_eos, list) else ([model_eos] if model_eos is not None else [])
        eos_ids = sorted({end_id, *model_eos, *([tok.eos_token_id] if tok.eos_token_id is not None else [])})
        recs = []
        for r in val_rows:
            n = n_root if r == 0 else int(cfg.get("validation_samples_per_row", 100))
            replies, stops = sample_replies(model, tok, prefix_ids[r], n, int(cfg.get("validation_batch_size", 500)),
                                            int(cfg.get("max_new_tokens", 16)), eos_ids, pad_id,
                                            int(cfg.get("seed", 0)) + r, device)
            recs += [{"row": r, "reply": t, "stop_token": st, "status": parse(t)} for t, st in zip(replies, stops)]
        samples = pd.DataFrame(recs)
        samples.to_parquet(os.path.join(out_dir, "samples.parquet"), index=False)
        variant_sets = {nid: set() for nid in range(k)}
        for nid, t in zip(name_ids, texts):
            variant_sets[nid].add(t)
        report = validate(logp[i_t1], val_rows, samples, variant_sets, end_id, int(cfg.get("seed", 0)))
        report["eos_ids"] = eos_ids
        report["kv_reuse_check"] = kv_check
        with open(os.path.join(out_dir, "validation.json"), "w") as f:
            json.dump(report, f, indent=2, default=str)
        s = report["summary"]
        print(f"[table] validation: coverage {s['coverage']:.3f} ({'ok' if s['coverage_ok'] else 'LOW'}), "
              f"max |valid gap| {s['max_abs_valid_gap_points']:.2f} pts ({'ok' if s['valid_gap_ok'] else 'HIGH'}), "
              f"min TV p-value {s['min_tv_pvalue']:.3f} over {s['n_rows_checked']} rows")
        root_row = report["rows"][0]
        print(f"[table] root samples: valid {root_row['valid_rate_sampled']:.3f}, malformed "
              f"{root_row['malformed_rate']:.3f}, top uncovered {root_row['top_uncovered'][:5]}, "
              f"top off-list {root_row['top_off_list'][:5]}")

    mark_done(out_dir)
    print(f"[table] done: {out_dir} ({(time.time() - t_start) / 60:.1f} min)")
    return out_dir
