# CLAUDE.md — color_creativity

## Instructions

This file is for engineering notes: what the files do and what to watch for when coding. Research insights
(results, interpretations, decisions about the experiment) go in RESEARCH.md.

**Do not run GPU work from Claude.** The table stage is started by the user (`bash run_local.sh ...` on this
machine, which has no Slurm; `sbatch submit.slurm ...` on a Slurm machine); return the command instead. CPU stages
(simulate, analysis, tests) are fine. You may run GPU work from Claude if very specifically asked to by the user.

## What it is

Sosa & Gero (2013), "The Creative Value of Bad Ideas", with an LLM as the idea generator. The idea space is the 949
xkcd color names. Exploration = "Name a color." with no example (root prompt); exploitation = the same prompt with
one already-found color as the example. Each call adds an edge parent → child; we sweep the exploration share `e`
at fixed budgets B and measure fluency, accessibility (r = d_b/d_t), connectivity, fertility and "bad ideas".
Model: `Qwen/Qwen3-8B`, chat template, thinking off.

Three stages:

1. **table** (GPU, `color_creativity/table.py`): for each of 950 prompt rows (0 = root, r = name r-1 as the
   example) and each name, log P_T(reply parses to name) for a grid of temperatures, by teacher-forcing every
   surface variant of the name followed by `<|im_end|>`. Per token it stores log softmax(logits/T)[token] for each
   T, because temperature acts per token and cannot be applied afterwards. Cached in `$RESULTS/tables/<name>/`.
2. **simulate** (CPU, `color_creativity/simulate.py`): runs the expansion algorithm with each model call replaced
   by a draw from the table row of the prompt it would have sent. Same distribution as prompting the model (no
   memory between calls; the prompt is fully determined by its example). Writes `$RESULTS/sims/<name>/`.
3. **analysis** (CPU, `analysis/*.py`): figures + CSV tables from a simulation directory.

`$RESULTS` = `/data/danyoungday/results/color_creativity`, the parent of every result of this project: the
`output_directory` default in `run.py` and in every config (simulate configs also name it in `table_dir`).

## Files

- `run.py`: entrypoint, `--config <yaml>`; two-pass parse (defaults < config < `--key value`, values parsed as YAML).
  Dispatches on `stage` ∈ {table, simulate}. Defaults live in `DEFAULTS` there.
- `run_local.sh <config> [--key value ...]`: runs a stage without Slurm (this machine). Python = `$PYTHON`, else
  `.venv`, else `python` on PATH (here: conda env `color` in `/data/danyoungday/conda/envs`); GPU =
  `$CUDA_VISIBLE_DEVICES`, else the one with the least memory in use; caches under `CACHE_ROOT=/data/danyoungday`;
  log tee'd to `logs/<config dir>_<config name>-<timestamp>.log`, whose first line gives the `kill -- -<pgid>` that
  stops the run and all its processes. `GPUS=0,1,2,3` (table stage only, nvidia-smi numbering) starts one
  `--n_shards N --shard k` process per GPU, waits, then runs the finishing pass (n_shards 1) on the first GPU.
- `submit.slurm`: one-GPU Slurm wrapper for Slurm machines (mirrors `../reward_passk/archie.slurm`: sources the
  repo's `.venv`, cache paths overridable via env). `setup_env.sh [--download-models]` builds `.venv` from
  `requirements.lock.txt` on a new machine.
- `color_creativity/xkcd.py`: names/hex from `matplotlib.colors.XKCD_COLORS` (name id = position), sRGB → CIELAB,
  CIEDE2000.
- `parse.py`: reply → name id / `OFF_LIST` (-1) / `MALFORMED` (-2). Frozen normalization (first line, strip
  markdown/quotes/punctuation, drop lead-ins and articles, lowercase, hyphen → space, gray → grey, exact match).
- `variants.py`: surface forms scored per name (case × hyphen × gray/grey × trailing "." × optional bold). Every
  variant must parse back to its name (`tests/test_variants.py`).
- `prompts.py`: chat templating; root and one-shot share the instruction.
- `table.py`: scoring (`score_row`, KV reuse), checkpointed row chunks, validation sampling, `validate`. Chunk i
  (rows i*checkpoint_every ...) is scored by shard i % n_shards; a shard (n_shards > 1) only scores and returns, and
  the n_shards 1 pass scores whatever is missing, then runs the KV check, assembles and validates.
- `tableio.py`: the on-disk table format (`write_table`, `load_table`, `Table.probs(T)` → (P, off-list)).
- `simulate.py`: numba run loop + plain-Python twin `run_reference` (tests require identical output).
- `metrics.py`: `Sim` loader and metric helpers. `graph.py`: discovery graphs, CIELAB drawing, pyvis export.
  `plots.py`: figure style (dataviz reference palette; validated ordinal blue ramps for e / budget series).
- `analysis/{fluency,accessibility,connectivity,graph_growth}.py`: each takes `--sim <dir>`, writes
  `<dir>/figures/` (PNG + a CSV per figure). `_common.py` holds shared helpers.
- `analysis/temperature.py --sims <dir> ...`: one simulation per temperature (same table, grid, seeds, policy) →
  `$RESULTS/sims/compare_T_<policy>/`: exact A_T per color, whole-run accessibility distribution per (T, e, B)
  heatmaps, exact fertility (children weighted by P_T(child | parent); parents with < 50% listed non-copy replies
  left out of figure/rankings).
- `analysis/table_graph.py --table <dir>`: the table itself, no simulation → `<table>/figures/`: the full
  950 × 949 matrix in hue order (log P), the directed graph of every edge with P ≥ `--min-p` in CIELAB a*b* (same
  layout as graph_growth.py), and an interactive pyvis HTML per T (`graph.pyvis_graph`, shared with
  `export_pyvis`).
- `tests/`: CPU only (conftest forces `CUDA_VISIBLE_DEVICES=""`). `test_table.py` runs the real table stage on a
  tiny random Qwen3 model with the real tokenizer (needs the cached Qwen3-1.7B tokenizer; skips otherwise).
  `test_pipeline.py` runs simulate + all analyses on a synthetic 949-name table.

## Conventions

- Table rows: 0 = root, r = name r-1. Simulator outcome index K = off-list (never a node, still costs the step).
- Phased schedule: the first `max(1, ceil(e*B))` calls explore. An exploit step with nothing found falls back to the
  root and is counted in `n_fallback`.
- Paired seeds: the k-th use of row r in seed s draws `u = splitmix64-hash(s, r, k)`; parent selection uses stream
  `SEL_STREAM`. Same seed ⇒ same rolls for the same (row, use) across e, B and policy.
- Run outputs: `disc_step[cond, seed, c]` (first step c was found, -1 never), `disc_parent` (row that produced it),
  `n_exp[cond, seed, row]` (calls per row), `edges[cond, row, c]` (transition counts summed over seeds).

## Run

    conda activate color                                                  # this machine (no .venv)
    python -m pytest tests/                                               # CPU, ~25 s
    bash run_local.sh configs/smoke/table.yaml                            # GPU: Qwen3-1.7B, 10 rows, minutes
    GPUS=0,1,2,3 nohup bash run_local.sh configs/table/qwen3_8b.yaml > /dev/null 2>&1 &   # GPU: full table
    python run.py --config configs/simulate/qwen3_8b_T1.0_uniform.yaml    # CPU, minutes
    python analysis/fluency.py --sim $RESULTS/sims/qwen3-8b_T1.0_uniform  # likewise accessibility.py,
                                                                          # connectivity.py, graph_growth.py

Temperature sweep (CPU, ~10 s per T, then the comparison):

    for T in 0.5 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.5 2.0; do python run.py --config configs/simulate/qwen3_8b_T1.0_uniform.yaml \
        --temperature $T --experiment_name qwen3-8b_T${T}_uniform; done
    python analysis/temperature.py --sims $RESULTS/sims/qwen3-8b_T*_uniform

On a Slurm machine use `sbatch submit.slurm <config>` for the GPU lines instead.

New simulation settings = copy the simulate config (temperature must be in the table's grid; `selection_policy`
∈ uniform | least_expanded | recent). A different prompt, model or variant set = a new table (new `table_name`).

## Gotchas

- **The root disk on this machine is full** (`/` has ~8 GB free; `/data` has ~10 TB). Keep models, caches, envs and
  results on `/data/danyoungday`. `HF_HOME=/data/danyoungday/hf_cache` is exported at the top of `~/.bashrc` and
  set on the `color` conda env, which overrides the `/home/danyoungday/hf_cache` fallback in `submit.slurm`,
  `setup_env.sh --download-models` and `tests/conftest.py`. Check `echo $HF_HOME` before downloading models.
- **transformers is pinned to 4.57.6.** vllm 0.11.0 does not cap transformers and pip otherwise installs 5.x.
- **`generate()` silently fills "default-looking" sampling values from the model's generation_config** (Qwen3: T
  0.6-0.7, top_p 0.8-0.95, top_k 20) when a passed value equals the library default (e.g. temperature=1.0).
  `sample_replies` installs its own config on the model and passes `use_model_defaults=False`.
- The table scores canonical tokenizations only. Mass on non-canonical token paths to the same string, or replies
  ending in `<|endoftext|>` instead of `<|im_end|>`, lands in the off-list residual; validation's valid-mass gap and
  TV p-values bound how much that matters. Low variant coverage (< 98%) in `validation.json` means the model writes
  forms we don't score: enable the variant (e.g. `variant_bold`) and rebuild.
- A table directory is tied to its config by a fingerprint (`progress.json`); a resumed job with different
  result-affecting keys refuses to mix rows. A finished table (`DONE`) is never recomputed unless `overwrite: true`.
- Smoke tables (`max_rows`) cannot be simulated (the simulator needs all 950 rows).
- **Table runtime**: Qwen3-8B scores ~8.4 s/row on one A100 (≈2.2 h for 950 rows); 4 shards ≈ 35 min plus the
  finishing pass. Shards share the checkpoint directory: a resumed or sharded run skips chunks already on disk, but
  `checkpoint_every` must not change between runs (chunk boundaries would no longer match).
- **bf16 tables**: rows can sum to slightly > 1 (`Table.probs` renormalizes and warns) and the KV-reuse check
  shows up to ~0.8 nats on unlikely names. An fp32 spot check put the table within a factor ~1.3 of fp32 for likely
  names; validation's TV p-values can fail because the bf16 *sampler* drifts more than the table (RESEARCH.md log).
- Root probabilities go down to 1e-54 (T = 0.5); never floor accessibility at a "small" constant like 1e-15.
- `score_batch_size` 512 suits a free A100-80GB (prompt KV is repeated per candidate in a batch). On a shared card
  use 128-256.
- numba `cache=True` writes to `__pycache__/` (git-ignored); the first simulate call compiles for ~10 s.
