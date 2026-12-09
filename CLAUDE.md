# CLAUDE.md — color_creativity

## Instructions

This file is for engineering notes: what the files do and what to watch for when coding. Research insights
(results, interpretations, decisions about the experiment) go in RESEARCH.md.

**Do not run GPU work from Claude.** The table stage is submitted by the user (`sbatch submit.slurm ...`) on the
A100 machine the repo is cloned to; return the command instead. CPU stages (simulate, analysis, tests) are fine.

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
   T, because temperature acts per token and cannot be applied afterwards. Cached in `results/tables/<name>/`.
2. **simulate** (CPU, `color_creativity/simulate.py`): runs the expansion algorithm with each model call replaced
   by a draw from the table row of the prompt it would have sent. Same distribution as prompting the model (no
   memory between calls; the prompt is fully determined by its example). Writes `results/sims/<name>/`.
3. **analysis** (CPU, `analysis/*.py`): figures + CSV tables from a simulation directory.

## Files

- `run.py`: entrypoint, `--config <yaml>`; two-pass parse (defaults < config < `--key value`, values parsed as YAML).
  Dispatches on `stage` ∈ {table, simulate}. Defaults live in `DEFAULTS` there.
- `submit.slurm`: one-GPU Slurm wrapper (mirrors `../reward_passk/archie.slurm`, portable: sources the repo's
  `.venv`, cache paths overridable via env). `setup_env.sh [--download-models]` builds `.venv` from
  `requirements.lock.txt` on a new machine.
- `color_creativity/xkcd.py`: names/hex from `matplotlib.colors.XKCD_COLORS` (name id = position), sRGB → CIELAB,
  CIEDE2000.
- `parse.py`: reply → name id / `OFF_LIST` (-1) / `MALFORMED` (-2). Frozen normalization (first line, strip
  markdown/quotes/punctuation, drop lead-ins and articles, lowercase, hyphen → space, gray → grey, exact match).
- `variants.py`: surface forms scored per name (case × hyphen × gray/grey × trailing "." × optional bold). Every
  variant must parse back to its name (`tests/test_variants.py`).
- `prompts.py`: chat templating; root and one-shot share the instruction.
- `table.py`: scoring (`score_row`, KV reuse), checkpointed rows, validation sampling, `validate`.
- `tableio.py`: the on-disk table format (`write_table`, `load_table`, `Table.probs(T)` → (P, off-list)).
- `simulate.py`: numba run loop + plain-Python twin `run_reference` (tests require identical output).
- `metrics.py`: `Sim` loader and metric helpers. `graph.py`: discovery graphs, CIELAB drawing, pyvis export.
  `plots.py`: figure style (dataviz reference palette; validated ordinal blue ramps for e / budget series).
- `analysis/{fluency,accessibility,connectivity,graph_growth}.py`: each takes `--sim <dir>`, writes
  `<dir>/figures/` (PNG + a CSV per figure). `_common.py` holds shared helpers.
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

    .venv/bin/python -m pytest tests/                                     # CPU, ~25 s
    sbatch submit.slurm configs/smoke/table.yaml                          # GPU: Qwen3-1.7B, 10 rows, minutes
    sbatch submit.slurm configs/table/qwen3_8b.yaml                       # GPU: full table, ~20-40 min
    python run.py --config configs/simulate/qwen3_8b_T1.0_uniform.yaml    # CPU, minutes
    python analysis/fluency.py --sim results/sims/qwen3-8b_T1.0_uniform   # likewise accessibility.py,
                                                                          # connectivity.py, graph_growth.py

New simulation settings = copy the simulate config (temperature must be in the table's grid; `selection_policy`
∈ uniform | least_expanded | recent). A different prompt, model or variant set = a new table (new `table_name`).

## Gotchas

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
- `score_batch_size` 512 suits a free A100-80GB (prompt KV is repeated per candidate in a batch). On a shared card
  use 128-256.
- numba `cache=True` writes to `__pycache__/` (git-ignored); the first simulate call compiles for ~10 s.
