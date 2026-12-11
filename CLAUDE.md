# CLAUDE.md — nqueens (repo directory: color_creativity)

## Instructions

This file is for engineering notes: what the files do and what to watch for when coding. Research insights
(results, interpretations, decisions about the experiment) go in RESEARCH.md.

**Do not run GPU work from Claude.** Searches and check_strength.py are started by the user (`bash run_local.sh ...`
on this machine, which has no Slurm; `sbatch submit.slurm ...` on a Slurm machine); return the command instead. CPU
work (tests, analysis of finished runs) is fine. You may run GPU work from Claude if very specifically asked to by
the user.

## What it is

An LLM searches for every solution of n-queens (small n) by iterated prompting, in the spirit of Sosa & Gero (2013),
"The Creative Value of Bad Ideas". Exploration = the n-queens prompt with no example (the root); exploitation = the
same prompt with one earlier board as the example. The reply is a vector of n numbers: the column (1..n) of the
queen in each row. Every distinct well-formed board (valid or not) becomes a node of a search tree and can be picked
as a later example; the goal is to find all solutions. Replies are sampled live with vLLM (`Qwen/Qwen3-8B`, chat
template, thinking off by default).

The previous project in this repo (xkcd color names, table + simulation) is preserved at git tag `colors-final`.

`$RESULTS` = `/data/danyoungday/results/nqueens`: `search/<experiment_name>/` and `strength/<tag>/`.

## Files

- `run.py`: entrypoint, `--config <yaml>`; two-pass parse (defaults < config < `--key value`, values parsed as YAML).
  One stage, `search`; defaults live in `DEFAULTS` there.
- `run_local.sh <config.yaml | script.py> [args]`: runs without Slurm (this machine). A config goes to `run.py`; a
  `.py` script is run with the remaining args. Python = `$PYTHON`, else `.venv`, else `python` on PATH (here: conda
  env `color` in `/data/danyoungday/conda/envs`); GPU = `$CUDA_VISIBLE_DEVICES`, else the one with the least memory
  in use; caches (HF, vLLM, triton, torchinductor, tmp) under `CACHE_ROOT=/data/danyoungday`; log tee'd to
  `logs/<config dir>_<config name>-<timestamp>.log` (scripts: `logs/<script>-<timestamp>.log`), whose first line
  gives the `kill -- -<pgid>` that stops the run.
- `submit.slurm`: one-GPU Slurm wrapper (sources the repo's `.venv`, cache paths overridable via env).
  `setup_env.sh [--download-models]` builds `.venv` from `requirements.lock.txt` on a new machine.
- `nqueens/queens.py`: `all_solutions(n)`, `n_conflicts` (attacking pairs: same column or diagonal), `classify` →
  `solution | board | malformed`, `format_board` (`[2, 4, 1, 3]`, the prompt form), `board_key` (`"2,4,1,3"`, the
  table form; `""` = root/none), `parse_board`.
- `nqueens/llm.py`: prompts (`ROOT_PROMPT`, `EXAMPLE_PROMPT`, `user_message`, `render_prompt`) and `QueensLLM`, whose
  `propose(n, examples, seeds)` sends one batched vLLM call (one request per example, `None` = root) and returns
  `Reply` objects (text, board, status, n_conflicts, n_tokens, finish_reason). vllm is imported only inside
  `QueensLLM.__init__`.
- `nqueens/mcts.py`: `Tree` (root + `nodes`/`order` of distinct well-formed boards; `expand(parent, board, step)`),
  `Node` (first_step, first_parent, depth, n_proposed, n_expanded, n_malformed, children), and selection policies
  (`select(tree, rng)`, `update(...)`). `uniform` = uniform over {root} ∪ nodes; add new policies to `SELECTORS`.
- `nqueens/search.py`: `run_search(cfg, llm, out_dir)` (the loop; takes any object with `propose`, so tests use a
  fake) and `main(cfg)` (builds `QueensLLM`, DONE/overwrite handling).
- `analysis/check_strength.py`: root prompt only, per n and thinking mode: well-formed rate, solution rate, distinct
  solutions / total, truncation; writes `$RESULTS/strength/<model>_T<T>_<modes>/`.
- `tests/`: CPU only (conftest forces `CUDA_VISIBLE_DEVICES=""`; vLLM is never started). `test_search.py` runs the
  whole loop with a fake LLM; `test_queens.py` renders prompts with the cached Qwen3-1.7B tokenizer (skips if absent).

## Conventions

- Boards are 1-indexed tuples: `board[i]` = column (1..n) of the queen in row i + 1. Well-formed = exactly n
  integers in 1..n (repeated columns allowed; they are conflicts). Parsing takes the last `[...]` list of integers
  (else a bare integer list); with thinking on, only the text after the last `</think>`.
- Nodes = distinct well-formed boards (solutions and non-solutions). Malformed replies are counted on the parent
  (`n_malformed`) but never become nodes. A node's `first_parent`/`depth` come from the call that first produced it.
- Budget = model calls; every reply costs 1. A batch selects `batch_size` parents independently from the tree as it
  stands at the batch start, so boards found in a batch can be examples only from the next batch on.
- Seeds: call i of a run is sampled with vLLM seed `(seed << 32) + i`; parents come from `numpy default_rng(seed)`.
- Run outputs (`$RESULTS/search/<experiment_name>/`): `calls.parquet` (step, parent, parent_status, reply, board,
  status, n_conflicts, is_new, is_copy, n_tokens, finish_reason), `nodes.parquet`, `progress.csv` (per batch),
  `config.json` (config, summary, versions, git), `DONE`.

## Run

    conda activate color                                                     # this machine (no .venv)
    python -m pytest tests/                                                  # CPU, ~5 s
    bash run_local.sh configs/smoke/search.yaml                              # GPU: Qwen3-1.7B, n 6, 256 calls
    bash run_local.sh analysis/check_strength.py --model Qwen/Qwen3-8B --n 4 5 6 7 8 9 10 --samples 200
    nohup bash run_local.sh configs/search/qwen3_8b_n8.yaml > /dev/null 2>&1 &   # GPU: full search; tail the log
    bash run_local.sh configs/search/qwen3_8b_n8.yaml --n 6 --experiment_name qwen3-8b_n6_uniform

On a Slurm machine use `sbatch submit.slurm <config>` for config runs.

## Gotchas

- **The root disk on this machine is full** (`/` has ~8 GB free; `/data` has ~10 TB). Keep models, caches, envs and
  results on `/data/danyoungday`. `HF_HOME=/data/danyoungday/hf_cache` is exported at the top of `~/.bashrc` and
  set on the `color` conda env, which overrides the `/home/danyoungday/hf_cache` fallback in `submit.slurm`,
  `setup_env.sh --download-models` and `tests/conftest.py`. Check `echo $HF_HOME` before downloading models. Run GPU
  work through `run_local.sh` so vLLM's compile caches also land on `/data`.
- **transformers is pinned to 4.57.6.** vllm 0.11.0 does not cap transformers and pip otherwise installs 5.x.
- **Always pass explicit `SamplingParams` to vLLM.** `LLM.generate(..., sampling_params=None)` uses the model's
  generation_config (Qwen3: T 0.6, top_p 0.95, top_k 20). With explicit params, vLLM 0.11 only adds the model's EOS
  ids (`<|im_end|>`, `<|endoftext|>`) as stop tokens. `top_k=0` disables top-k.
- `</think>` is not a special token in Qwen3, so it survives vLLM's default `skip_special_tokens=True`; thinking-mode
  parsing relies on it. A thinking reply cut off by `max_tokens` (finish_reason `length`, no `</think>`) is
  malformed: raise `max_tokens` and `max_model_len` together (~16k / ~20k).
- Do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: it crashes vLLM's CUDA-graph allocator checkpoint.
- **`ld: cannot find -lcuda` at vLLM start-up**: this machine's driver (535) ships `libcuda.so.1` but no
  `libcuda.so` shortcut, which Triton's compile step links against. `run_local.sh` creates the shortcut in
  `$CACHE_ROOT/libcuda/` and sets `TRITON_LIBCUDA_PATH` (no system files touched). Running `python` directly, outside
  `run_local.sh`, hits the error again. This is a shared machine: don't change system or install paths without asking.
- A run without `DONE` is restarted from scratch (its directory is deleted); there is no resume. Outputs are
  rewritten every `checkpoint_every` batches, so a crashed run still leaves its calls up to the last checkpoint.
- `gpu_memory_utilization` 0.85 assumes a free A100-80GB; lower it on a shared card.
