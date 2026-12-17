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

`$RESULTS` = `/data/danyoungday/results/nqueens` (also `results/nqueens` via the repo's `results` symlink):
`search/<experiment_name>/`, `strength/<tag>/`, `onepass/<tag>/`, `multi_turn_onepass/<tag>/`, `seed_yield/<tag>/`,
`plots/baseline/` (check_plots), `plots/seed/` (seed_plots).

## Files

- `run.py`: entrypoint, `--config <yaml>`; two-pass parse (defaults < config < `--key value`, values parsed as YAML).
  One stage, `search`; defaults live in `DEFAULTS` there.
- `run_local.sh <config.yaml | script.py> [args]`: runs without Slurm (this machine). A config goes to `run.py`; a
  `.py` script is run with the remaining args. Python = `$PYTHON`, else `.venv`, else `python` on PATH (here: conda
  env `color` in `/data/danyoungday/conda/envs`); GPU = `$CUDA_VISIBLE_DEVICES`, else the one with the least memory
  in use; caches (HF, vLLM, triton, torchinductor, tmp) under `CACHE_ROOT=/data/danyoungday`; log tee'd to
  `logs/<config dir>_<config name>-<timestamp>.log` (scripts: `logs/<script>-<timestamp>.log`), whose first line
  gives the `kill -- -<pgid>` that stops the run. `GPUS=a,b,...` (scripts only) starts one
  `--n_shards N --shard k` process per GPU, waits, then runs `--n_shards N --merge` with no GPU; log lines get a
  `[gpu k]` prefix. Shared machine: list only GPUs nobody else is using.
- `submit.slurm`: one-GPU Slurm wrapper (sources the repo's `.venv`, cache paths overridable via env).
  `setup_env.sh [--download-models]` builds `.venv` from `requirements.lock.txt` on a new machine.
- `nqueens/queens.py`: `all_solutions(n)`, `n_conflicts` (attacking pairs: same column or diagonal), `classify` →
  `solution | board | malformed`, `format_board` (`[2, 4, 1, 3]`, the prompt form), `board_key` (`"2,4,1,3"`, the
  table form; `""` = root/none), `parse_board` (one board per reply), `parse_boards` (every board in a reply),
  `images` (a board's rotations/reflections: 8, or 4 for a board with a repeated column), `canonical` (its symmetry
  class = smallest image), `solution_classes(n)` (sorted canonical solutions; index = class id; 1, 2, 1, 6, 12, 46, 92
  for n 4..10).
- `nqueens/llm.py`: prompts (`ROOT_PROMPT`, `EXAMPLE_PROMPT` = root + "Here is a board: [..]." (neutral; "Here is an
  example" until 2026-12-14), `user_message`, `render_prompt`) and `QueensLLM`, whose
  `propose(n, examples, seeds)` sends one batched vLLM call (one request per example, `None` = root) and returns
  `Reply` objects (text, board, status, n_conflicts, n_tokens, finish_reason, forced, continued). vllm is imported
  only in `QueensLLM._start_engine` (tests override it with a fake engine). Budget forcing (thinking on,
  `answer_tokens` > 0): a reply that hits max_tokens gets a second generation of up to `answer_tokens`, from the
  exact token ids so far; if it was still thinking, `FORCE_ANSWER` (Qwen3 tech report's thinking-budget phrase,
  ending in `</think>`) is appended first (`forced`), else the answer just continues (`continued`).
  `complete(messages, seeds)` does the same for arbitrary user messages and returns unparsed `Completion`s. Every
  request's max_tokens is lowered to fit max_model_len (prompt + reply [+ FORCE_ANSWER + answer_tokens]) because
  vLLM caps a reply at max_model_len and rejects a longer budget-forcing prompt; `Completion.max_tokens` records it.
- `nqueens/mcts.py`: `Tree` (root + `nodes`/`order` of distinct well-formed boards; `expand(parent, board, step)`),
  `Node` (first_step, first_parent, depth, n_proposed, n_expanded, n_malformed, children), and selection policies
  (`select(tree, rng)`, `update(...)`). `uniform` = uniform over {root} ∪ nodes; add new policies to `SELECTORS`.
- `nqueens/search.py`: `run_search(cfg, llm, out_dir)` (the loop; takes any object with `propose`, so tests use a
  fake) and `main(cfg)` (builds `QueensLLM`, DONE/overwrite handling).
- `nqueens/sampling.py`: shared by the `analysis/baseline/check_*.py` scripts: many replies to one no-example prompt per
  (n, thinking mode). All n of a mode go in one vLLM batch (one long-reply tail per mode, not per n). Sharded by
  reply index (`i % N == k`) into `<out>/shards/shard_k_of_N.parquet` (raw text only; parsing happens at merge);
  seeds depend only on (n, thinking, i), so sharding does not change the replies. A finished shard with the same
  arguments and prompt is kept on rerun (`--overwrite` regenerates). A script passes its prompt and
  `analyze(args, replies) -> (replies, table, print columns)` to `run()`.
- `analysis/baseline/check_strength.py`: the search's root prompt (one board per reply): well-formed rate, solution rate,
  distinct solutions / total, truncation → `$RESULTS/strength/<model>_T<T>_<modes>/strength.csv`.
- `analysis/baseline/check_onepass.py`: asks for all solutions in one reply, without code (`ONEPASS_PROMPT`); parses all
  boards (`queens.parse_boards`) → per reply coverage, precision, exact, has_code; per cell also union coverage →
  `$RESULTS/onepass/<model>_T<T>_<modes>/onepass.csv`. max_tokens 16384 (off) / 32768 (on) + answer_tokens 4096
  (32768 + 4096 + 4096 = 40960, Qwen3-8B's maximum context); default n 4-8. check_strength: 16384 + 256.
- `analysis/baseline/multi_turn_onepass.py`: trajectories of `--turns` (10) one-pass turns; turn 0 = ONEPASS_PROMPT
  with check_onepass's seeds; later turns insert the trajectory's found correct solutions (`EXAMPLES_PROMPT`, in
  order found; fresh conversation each turn). Own generation loop (needs each turn's parse for the next prompt), but
  sampling.py's parser/seeds/shard paths; shards are saved after every turn and resume on rerun, also when the
  rerun only lowers `--samples` (keeps trajectories i < samples in both modes; same GPU count) →
  `$RESULTS/multi_turn_onepass/<model>_T<T>_<modes>/` (replies.parquet one row per thinking, n, i, turn;
  multi_turn.csv per thinking, n, turn). With thinking on, the prompt has 4072 tokens of room: ~140 found boards at
  n 9-10 (all 92 at n 8) before max_tokens gets capped (`capped`).
- `analysis/seeds/seed_yield.py --seeds <file>`: one step from given boards. A seed file (`configs/seeds/*.yaml`: n,
  seeds = group / board / note; groups `solution` (must be valid), `near_miss`, `model`, `random` (must be invalid))
  plus the root (p = 0, seeds p = 1..) each get `--replies` (16) replies, thinking on by default (16384 + 256, as
  check_strength). `--prompt board` (default) shows a seed with EXAMPLE_PROMPT; `--prompt reference` adds "Using it as
  a reference, give a different board where no two queens attack each other." (REFERENCE_PROMPT; output folder
  suffix `_reference`; the root prompt is the same in both). Solutions count by symmetry class: `new_class` = a solution whose class differs
  from the seed's. Seeds `(seed << 32) + p * 1e6 + k`; sharded by request index (j % N, GPUS works), one vLLM batch per
  shard; `--merge` re-analyzes on CPU → `$RESULTS/seed_yield/<model>_n<n>_T<T>_<on|off>_<file>[_<prompt>]/` (replies.parquet,
  yield.csv per prompt: yield, new_yield, copy_rate, image_rate, classes_reached, c0.. replies per class).
  `tests/test_run.py` skips `configs/seeds/` (not run.py configs).
- `analysis/seeds/seed_plots.py [--run <seed_yield folder>]` (CPU; default the n 9 pilot reference run): two figures
  → `$RESULTS/plots/seed/seed_yield_<tag>_{boards,yield}.png` + CSVs. `boards`: hand-picked seed → reply pairs drawn as
  chessboards (`GALLERIES[<tag>]`, (seed, [replies]) per run folder name; each pair is checked against the run; a run
  without an entry can only make `--plots yield`), arrows named by `describe_move` with the run's counts. `yield`:
  per prompt (a) replies by outcome (`relation`: edit = ≤ 2 queens moved, shift = cyclic row/column shift of the seed
  or of an image, same_class, unrelated; or no solution, forced or not) and (b) replies per class, columns ordered by
  baseline counts (`baseline_counts` at that n: units = strength replies, onepass replies and multi_turn_onepass
  trajectories (thinking, i); a unit counts a board, and a class, once, as n9_more.yaml's notes; n9_pilot.yaml's
  notes are the older per-turn, per-board counts). The yield subtitle counts seeds per group (`per_case_text`). The
  class legend is placed in inches below the map, so it stays put however many prompt rows there are. Positions in the boards figure are in inches through
  `Affine2D().scale(1/W, 1/H) + fig.transFigure`, not `fig.dpi_scale_trans`, which savefig's tight crop does not
  move. Reuses check_plots' style, colors and `save`.
- `analysis/baseline/check_plots.py` (CPU): figures from the baseline checks → `$RESULTS/plots/baseline/`, each with a CSV
  (plotted values; box statistics for boxplots). `--plots` picks figures (default all); add new ones to `PLOTS`.
  `single.png`: check_strength results, one panel per thinking mode, grouped bars (formatting, solve rate, coverage,
  tokens = mean reply length / max tokens) with one bar per n. `single_dist.png`: check_strength replies, each
  (mode, n)'s distinct solutions ranked by frequency; group k = every n's k-th most frequent solution (a different
  board per n), bar = share of all replies, so an n's bars add up to its solve rate; the CSV names the boards.
  `onepass.png`: check_onepass replies, one panel per mode, per n three boxplots over replies: coverage, solve rate
  (= per-reply `precision`: distinct correct / distinct listed; replies listing no board are dropped) and tokens
  (reply length / max tokens incl. answer_tokens). `onepass_dist.png`: one row per n, one column per mode; a bar per
  solution some reply listed, height = share of replies listing it (1 = every reply), most often first; titles give
  found / all and mean per reply. Note: replies.parquet's `correct` / `wrong` are ';'-joined board keys (strings, not
  lists). `multi_turn_onepass.png` (multi_turn_onepass's replies, `--multi_turn`): same rows / columns; x = turn
  (from 1), y = solutions found so far (`n_found`, cumulative) / all solutions; mean line + min-max band over
  trajectories. Colors: n 4..10 use `N_RAMP` (viridis, cut at 0.773 to stay 2:1 on
  white; `n_color`, the same n -> color in every figure; the user found the one-hue blue ramp's steps too alike);
  unordered series use `CATEGORICAL` (fixed slot order: blue, orange, aqua).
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
    GPUS=0,1,2,3,6,7 bash run_local.sh analysis/baseline/check_strength.py --n 4 5 6 7 8 9 10 --samples 200   # 6 GPUs
    GPUS=0,1,2,3,6,7 bash run_local.sh analysis/baseline/check_onepass.py --n 4 5 6 7 8 --samples 50          # 6 GPUs
    GPUS=0,1,2,3,6,7 bash run_local.sh analysis/baseline/multi_turn_onepass.py --n 4 5 6 7 8 9 10 --samples 100 --turns 10
    python analysis/baseline/check_plots.py                                  # CPU: $RESULTS/plots/baseline/*.png
    GPUS=0,1,2,3 bash run_local.sh analysis/seeds/seed_yield.py --seeds configs/seeds/n7_pilot.yaml   # n 7 pilot
    GPUS=0,1,2,3,4,5,6,7 bash run_local.sh analysis/seeds/seed_yield.py --seeds configs/seeds/n9_pilot.yaml --prompt reference
    GPUS=0,1,2,3,4,5,6,7 bash run_local.sh analysis/seeds/seed_yield.py --seeds configs/seeds/n9_more.yaml --prompt reference --replies 32
    python analysis/seeds/seed_plots.py                                      # CPU: n 9 pilot figures -> plots/seed/
    python analysis/seeds/seed_plots.py --run results/nqueens/seed_yield/Qwen3-8B_n9_T1_on_n9_more_reference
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
  parsing relies on it. Without budget forcing (`answer_tokens: 0`) a thinking reply cut off by `max_tokens`
  (finish_reason `length`, no `</think>`) has no answer and is malformed. With it, keep max_model_len >=
  prompt + max_tokens + answer_tokens (`sampling.finish_args` adds 4096 for the prompt).
- Do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: it crashes vLLM's CUDA-graph allocator checkpoint.
- **`ld: cannot find -lcuda` at vLLM start-up**: this machine's driver (535) ships `libcuda.so.1` but no
  `libcuda.so` shortcut, which Triton's compile step links against. `run_local.sh` creates the shortcut in
  `$CACHE_ROOT/libcuda/` and sets `TRITON_LIBCUDA_PATH` (no system files touched). Running `python` directly, outside
  `run_local.sh`, hits the error again. This is a shared machine: don't change system or install paths without asking.
- A run without `DONE` is restarted from scratch (its directory is deleted); there is no resume. Outputs are
  rewritten every `checkpoint_every` batches, so a crashed run still leaves its calls up to the last checkpoint.
- `gpu_memory_utilization` 0.85 assumes a free A100-80GB; lower it on a shared card.
