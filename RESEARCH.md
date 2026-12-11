# RESEARCH.md — color_creativity

Research notes: design decisions, hypotheses, results and their interpretation. Engineering notes are in CLAUDE.md.

## Question

Sosa & Gero (2013, CAADRIA, "The Creative Value of Bad Ideas") model ideation as exploration (random search) and
exploitation (building on concepts from previous solutions). With a share e = 25/75 of steps spent exploring, their
model found >90% more distinct ideas than exploration alone at 10^4 steps, and they argue that some low-value
("bad") ideas are valuable because they lead to rare ones. Here an LLM is the idea generator and the idea space is
the 949 xkcd color names: what does the idea graph look like, and how do fluency and accessibility depend on e?

## Design (fixed before seeing results; 2026-12-09)

| Item | Choice |
|---|---|
| Model | `Qwen/Qwen3-8B`, chat template, thinking off (a post-trained model; base model possible later) |
| Exploration | user: "Name a color. Reply with only the color name." |
| Exploitation | user: "Name a color. Here is an example: {X}. Reply with only the color name." ({X} in sentence case) |
| Sampling | pure temperature sampling, no top-p/top-k; T = 1.0 by default, grid 0.5-2.0 available from the table |
| Budget unit | one model reply; explore, exploit, copies and off-list replies all cost 1 |
| Schedule | phased: first max(1, ceil(e*B)) calls explore, then exploit |
| Parent selection | uniform over found colors (least_expanded and recent available as config) |
| Off-list replies | never nodes (closed world); logged, wasted step |
| Grid | e ∈ {0, .01, .02, .05, .1, .25, .5, .75, .9, 1} × B ∈ {10², 10³, 10⁴, 10⁵} × 1000 paired seeds |

Why a table plus simulation: the model has no memory between calls and a prompt is fully determined by its example,
so the model's behavior is the 950 rows of reply probabilities. Simulated runs draw from those rows and have the same
distribution as prompting live, at a cost that allows 1000 paired seeds per setting and phased runs at every budget.
Temperature acts per token, so the table stores per-token normalizers for a grid of temperatures.

Operationalizations:

- fluency F = distinct xkcd colors found within B (mean over seeds, 95% CI; ratio to e = 1 with a paired bootstrap)
- accessibility A(c) = frequency of c under simulated exploration (paper's definition); its limit is the exact root
  probability from the table. r = d_b / d_t per condition, on call frequency and on discovery probability.
- connectivity = discovery out-degree of each color during runs; connectivity variance = its coefficient of
  variation; dead end = expanded ≥ 5 times with no discovery
- fertility = mean -log10 A of the new colors a color led to; "holy grail" edges = common → rare (A terciles),
  ranked by steps saved 1/A(child) - (1/A(parent) + 1/P(child | parent))
- bad ideas = commonplace parents (top-decile A) whose discovered children are rare and close (CIEDE2000 ≤ 10 or
  one changed word)

## Hypotheses

- H1 (paper): at fixed B, fluency peaks at an intermediate e; F(0.25)/F(1) > 1 at B = 10⁴ (paper: > 1.9).
- H2: the chat model's root distribution is highly skewed (r ≪ 1 on exact root probabilities), so exploration
  saturates early and long exploration phases are mostly redundant.
- H3 (exploratory): the best e shifts as the budget grows.
- H4: many rare colors are reached only through chains, and some commonplace colors are fertile stepping stones
  ("bad ideas" with creative value).

## Log

- 2026-12-09: pipeline written and CPU-tested (65 tests, incl. the table stage on a tiny random model and the full
  simulate + analysis pipeline on a synthetic table). Next: `configs/smoke/table.yaml`, then
  `configs/table/qwen3_8b.yaml` on the A100 machine; record validation.json (coverage, valid gap, copy rate) here
  before simulating.
- 2026-12-09: table `qwen3-8b_example` built (Qwen3-8B commit b968826, code 0dc58c9, bf16, 4 × A100, 30 min).
  validation.json: coverage 0.9997, max |valid gap| 1.24 pts, mean table copy rate 0.7%; 1 of 21 rows has TV
  p < 0.01 (row 594, example "Barbie pink"). bf16 noise: 107 rows sum to > 1 (max 1.058, median overshoot 0.003);
  KV-reuse vs full-sequence max |Δ log p| = 0.82 over names with log p > -20. A float32 CPU re-score of 6 rows (top
  ~12 names each; scratch script, not in the repo) puts the table within a factor ~1.3 of fp32 (typical |Δ log p|
  0.02-0.15): the TV failures come from the bf16 *sampler* (row 594 "blue": table 0.674, fp32 0.677, samples 0.85;
  row 937 "red": 0.031 / 0.031 / 0.10). Exception that matters: row 947 (example "Blue") splits red/green 0.69/0.31
  after renormalizing vs 0.62/0.38 in fp32. Accepted for now; an fp32 table would remove it.
- 2026-12-09: simulated all 10 temperatures (uniform parents, full e × B grid, 1000 seeds; ~10 s each) and ran
  accessibility.py, connectivity.py per T and the new analysis/temperature.py across T
  (`$RESULTS/sims/compare_T_uniform/`). connectivity.py's accessibility floor was 1e-15, which flattened fertility
  (596 of 949 root probabilities are below it at T = 1); lowered to 1e-300.

## Results

Qwen3-8B, chat template, thinking off; numbers from `$RESULTS/sims/compare_T_uniform/` and the per-T sims.

- **Exploration is almost one idea (H2, strongly).** A_T(c) = P(root reply = c): at T = 1 "blue" 0.999, green
  4e-4, red 2e-4, median color 1e-16, lowest 1e-27. Colors above 1e-8 (seen at least once in 10^8 exploration calls):
  3 at T = 0.5, 21 at T = 1, 110 at T = 1.5, 377 at T = 2 (blue still 0.92 there; 19% of exploit replies off-list).
- **The exploit graph has a trap.** blue → red 0.68 / green 0.32, red → blue 1.00, green → blue 0.99 (T = 1). At
  T ≤ 1 most runs never leave {blue, red, green}: mean fluency ≈ 3 for most conditions; the best at B = 10^5 is 23.8
  (e = 0.75) with sd ≈ mean, i.e. a few runs escape and most do not. F(0.25)/F(1) at B = 10^4, T = 1 is 1.25 (paper:
  > 1.9); at T = 1.5 the best e (0.5) gives 74 vs 8.6 at e = 1.
- **Whole-run accessibility distribution by T and e** (every call, explore + exploit): effective number of colors
  exp(H) stays 2.1-2.4 at T ≤ 1 for every e and budget; it reaches 10 at T = 1.5 and 20 at T = 2 (e = 0.01,
  B = 10^5). Colors generated in any of 1000 runs at B = 10^5: T = 1: 25 (e = 1), 50 (e = 0), 201 (e = 0.25);
  T = 2: 839 (e = 0.01). The best e is intermediate (0.25-0.75) at T ≤ 1.3 and moves to 0.01-0.1 at T ≥ 1.5 (hot
  exploitation already explores). Sosa & Gero's r is in the CSV but misleading here: it compares only colors
  generated at least once, so T = 0.5 (three colors, about equally often) scores as "even".
- **Fertility (exact, mean -log10 A_T of children under P_T(child | parent), copies and off-list excluded)** is
  bimodal: at T = 1, 26% of colors have fertility < 1 (their children are blue/red/green) and half are > 5. Blue's is
  3.7 (its children are red and green). Most fertile overall: dark yellow green (→ olive green 0.78, A = 10^-14.5).
  Most fertile of the 10% most accessible: blue grey (→ beige, grey, silver), cobalt blue (→ emerald green 0.42,
  mauve 0.40), bluegrey/ocean blue/steel blue depending on T. 5-9 colors per T answer mostly off-list (e.g. "Azul":
  0.2% listed replies at T = 1) and are left out of fertility rankings.
