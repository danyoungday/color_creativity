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

## Results

(none yet)
