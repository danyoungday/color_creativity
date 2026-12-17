# RESEARCH.md — nqueens

Research notes: design decisions, hypotheses, results and their interpretation. Engineering notes are in CLAUDE.md.
The previous study in this repo (xkcd color names; design, results and log) is at git tag `colors-final`.

## Question

Sosa & Gero (2013, CAADRIA, "The Creative Value of Bad Ideas") model ideation as exploration (random search) and
exploitation (building on earlier solutions), and argue that some low-value ("bad") ideas are valuable because they
lead to rare ones. Here an LLM proposes n-queens boards for small n, with no example (exploration) or with one
earlier board as the example (exploitation). Can iterated prompting find every solution, how fast, and do incorrect
boards serve as stepping stones to solutions the model rarely proposes from scratch?

## Design (2026-12-11)

| Item | Choice |
|---|---|
| Model | `Qwen/Qwen3-8B`, chat template, thinking off by default (check_strength.py measures both modes) |
| Exploration (root) | "Place {n} queens on an {n}x{n} chessboard so that no two queens attack each other (no two share a row, column or diagonal). Reply with only a list of {n} numbers, where the i-th number is the column (1 to {n}) of the queen in row i." |
| Exploitation | the same text with "Here is a board: [c1, ..., cn]." before "Reply with only ..." (neutral: it does not say whether the board is a solution; "Here is an example" until 2026-12-14) |
| Reply | vector of n columns, 1-indexed; well-formed = n integers in 1..n |
| Nodes | every distinct well-formed board, solutions and non-solutions alike; malformed replies are never nodes |
| Selection | uniform over {root} ∪ nodes (the root share shrinks as the tree grows); MCTS-style policies later |
| Sampling | pure temperature sampling, T = 1.0, no top-p / top-k |
| Budget unit | one model reply (malformed, copies and duplicates all cost 1) |
| Stop | budget exhausted or every solution found |

## Log

- 2026-12-11: repo repurposed from the color study. Search loop, uniform selector and check_strength.py written and
  CPU-tested with a fake LLM. Next: `check_strength.py` on Qwen3-8B (n = 4..10, thinking off/on) to choose n and
  the thinking mode, then the first search.
- 2026-12-11: `check_strength.py`, Qwen3-8B, root prompt, T = 1, 100 samples per cell, 6 shards (16 min),
  `$RESULTS/strength/Qwen3-8B_T1_off-on/`. Thinking off: replies are ~n tokens and mostly one memorised board
  (n = 8: 98% solutions but 2 distinct of 92; n = 9, 10: 0% solved, often the 8-queens answer extended; n = 7: 81%
  malformed because it writes the 8-queens answer, which contains an 8). Thinking on: 90-96% solved for n = 4, 5, 7,
  8, 69% for n = 6, but still few distinct solutions (n = 8: 1 of 92; n = 7: 5 of 40); n = 9, 10 hit the 16k-token
  limit in 68% / 81% of replies. So single replies are accurate with thinking but not diverse; the search has to
  supply the diversity. Next: `check_onepass.py` ("Find all solutions ...", one reply, no code).
- 2026-12-11: budget forcing added (Qwen3 thinking-budget phrase, then `answer_tokens` more): on by default in the
  check scripts (strength 16384 + 256, one-pass 32768 + 4096). The strength run above was made without it: its
  n = 9, 10 thinking replies that hit 16k have no answer. `forced` columns say which answers were forced.
- 2026-12-14: `multi_turn_onepass.py` (10 turns, each showing the trajectory's found solutions; 10 trajectories per
  n, 3 GPUs). Later turns mostly copy the given list exactly: n = 8 thinking on 97% (1 of 90 later turns added
  anything), thinking off 100%. Gains concentrate at n = 7 and 9 thinking on (~27% of later turns), and ~58% of the
  new solutions there are rotations/reflections of given ones. Gain rate falls with the length of the given list at
  every n. n = 8's first reply looks recalled (answers in sorted order; only 44% of correct boards appear in the
  thinking; the same solutions across trajectories; wrong boards are near misses); n = 7's is derived (backtracking,
  then reversal and a cyclic row shift that only works on "stripe" solutions: 59 of 65 n = 7 finds are stripes, vs 28
  of 40 overall). Decisions: (1) solutions count by symmetry class (`queens.solution_classes`): mirroring is free and
  cannot turn an invalid board valid (it keeps the conflicts), so it says nothing about bad -> good; (2) the example
  wording becomes "Here is a board:", since "example" implied a correct placement (no search had run yet).
- 2026-12-14: next question: which seeds (boards in the prompt), especially invalid ones, lead to new solutions?
  Pilot `analysis/seeds/seed_yield.py --seeds configs/seeds/n7_pilot.yaml`: n = 7, thinking on, 8 seeds (2 solutions,
  2 near misses = a solution with two rows swapped, 2 frequent wrong boards of the model, 2 random permutations) +
  root, 16 replies each. Metric: new_yield = share of replies that are a solution of a class other than the seed's.
  Baseline: with no board, 88 of 92 n = 7 solutions are class 0 (81 are [1,3,5,7,2,4,6]).
- 2026-12-14: n = 7 seed-yield pilot (`$RESULTS/seed_yield/Qwen3-8B_n7_T1_on_n7_pilot/`, 16 replies per prompt).
  Valid seeds were checked and copied (31 of 32; one rotation/reflection). Invalid seeds were checked, called wrong
  and discarded: 95 of 96 replies were a class-0 solution, the same class as with no board, built by backtracking
  from (row 1, column 1) or by adapting the 8-queens answer [1,5,8,6,3,7,2,4]. One reply repaired its seed
  ([5,1,6,2,4,7,3], the model's own wrong board) by swapping rows 4 and 5 into class 4. The near miss
  [7,5,2,4,1,3,6], one swap from a class-4 solution, was never repaired or even edited. So the board is read as a
  proposed answer to accept or reject, not as a starting point. Caveat: new_yield = 1 for invalid seeds is the
  default answer again; compare with the root row's classes.
- 2026-12-14: next: n = 9 (46 classes; from scratch is hard, so nearby boards may matter more), seeds in
  `configs/seeds/n9_pilot.yaml`, two prompt arms: `board` (as above) and `reference` ("Using it as a reference, give
  a different board where no two queens attack each other.", so the model builds on the board and a valid seed has
  to lead elsewhere). Notable seed: the model's most frequent wrong n = 9 board [1,5,8,6,3,7,2,4,9] (8-queens answer
  + 9) is one swap from its most produced n = 9 solution [5,1,8,6,3,7,2,4,9]. Metrics unchanged for now.
- 2026-12-15: n = 9 seed yield, `reference` arm only (`$RESULTS/seed_yield/Qwen3-8B_n9_T1_on_n9_pilot_reference/`;
  the `board` arm has not been run, so the new sentence's effect is not separated from n = 9 itself). Nothing was
  copied (copy_rate 0). No board: 3/16 solutions, all class 0. Seeds: 38/128 solutions in 18 classes, 3 of them
  (14, 23, 35) never produced in the baselines. Bad -> good: the model's own wrong board [1,5,8,6,3,7,2,4,9] gave
  13/16 solutions, 11 by swapping rows 1 and 2 into its most common class (11); the near miss [6,4,1,7,9,2,3,5,8]
  gave 8/16 in 6 classes, incl. two different one-swap repairs (rows 7, 9 -> class 37; rows 1, 6 -> class 14). Seeds
  far from a solution (d = 4, 5) did no better than no board (1-2/16). Good -> good: all 6 solutions from the class-14
  seed are cyclic shifts (5) or a rotation/reflection (1) of it, one shift reaching class 35. Good -> bad: the class-11
  seed gave 2/16 and was twice broken into a near miss by a row swap. Of the 38 seed solutions: 15 edits (<= 2 queens
  moved), 5 shifts, 1 same class, 17 unrelated (5+ queens moved; mostly built from column 1). 76/144 replies ran out
  of thinking (16,384 tokens) and none of those forced answers was a solution; random seeds ran out most (12-13/16).
  Figures: `analysis/seeds/seed_plots.py` -> `$RESULTS/plots/seed/seed_yield_Qwen3-8B_n9_T1_on_n9_pilot_reference_*.png`.
- 2026-12-15: plots split into `$RESULTS/plots/baseline/` (check_plots) and `$RESULTS/plots/seed/` (seed_plots).
  seed_plots' baseline counts now follow `configs/seeds/n9_more.yaml`'s notes: a multi_turn_onepass trajectory counts
  once (its later turns repeat the boards in their prompt), and a reply or trajectory counts a class once. n = 9: class
  11 goes from 203 to 23, so class 40 (28) is now the most common class; the 8 never-produced classes are unchanged.
  The n = 9 pilot figures were redrawn with these counts. n9_more figures:
  `$RESULTS/plots/seed/seed_yield_Qwen3-8B_n9_T1_on_n9_more_reference_{boards,yield}.png`.
