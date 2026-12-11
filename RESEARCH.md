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
| Exploitation | the same text with "Here is an example: [c1, ..., cn]." before "Reply with only ..."; the prompt does not say the example is correct |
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
