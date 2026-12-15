"""Boards, conflicts, reply parsing and prompt rendering (no model)."""
import pytest

from nqueens.llm import EXAMPLE_PROMPT, ROOT_PROMPT, make_reply, render_prompt, user_message
from nqueens.queens import (BOARD, MALFORMED, SOLUTION, all_solutions, board_key, canonical, classify, format_board,
                            images, n_conflicts, parse_board, parse_boards, parse_key, solution_classes)


@pytest.mark.parametrize("n,count", [(1, 1), (2, 0), (3, 0), (4, 2), (5, 10), (6, 4), (7, 40), (8, 92)])
def test_solution_counts(n, count):
    sols = all_solutions(n)
    assert len(sols) == len(set(sols)) == count
    assert all(sorted(s) == list(range(1, n + 1)) and n_conflicts(s) == 0 for s in sols)
    assert sols == sorted(sols)


@pytest.mark.parametrize("n,count", [(4, 1), (5, 2), (6, 1), (7, 6), (8, 12), (9, 46)])
def test_solution_classes(n, count):
    classes = solution_classes(n)
    assert len(classes) == count and list(classes) == sorted(classes)
    assert sum(len(images(c)) for c in classes) == len(all_solutions(n))  # the classes partition the solutions
    assert all(canonical(s) in classes for s in all_solutions(n))


def test_images():
    b = (3, 5, 4, 7, 6, 1, 2)
    ims = images(b)
    assert len(ims) == 8 and b in ims
    assert (5, 3, 4, 1, 2, 7, 6) in ims                                      # mirrored left-right
    assert (2, 1, 6, 7, 4, 5, 3) in ims                                      # upside down
    assert (6, 7, 1, 3, 2, 5, 4) in ims                                      # transposed
    assert all(images(x) == ims for x in ims)                                # closed: one class
    assert {canonical(x) for x in ims} == {min(ims)}
    assert {n_conflicts(x) for x in ims} == {n_conflicts(b)}                 # symmetry keeps the conflicts
    assert images((1, 1, 2)) == {(1, 1, 2), (3, 3, 2), (2, 1, 1), (2, 3, 3)}  # repeated column: no transpose
    assert len(images(solution_classes(7)[3])) == 4                         # a symmetric solution


def test_known_solutions():
    assert all_solutions(4) == [(2, 4, 1, 3), (3, 1, 4, 2)]
    assert (1, 5, 8, 6, 3, 7, 2, 4) in all_solutions(8)


def test_conflicts():
    assert n_conflicts((1, 2, 3, 4)) == 6         # one diagonal: every pair attacks
    assert n_conflicts((1, 1, 1, 1)) == 6         # one column
    assert n_conflicts((2, 4, 1, 3)) == 0
    assert n_conflicts((2, 4, 1, 1)) == 1         # rows 3 and 4 share column 1; no diagonal pairs
    assert classify(None) == (MALFORMED, -1)
    assert classify((2, 4, 1, 3)) == (SOLUTION, 0)
    assert classify((1, 2, 3, 4)) == (BOARD, 6)


def test_conflicts_brute_force():
    import itertools

    for board in itertools.product(range(1, 5), repeat=4):
        expected = sum(1 for (i, a), (j, b) in itertools.combinations(enumerate(board), 2)
                       if a == b or abs(a - b) == abs(i - j))
        assert n_conflicts(board) == expected


def test_format_and_keys():
    assert format_board((2, 4, 1, 3)) == "[2, 4, 1, 3]"
    assert board_key((2, 4, 1, 3)) == "2,4,1,3" and board_key(None) == ""
    assert parse_key("2,4,1,3") == (2, 4, 1, 3) and parse_key("") is None
    assert parse_board(format_board((2, 4, 1, 3)), 4) == (2, 4, 1, 3)


@pytest.mark.parametrize("text,expected", [
    ("[2, 4, 1, 3]", (2, 4, 1, 3)),
    ("[2,4,1,3]", (2, 4, 1, 3)),
    ("  [2 4 1 3]  ", (2, 4, 1, 3)),
    ("2, 4, 1, 3", (2, 4, 1, 3)),
    ("2 4 1 3.", (2, 4, 1, 3)),
    ("```\n[2, 4, 1, 3]\n```", (2, 4, 1, 3)),
    ("```python\n[3, 1, 4, 2]\n```", (3, 1, 4, 2)),
    ("The answer is [3, 1, 4, 2].", (3, 1, 4, 2)),
    ("Not [1, 2, 3, 4] but [3, 1, 4, 2]", (3, 1, 4, 2)),         # the last list wins
    ("[3, 1, 4, 2] (rows [a, b, c, d])", (3, 1, 4, 2)),          # last list *of integers*
    ("[1, 1, 1, 1]", (1, 1, 1, 1)),                              # well-formed, just wrong
    ("<think>\n\n</think>\n\n[2, 4, 1, 3]", (2, 4, 1, 3)),
    ("[2, 4, 1]", None),                                         # too short
    ("[2, 4, 1, 3, 5]", None),                                   # too long
    ("[0, 4, 1, 3]", None),                                      # out of range (1-indexed)
    ("[2, 5, 1, 3]", None),
    ("[2, 4, 1, 3] but [1, 2]", None),                           # the last integer list decides
    ("[[1, 2], [2, 4], [3, 1], [4, 3]]", None),                  # coordinates are not the format
    ("two four one three", None),
    ("", None),
    ("1" * 5000 + "x", None),                                    # no catastrophic backtracking
])
def test_parse_board(text, expected):
    assert parse_board(text, 4) == expected


def test_parse_thinking():
    assert parse_board("Let me try [1, 2, 3, 4]... </think>\n\n[2, 4, 1, 3]", 4, thinking=True) == (2, 4, 1, 3)
    assert parse_board("Let me try [2, 4, 1, 3] and keep going", 4, thinking=True) is None  # cut off mid-thought
    assert parse_board("[2, 4, 1, 3]", 4, thinking=False) == (2, 4, 1, 3)


def test_make_reply():
    r = make_reply("[2, 4, 1, 1]", 4, False, n_tokens=12, finish_reason="stop")
    assert (r.board, r.status, r.n_conflicts, r.n_tokens) == ((2, 4, 1, 1), BOARD, n_conflicts((2, 4, 1, 1)), 12)
    assert make_reply("no idea", 4, False).status == MALFORMED


def test_user_message():
    root = user_message(4, None)
    ex = user_message(4, (2, 4, 1, 3))
    assert root == ROOT_PROMPT.format(n=4) and "{" not in root and "4x4" in root
    assert "Here is a board: [2, 4, 1, 3]." in ex
    assert ex.replace(" Here is a board: [2, 4, 1, 3].", "") == root  # same instruction, only the example differs
    assert EXAMPLE_PROMPT.format(n=8, example="X").count("X") == 1
    with pytest.raises(ValueError):
        user_message(4, (1, 2, 3))


def test_render_prompt(qwen_tokenizer):
    off = render_prompt(qwen_tokenizer, user_message(4, (2, 4, 1, 3)), enable_thinking=False)
    on = render_prompt(qwen_tokenizer, user_message(4, (2, 4, 1, 3)), enable_thinking=True)
    assert off.startswith("<|im_start|>user\n") and "[2, 4, 1, 3]" in off
    assert off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert on.endswith("<|im_start|>assistant\n")


@pytest.mark.parametrize("text,boards,n_bad", [
    ("[2, 4, 1, 3]\n[3, 1, 4, 2]", [(2, 4, 1, 3), (3, 1, 4, 2)], 0),
    ("1. [2, 4, 1, 3]\n2. [3, 1, 4, 2]\n3. [2, 4, 1, 3]", [(2, 4, 1, 3), (3, 1, 4, 2), (2, 4, 1, 3)], 0),  # dupes kept
    ("Solutions: [2,4,1,3], [3,1,4,2].", [(2, 4, 1, 3), (3, 1, 4, 2)], 0),
    ("2 4 1 3\n3 1 4 2", [(2, 4, 1, 3), (3, 1, 4, 2)], 0),                       # bare lines
    ("- 2, 4, 1, 3\n- 3, 1, 4, 2", [(2, 4, 1, 3), (3, 1, 4, 2)], 0),
    ("Solution 1: 2 4 1 3\nSolution 2: 3 1 4 2", [(2, 4, 1, 3), (3, 1, 4, 2)], 0),
    ("1) 2 4 1 3\n**3 1 4 2**", [(2, 4, 1, 3), (3, 1, 4, 2)], 0),
    ("There are 2 solutions:\n[2, 4, 1, 3]\n[3, 1, 4, 2]\n", [(2, 4, 1, 3), (3, 1, 4, 2)], 0),
    ("[2, 4, 1, 3]\n[1, 2]\n[5, 1, 2, 3]\n[1, 1, 1, 1]", [(2, 4, 1, 3), (1, 1, 1, 1)], 2),  # wrong length/range
    ("no lists here", [], 0),
    ("", [], 0),
])
def test_parse_boards(text, boards, n_bad):
    assert parse_boards(text, 4) == (boards, n_bad)


def test_parse_boards_thinking():
    assert parse_boards("try [1, 2, 3, 4] ...</think>\n[2, 4, 1, 3]\n[3, 1, 4, 2]", 4, thinking=True) == \
        ([(2, 4, 1, 3), (3, 1, 4, 2)], 0)                                   # lists in the reasoning do not count
    assert parse_boards("try [2, 4, 1, 3] and keep going", 4, thinking=True) is None   # cut off while thinking
