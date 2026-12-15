"""n-queens boards: enumeration, conflict counting, reply parsing.

A board is a 1-indexed tuple: board[i] is the column (1..n) of the queen in row i + 1. One queen per row is built
into the format, so only columns and diagonals can conflict. The model sees boards as "[2, 4, 1, 3]".

A reply is well-formed when it gives exactly n integers, each in 1..n (repeated columns are allowed; they count as
conflicts). Well-formed boards with no conflicts are solutions.

Symmetry classes: a board's rotations and reflections (`images`) have the same number of conflicts, so a class of
solutions is one idea seen from 8 sides (4 for the few symmetric boards). `canonical` (the lexicographically
smallest image) names a class; `solution_classes(n)` lists them (1, 2, 1, 6, 12, 46, 92 for n = 4..10).
"""
import functools
import re

SOLUTION, BOARD, MALFORMED = "solution", "board", "malformed"

_LIST = re.compile(r"\[([^\[\]]*)\]")
_INT_SEQ = re.compile(r"^-?\d+(?:(?:\s*,\s*|\s+)-?\d+)*\s*,?$")  # integers separated by commas or spaces


def all_solutions(n: int) -> list[tuple[int, ...]]:
    """Every solution, in lexicographic order (counts 1, 0, 0, 2, 10, 4, 40, 92, 352, 724 for n = 1..10)."""
    out, cols = [], []
    used, diag, anti = set(), set(), set()

    def place(row: int):
        if row == n:
            out.append(tuple(cols))
            return
        for c in range(1, n + 1):
            if c in used or row - c in diag or row + c in anti:
                continue
            used.add(c), diag.add(row - c), anti.add(row + c), cols.append(c)
            place(row + 1)
            used.discard(c), diag.discard(row - c), anti.discard(row + c), cols.pop()

    place(0)
    return out


def n_conflicts(board) -> int:
    """Attacking pairs of queens: same column or same diagonal."""
    k = 0
    for i in range(len(board)):
        for j in range(i + 1, len(board)):
            if board[i] == board[j] or abs(board[i] - board[j]) == j - i:
                k += 1
    return k


def images(board) -> set[tuple[int, ...]]:
    """The board's rotations and reflections (itself included) that can be written as a board: all 8 for a board with
    distinct columns; for one with a repeated column only the 4 that keep one queen per row (mirror left-right,
    upside down, both), since a quarter turn would put two queens in one row."""
    b = tuple(board)
    n = len(b)

    def mirror(p):
        return tuple(n + 1 - c for c in p)

    out = {b, mirror(b), b[::-1], mirror(b[::-1])}
    if len(set(b)) == n:                                    # transpose: queen (row i, col c) -> (row c, col i)
        t = [0] * n
        for i, c in enumerate(b):
            t[c - 1] = i + 1
        t = tuple(t)
        out |= {t, mirror(t), t[::-1], mirror(t[::-1])}
    return out


def canonical(board) -> tuple[int, ...]:
    """The board's symmetry class, named by its lexicographically smallest image."""
    return min(images(board))


@functools.lru_cache(maxsize=None)
def solution_classes(n: int) -> tuple[tuple[int, ...], ...]:
    """The canonical boards of every solution class, sorted; a class's index here is its id."""
    return tuple(sorted({canonical(s) for s in all_solutions(n)}))


def classify(board) -> tuple[str, int]:
    """(status, n_conflicts); n_conflicts is -1 for a malformed reply (board None)."""
    if board is None:
        return MALFORMED, -1
    k = n_conflicts(board)
    return (SOLUTION if k == 0 else BOARD), k


def format_board(board) -> str:
    """How a board is written in prompts: "[2, 4, 1, 3]"."""
    return "[" + ", ".join(str(c) for c in board) + "]"


def board_key(board) -> str:
    """Compact string for tables: "2,4,1,3"; "" for None (the root, or a malformed reply)."""
    return "" if board is None else ",".join(str(c) for c in board)


def parse_key(key: str):
    return None if key == "" else tuple(int(c) for c in key.split(","))


def answer_text(text: str, thinking: bool = False):
    """The part of a reply after the reasoning. With thinking on, a reply with no `</think>` (cut off while
    reasoning) has no answer: None."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    return None if thinking else text.strip()


def _ints(s: str):
    s = s.strip()
    if not s or not _INT_SEQ.match(s):
        return None
    return [int(x) for x in re.split(r"[\s,]+", s) if x]


_LEAD = re.compile(r"^\s*(?:[-*•]|\d+[.):]|solution\s*\d+\s*[:.)-]?)\s*", re.IGNORECASE)  # bullets, "1.", "Solution 2:"


def parse_boards(text: str, n: int, thinking: bool = False):
    """Every board listed in a reply -> (boards, n_bad), or None when there is no answer (thinking cut off).

    boards: the well-formed boards in order of appearance, duplicates kept. The [...] lists of integers count; with
    none, each line that is only integers (after a bullet, "1." or "Solution 1:") counts. n_bad: integer lists of at
    least two numbers that are not boards (wrong length or out of range).
    """
    ans = answer_text(text, thinking)
    if ans is None:
        return None
    lists = [x for x in map(_ints, _LIST.findall(ans)) if x is not None]
    if not lists:
        for line in ans.splitlines():
            x = _ints(_LEAD.sub("", line, count=1).strip().strip("`*_").strip().rstrip(".,;"))
            if x is not None:
                lists.append(x)
    boards, n_bad = [], 0
    for x in lists:
        if len(x) == n and all(1 <= c <= n for c in x):
            boards.append(tuple(x))
        elif len(x) >= 2:
            n_bad += 1
    return boards, n_bad


def parse_board(text: str, n: int, thinking: bool = False):
    """Reply -> board tuple, or None if malformed.

    The last [...] group holding only integers is the answer; with no such group, the whole answer counts if it is
    only integers separated by commas or spaces (code fences and a trailing period are ignored).
    """
    ans = answer_text(text, thinking)
    if ans is None:
        return None
    nums = None
    for group in reversed(_LIST.findall(ans)):
        nums = _ints(group)
        if nums is not None:
            break
    if nums is None:
        nums = _ints(ans.strip("`").strip().rstrip("."))
    if nums is None or len(nums) != n or any(c < 1 or c > n for c in nums):
        return None
    return tuple(nums)
