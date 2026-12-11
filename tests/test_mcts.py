"""Tree bookkeeping and the uniform selection policy."""
import numpy as np
import pytest

from nqueens.mcts import Tree, UniformSelector, make_selector
from nqueens.queens import BOARD, SOLUTION


def test_expand_bookkeeping():
    t = Tree(4)
    a, new = t.expand(t.root, (1, 2, 3, 4), step=0)
    assert new and a.status == BOARD and a.n_conflicts == 6 and a.first_parent is t.root and a.depth == 1
    b, new = t.expand(a, (2, 4, 1, 3), step=1)
    assert new and b.status == SOLUTION and b.first_parent is a and b.depth == 2 and b.first_step == 1
    b2, new = t.expand(t.root, (2, 4, 1, 3), step=2)        # seen again from the root: same node, first parent kept
    assert b2 is b and not new and b.first_parent is a and b.depth == 2 and b.n_proposed == 2
    none, new = t.expand(b, None, step=3)                   # malformed: counted on the parent, no node
    assert none is None and not new
    assert len(t) == 2 and t.n_solutions == 1 and t.solutions() == [(2, 4, 1, 3)]
    assert t.root.n_expanded == 2 and a.n_expanded == 1 and b.n_expanded == 1 and b.n_malformed == 1
    assert t.root.children == {(1, 2, 3, 4): 1, (2, 4, 1, 3): 1} and a.children == {(2, 4, 1, 3): 1}
    c, new = t.expand(b, (2, 4, 1, 3), step=4)              # a copy of the example: self-edge, not new
    assert c is b and not new and b.children[(2, 4, 1, 3)] == 1


def test_uniform_selector_includes_root():
    t = Tree(4)
    sel = UniformSelector()
    rng = np.random.default_rng(0)
    assert all(sel.select(t, rng) is t.root for _ in range(10))   # empty tree: always the root
    for i, b in enumerate([(1, 2, 3, 4), (2, 4, 1, 3), (3, 1, 4, 2)]):
        t.expand(t.root, b, i)
    picks = [sel.select(t, rng) for _ in range(40000)]
    freq = np.array([sum(p is nd for p in picks) for nd in [t.root, *t.order]]) / len(picks)
    assert np.allclose(freq, 0.25, atol=0.01)


def test_uniform_selector_reproducible():
    t = Tree(4)
    for i, b in enumerate([(1, 2, 3, 4), (2, 4, 1, 3), (3, 1, 4, 2)]):
        t.expand(t.root, b, i)
    sel = UniformSelector()
    a = [sel.select(t, np.random.default_rng(7)).board for _ in range(5)]
    r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
    assert [sel.select(t, r1).board for _ in range(50)] == [sel.select(t, r2).board for _ in range(50)]
    assert len(set(a)) == 1


def test_make_selector():
    assert isinstance(make_selector({"selection_policy": "uniform"}), UniformSelector)
    assert isinstance(make_selector({}), UniformSelector)
    with pytest.raises(ValueError):
        make_selector({"selection_policy": "uct"})
