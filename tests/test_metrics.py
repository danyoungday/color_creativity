import numpy as np

from color_creativity.metrics import (concept_fluency, concept_ids, decile_ratio, discovery_outdegree, fluency, gini,
                                      mean_ci, word_edit_distance)


def test_fluency_with_horizon():
    d = np.array([[0, 5, -1, 9], [-1, -1, 2, 3]])
    np.testing.assert_array_equal(fluency(d), [3, 2])
    np.testing.assert_array_equal(fluency(d, t=6), [2, 2])


def test_decile_ratio_and_gini():
    assert decile_ratio(np.arange(1, 11)) == 0.1
    assert decile_ratio(np.ones(30)) == 1.0
    assert decile_ratio(np.array([0, 0, 2, 2])) == 1.0  # zeros (never found) are excluded
    assert gini(np.ones(10)) == 0.0
    assert abs(gini(np.array([0, 0, 0, 1])) - 0.75) < 1e-12


def test_discovery_outdegree():
    # 3 names; run 0: name0 from root, name1 from row 1 (name0), name2 from row 1; run 1: only name2 from root.
    parent = np.array([[0, 1, 1], [-1, -1, 0]])
    np.testing.assert_array_equal(discovery_outdegree(parent, 3), [[2, 0, 0], [0, 0, 0]])


def test_word_edit_distance_and_concepts():
    assert word_edit_distance("light blue", "light green") == 1
    assert word_edit_distance("blue", "light blue") == 1
    assert word_edit_distance("blue/green", "blue green") == 0
    cid, n = concept_ids(["blue green", "blue/green", "bluegreen", "green blue", "teal"])
    assert n == 3 and cid[0] == cid[1] == cid[2] != cid[3]
    d = np.array([[0, 1, -1, -1, 3]])
    np.testing.assert_array_equal(concept_fluency(d, cid, n), [2])


def test_mean_ci():
    m, lo, hi = mean_ci(np.array([[1.0, 2.0, 3.0, 4.0]]))
    assert m[0] == 2.5 and lo[0] < 2.5 < hi[0]
