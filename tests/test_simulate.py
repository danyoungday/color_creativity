import numpy as np
import pytest

from color_creativity.simulate import POLICIES, build_cdf, n_explore_for, run_reference, simulate_condition
from conftest import synthetic_probs

K = 25


@pytest.fixture(scope="module")
def cdf():
    p, off = synthetic_probs(K, seed=1)
    return build_cdf(p, off)


def test_cdf_and_explore_counts(cdf):
    assert np.all(np.diff(cdf, axis=1) >= 0) and np.all(cdf[:, -1] == 1.0)
    assert [n_explore_for(e, 100) for e in (0, 0.01, 0.25, 1.0)] == [1, 1, 25, 100]
    assert n_explore_for(0.3, 10) == 3 and n_explore_for(0.333, 10) == 4


@pytest.mark.parametrize("policy", list(POLICIES.values()))
@pytest.mark.parametrize("e", [0.0, 0.3, 1.0])
def test_numba_matches_reference(cdf, policy, e):
    budget, seeds = 300, np.arange(5, dtype=np.uint64)
    res = simulate_condition(cdf, seeds, e, budget, policy, patience=3, spe=2, n_trace=5, n_threads=2)
    edges = np.zeros_like(res["edges"])
    for i, s in enumerate(seeds):
        ref = run_reference(cdf, int(s), n_explore_for(e, budget), budget, policy, patience=3, spe=2)
        np.testing.assert_array_equal(res["disc_step"][i], ref["disc_step"])
        np.testing.assert_array_equal(res["disc_parent"][i], ref["disc_parent"])
        np.testing.assert_array_equal(res["n_exp"][i], ref["n_exp"])
        np.testing.assert_array_equal(res["trace_row"][i], ref["trace_row"])
        np.testing.assert_array_equal(res["trace_out"][i], ref["trace_out"])
        assert (res["n_off"][i], res["n_copy"][i], res["n_fallback"][i]) == (ref["n_off"], ref["n_copy"],
                                                                              ref["n_fallback"])
        edges += ref["edges"]
    np.testing.assert_array_equal(res["edges"], edges)


@pytest.mark.parametrize("e", [0.0, 0.1, 0.5, 1.0])
def test_budget_accounting(cdf, e):
    budget = 500
    res = simulate_condition(cdf, np.arange(20, dtype=np.uint64), e, budget, POLICIES["uniform"], n_threads=4)
    assert np.all(res["n_exp"].sum(axis=1) == budget)
    assert np.all(res["n_exp"][:, 0] == n_explore_for(e, budget) + res["n_fallback"])
    assert res["edges"].sum() == 20 * budget - res["n_off"].sum()


def test_paired_seeds_share_draws_across_e(cdf):
    seeds = np.arange(10, dtype=np.uint64)
    a = simulate_condition(cdf, seeds, 0.2, 400, 0, n_trace=10, n_threads=2)
    b = simulate_condition(cdf, seeds, 0.6, 400, 0, n_trace=10, n_threads=2)
    n = n_explore_for(0.2, 400)
    np.testing.assert_array_equal(a["trace_out"][:, :n], b["trace_out"][:, :n])  # same root rolls
    assert not np.array_equal(a["trace_out"][0], a["trace_out"][1])                # seeds differ


def test_pure_exploration_matches_closed_form(cdf):
    p, off = synthetic_probs(K, seed=1)
    budget, n = 30, 4000
    res = simulate_condition(cdf, np.arange(n, dtype=np.uint64), 1.0, budget, 0, n_threads=4)
    f = (res["disc_step"] >= 0).sum(axis=1)
    expected = (1 - (1 - p[0]) ** budget).sum()
    assert abs(f.mean() - expected) < 4 * f.std() / np.sqrt(n), (f.mean(), expected)


def test_least_expanded_balances_attention():
    p, off = synthetic_probs(K, seed=2)
    p[1:] = 0.0  # exploitation finds nothing new, so the found set is fixed after exploring
    off[1:] = 1.0
    res = simulate_condition(build_cdf(p, off), np.arange(8, dtype=np.uint64), 0.1, 400, POLICIES["least_expanded"])
    for i in range(8):
        found = np.flatnonzero(res["disc_step"][i] >= 0)
        counts = res["n_exp"][i][found + 1]
        assert counts.max() - counts.min() <= 1


def test_recent_starts_from_newest_and_fallback():
    p, off = synthetic_probs(K, seed=3)
    cdf = build_cdf(p, off)
    res = simulate_condition(cdf, np.arange(4, dtype=np.uint64), 0.2, 200, POLICIES["recent"], n_trace=4)
    n = n_explore_for(0.2, 200)
    for i in range(4):
        found_by_n = res["disc_step"][i][(res["disc_step"][i] >= 0) & (res["disc_step"][i] < n)]
        newest = int(np.argmax(np.where((res["disc_step"][i] >= 0) & (res["disc_step"][i] < n),
                                        res["disc_step"][i], -1)))
        if len(found_by_n):
            assert res["trace_row"][i][n] == newest + 1
    p0, off0 = p.copy(), off.copy()
    p0[0], off0[0] = 0.0, 1.0  # the root never names an xkcd color
    res = simulate_condition(build_cdf(p0, off0), np.arange(3, dtype=np.uint64), 0.1, 100, 0)
    assert np.all(res["n_fallback"] == 100 - n_explore_for(0.1, 100))
    assert np.all(res["disc_step"] < 0)
