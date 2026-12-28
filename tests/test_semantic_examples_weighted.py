from fractions import Fraction

import numpy as np
import pytest

from research.semantic_examples.weighted import (
    adjacency, conflicts, constraints, construct, enumerate_tables, repair, solve,
    synchronous_exact,
)


def test_lift_vs_independent_table_enumeration():
    rng = np.random.default_rng(130416)
    for n in range(3, 8):
        exact = constraints([frozenset({j}) for j in range(n)])
        for k in range(32):
            weights = rng.integers(1, 21, size=n)
            pi = weights/weights.sum()
            m = k%4+1
            sets = [frozenset(map(int,rng.choice(2*n, size=rng.integers(1,5), replace=False)))
                    for _ in range(n)]
            family = constraints(sets)
            for alpha in (.01, .25):
                result = solve(pi, family, m, alpha)
                assert abs(result.lower-enumerate_tables(pi, family, m, alpha)) < 1e-8
                q = enumerate_tables(pi, exact, m, alpha, common=True)
                assert abs(q-synchronous_exact(pi,m,alpha)) < 1e-8


def test_fano_counterexample():
    fano = [frozenset((d,(i+t)%7) for t in (0,1,3)) for d in range(2) for i in range(7)]
    matrix = constraints(fano)
    pi = np.full(14, 1/14)
    assert solve(pi, matrix, 3, 9/14).lower == pytest.approx(1.)
    assert enumerate_tables(pi, matrix, 3, 9/14) == pytest.approx(2/3)


def test_numerical_repair_removes_duplicates_preserves_law():
    matrix = constraints([frozenset({x}) for x in range(8)])
    table = np.repeat(np.arange(8),4).reshape(8,4)
    adjacent = adjacency(matrix)
    assert len(conflicts(table, adjacent)[0]) == 8
    swaps = repair(table, adjacent, np.random.default_rng(130416))
    assert 0 < swaps <= 8*6
    assert not len(conflicts(table, adjacent)[0])
    np.testing.assert_array_equal(np.bincount(table.reshape(-1)), np.full(8,4))


def test_quantized_law_and_canonical_neighborhoods():
    matrix = constraints([frozenset((x, (x+1)%16)) for x in range(16)])
    weights = np.arange(1,17,dtype=np.int64)
    pi = weights/weights.sum()
    result = solve(pi, matrix, 4, .125)
    board, report = construct(matrix, weights, result, 4, Fraction(1,8), 128, 9)
    assert board.shape == (128,4)
    assert report["max_rows"] <= 16
    assert report["max_neighborhood"] <= 64
    for row in board:
        active = row[row>=0]
        assert len(active) == len(set(active))
        obs = matrix[:, active].sum(axis=1)
        assert np.max(np.asarray(obs)) <= 1


def test_synchronous_matters():
    pi = np.array([.999,.001])
    matrix = constraints([frozenset([0]),frozenset([1])])
    q = solve(pi, matrix, 2, .01).lower
    both = synchronous_exact(pi, 2, .01)
    assert q == pytest.approx(.006)
    assert both == pytest.approx(.002)
    assert both == pytest.approx(enumerate_tables(pi, matrix, 2, .01, common=True))
