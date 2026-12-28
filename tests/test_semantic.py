from itertools import permutations
from math import factorial

import numpy as np
import pytest

from wassermark.semantic import (
    detect_order,
    inversion_pvalue,
    order_key,
    order_projection,
    positional_z,
    watermark_order,
)


def test_mahonian_exhaustive():
    for n in range(1, 8):
        counts = np.zeros(n * (n - 1) // 2 + 1, dtype=int)
        for perm in permutations(range(n)):
            counts[sum(a > b for i, a in enumerate(perm) for b in perm[i + 1:])] += 1
        table = [inversion_pvalue(n, j) for j in range(len(counts))]
        assert np.array_equal(table, counts.cumsum() / factorial(n))
    assert inversion_pvalue(6, 0) > 0.001 > inversion_pvalue(7, 0)
    assert inversion_pvalue(10, 45) == 1
    for args in [(0, 0), (3, -1), (3, 4)]:
        with pytest.raises(ValueError):
            inversion_pvalue(*args)


@pytest.mark.parametrize("n,d", [(2, 1), (7, 10), (12, 11), (16, 384)])
def test_whitened_geometry(n, d):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, d))
    g = order_key(2027, d)
    s, ratio = order_projection(x, g)
    assert s is not None and 0 < ratio <= 1
    perm = rng.permutation(n)
    sp, _ = order_projection(x[perm], g)
    assert np.allclose(sp, s[perm], atol=1e-9)
    b = np.column_stack([order_projection(x, direction)[0] for direction in np.eye(d)])
    assert np.max(np.abs(b @ b.T - (np.eye(n) - 1 / n))) < 1e-8
    assert np.allclose(b @ g, s)
    indices = watermark_order(x, g)
    assert np.array_equal(np.sort(indices), np.arange(n))
    assert np.array_equal(perm[watermark_order(x[perm], g)], indices)
    detected = detect_order(x[indices], g)
    assert detected.valid and detected.inversions == 0 and detected.n == n
    assert detected.pvalue == 1 / factorial(n)
    assert detect_order(x[indices[::-1]], g).pvalue == 1


@pytest.mark.parametrize("n,d", [(0, 6), (1, 6), (4, 2), (7, 12)])
def test_abstain(n, d):
    x = np.random.default_rng(42).normal(size=(n, d))
    if n == 7:
        x[0] = x[1]
    g = order_key(2027, d)
    detected = detect_order(x, g)
    assert not detected.valid and detected.pvalue == 1
    assert np.array_equal(watermark_order(x, g), np.arange(n))


def test_raw_projection_stays_sorted_after_deletion():
    x = np.random.default_rng(42).normal(size=(14, 384))
    g = order_key(2027, 384)
    ordered = x[watermark_order(x, g, whiten=False)]
    assert detect_order(ordered[1::2], g, whiten=False).inversions == 0
    assert positional_z(ordered, g) > 0
    assert np.isclose(positional_z(ordered[::-1], g), -positional_z(ordered, g))


def test_bad_input_and_ties():
    g = np.array([1.0, 0.0])
    x = np.array([[0, -1], [0, 1]])
    assert not detect_order(x, g).valid
    assert not detect_order(x, g, whiten=False).valid
    assert not detect_order(np.full((2, 2), 0.1), g).valid
    with pytest.raises(ValueError):
        detect_order(x, np.ones(3))
    with pytest.raises(ValueError):
        detect_order(x, np.zeros(2))
    with pytest.raises(ValueError):
        detect_order([[np.nan, 0]], g)
    with pytest.raises(ValueError):
        detect_order(x, g, rcond=0)
