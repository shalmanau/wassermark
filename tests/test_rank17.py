"""Independent, unpruned rank calculations for the service book."""

from itertools import chain, permutations
from math import factorial

import numpy as np
import pytest

from wassermark.fractional import position_map
from wassermark.live_mark import _assignment
from wassermark.rank17 import ranks_for_book


LENGTHS = (8, 9, 10, 11, 12)


def orders(rows):
    return np.fromiter(
        chain.from_iterable(permutations(rows)), dtype=np.int16,
        count=len(rows) * factorial(len(rows)),
    ).reshape(-1, len(rows))


def reference(x, g):
    """Use a Gram eigendecomposition, then enumerate every comparison."""
    m = len(x)
    a = x.astype(float) / np.linalg.norm(x.astype(float), axis=1, keepdims=True)
    s, v = np.linalg.eigh(a @ a.T)
    u = (v / np.sqrt(s)) @ v.T @ a
    c = position_map(m, 6)
    c -= c.mean(axis=0)
    cost = c @ g @ u.T
    cutoff = np.trace(cost) - 1e-10
    ij = np.arange(m)
    if m <= 9:
        total = factorial(m)
        count = 0
        # The reference visits all full permutations, including the identity.
        all_orders = orders(ij)
        for start in range(0, total, 8192):
            scores = cost[ij, all_orders[start:start+8192]].sum(axis=1)
            count += int(np.count_nonzero(scores >= cutoff))
    else:
        left, right = ij[::2], ij[1::2]
        total, count = 0, 0
        pairs = [(left, right)] + ([(right, left)] if m % 2 == 0 else [])
        for a, b in pairs:
            s = cost[left, orders(a)].sum(axis=1)
            t = cost[right, orders(b)].sum(axis=1)
            # Compare the complete Cartesian product with no partial pruning.
            scores = s[:, None] + t[None, :]
            total += scores.size
            count += int(np.count_nonzero(scores >= cutoff))
    return min(1., 17 * count / total)


@pytest.mark.parametrize("m", LENGTHS)
def test_independent_comparison_and_early_decisions(m):
    rng = np.random.default_rng(4113+m)
    x = rng.normal(size=(m, 32)).astype(np.float32)
    book = rng.normal(size=(17, 6, 32))
    y = x[_assignment(x, book).orders[3]]
    for data in (x, y):
        p, full = ranks_for_book(data, book)
        assert p.dtype == np.float64 and full.dtype == np.bool_
        assert p.shape == full.shape == (17,)
        assert np.all(p[~full] == 1.)
        assert np.all((0 < p) & (p <= 1))
        for k in (0, 3, 10, 16):
            expected = reference(data, book[k])
            if full[k]:
                assert p[k] == pytest.approx(expected, abs=1e-14)
            else:
                assert expected > .01
        if data is y:
            assert p[3] <= .001 and full[3]


@pytest.mark.parametrize("m", LENGTHS)
def test_sender_receiver_ties_and_repeats(m):
    rng = np.random.default_rng(813+m)
    x = rng.normal(size=(m, 35))
    book = rng.normal(size=(17, 6, 35))
    sent = _assignment(x, book).orders
    for k in range(17):
        p, full = ranks_for_book(x[sent[k]], book)
        assert p[k] <= .001 and full[k]
        assert p[k] == p.min()
    book[16] = book[3]
    target = x[sent[3]]
    p, full = ranks_for_book(target, book)
    assert p[3] == p[16] == p.min()
    assert full[3] and full[16]
    assert np.count_nonzero(p == p.min()) >= 2
    # Tied permutations within a direction count against detecting a message.
    p, full = ranks_for_book(x, np.zeros_like(book))
    assert np.all(full) and np.all(p == 1.)
    p, full = ranks_for_book(target, book)
    perm = rng.permutation(m)
    second = x[perm][_assignment(x[perm], book).orders[3]]
    np.testing.assert_array_equal(target, second)
    values, flags = ranks_for_book(second, book)
    np.testing.assert_array_equal(p, values)
    np.testing.assert_array_equal(full, flags)


def test_invalid_inputs():
    x = np.eye(12)
    book = np.zeros((17, 6, 12))
    for bad_x in (x[:7], x.reshape(-1), np.ones_like(x), x * np.nan):
        with pytest.raises(ValueError):
            ranks_for_book(bad_x, book)
    for bad_book in (book[1:], book[:, 1:], book[..., 1:], book * np.nan):
        with pytest.raises(ValueError):
            ranks_for_book(x, bad_book)
