"""Independent combinatorial and Gaussian checks of H5e."""

from itertools import combinations
from fractions import Fraction
import math

import numpy as np
import pytest

from wassermark.assignment import Plan
from wassermark.linear import (
    estimate_moment, matched_samples, normalize_weights, power_upper, score,
    slot_probabilities, weights, weights_from_moment,
)
from wassermark.smooth import smooth_covariance, smooth_log


def test_marginal_slot_probabilities():
    for n in range(2, 9):
        for m in range(2, n + 1):
            expected = np.zeros((m, n))
            for cols in combinations(range(n), m):
                expected[np.arange(m), cols] += 1
            expected /= math.comb(n, m)
            p = slot_probabilities(m, n)
            np.testing.assert_allclose(p, expected, atol=1e-14)
            np.testing.assert_allclose(p.sum(axis=0), m / n)
            np.testing.assert_allclose(p.sum(axis=1), 1.0)
            assert not p.flags.writeable


def test_compacted_diagonal_factor_from_full_table():
    for n in (8, 12, 16):
        for m in range(2, n + 1):
            p = slot_probabilities(m, n)
            mean_in_units_of_correct_path = (p - p.mean(axis=0)) / (m - 1)
            assert np.trace(mean_in_units_of_correct_path) == pytest.approx(m / (n * (n - m + 1)))
            w = weights(m, n)
            assert np.sum(w * w) == pytest.approx((m - 1) / m)
            np.testing.assert_allclose(w.sum(axis=0), 0.0, atol=1e-12)
            assert np.linalg.norm(p - p.mean(axis=0)) <= math.sqrt(m - 1) + 1e-12


def test_closed_form_for_deletion_efficiency():
    for n in range(2, 33):
        for m in range(2, n + 1):
            d = n - m
            exact = Fraction(m, m - 1) * (
                Fraction(math.comb(2 * n, n), math.comb(2 * m, m) * (2 * d + 1) * math.comb(2 * d, d))
                - Fraction(1, n)
            )
            p = slot_probabilities(m, n)
            empirical = np.sum((p - p.mean(axis=0)) ** 2) / (m - 1)
            assert abs(float(exact) - empirical) < 1e-12
            if (n, m) == (12, 9):
                assert exact == Fraction(777, 2200)
            if n <= 8:
                # Directly count equal ranks of two independent subsets.
                subsets = np.array(list(combinations(range(n), m)))
                count = int((subsets[:, None, :] == subsets[None, :, :]).sum())
                mean = Fraction(count, len(subsets) ** 2)
                assert exact == (mean - Fraction(m, n)) / (m - 1)


def test_agrees_with_diagonal_if_nothing_was_deleted():
    x = np.random.default_rng(535).standard_normal((2, 3, 12, 12))
    x -= x.mean(axis=-2, keepdims=True)
    target = np.trace(x, axis1=-2, axis2=-1) / math.sqrt(12)
    np.testing.assert_allclose(score(x), target, atol=1e-12)
    assert score(x[1, 0]) == pytest.approx(target[1, 0])


def test_first_order_limit_of_single_length_alignment():
    rng = np.random.default_rng(494)
    step = 1e-5
    plan = Plan(tau=step, extra_skips=0)
    for m, n in ((3, 8), (9, 12), (12, 12), (12, 16)):
        x = rng.normal(size=(4, m, n))
        derivative = (smooth_log(x, "iid", plan) - smooth_log(-x, "iid", plan)) / (2 * step)
        expected = np.einsum("bij,ij->b", x, slot_probabilities(m, n))
        np.testing.assert_allclose(derivative, expected, rtol=0.0, atol=1e-6)


def test_ma1_moment_reversal_and_unit_variance():
    n = 8
    d = estimate_moment(n, "ma1", draws=700, seed=35897)
    np.testing.assert_allclose(d, d[::-1, ::-1])
    np.testing.assert_allclose(d.sum(axis=0), 0, atol=1e-10)
    a = np.concatenate(list(matched_samples(n, "ma1", draws=70, seed=35897, chunk=19)))
    b = np.concatenate(list(matched_samples(n, "ma1", draws=70, seed=35897, chunk=24)))
    np.testing.assert_allclose(a, b)
    c = smooth_covariance(n, "ma1")
    for m in (6, 8):
        w = weights_from_moment(m, "ma1", d)
        cov = (np.eye(m) - 1 / m) / (1 - 1 / m)
        assert w.ravel() @ np.kron(cov, c) @ w.ravel() == pytest.approx(1.0)
        v = slot_probabilities(m, n) @ d
        # The maximized mean z is the whitened norm of the mean.
        v -= v.mean(axis=0)
        delta = math.sqrt((1 - 1 / m) * np.sum(v * np.linalg.solve(c, v.T).T))
        assert np.sum(v * w) == pytest.approx(delta)


def test_borell_limit_for_two_rows():
    # At m=2 the two Gaussian tail probabilities at alpha=1/2
    # reduce to a known quadrant probability.
    for rho in (0, 0.01, 0.25, 0.5, 0.9, 0.99, 1):
        assert power_upper(2, 0.5, rho) == pytest.approx(
            0.5 + math.asin(rho) / math.pi, abs=1e-9
        )
    for m in (2, 6, 9, 12, 16):
        values = [power_upper(m, 0.001, rho) for rho in (0, 0.25, 0.5, 0.75, 1)]
        assert values[0] == 0.001
        assert values[-1] == pytest.approx(min(1.0, 0.001 * math.factorial(m)))
        assert min(np.diff(values)) >= -1e-9


def test_invalid_inputs():
    with pytest.raises(ValueError):
        score(np.ones((4, 3)))
    with pytest.raises(ValueError):
        score(np.full((3, 4), np.nan))
    with pytest.raises(ValueError):
        weights(3, 4, "step")
    with pytest.raises(ValueError):
        normalize_weights(np.ones((3, 4)), np.eye(4))
    with pytest.raises(ValueError):
        power_upper(9, 1.0, 0.5)
