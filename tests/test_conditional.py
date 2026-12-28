"""H10 checks. No external files or learned parameters."""

from itertools import permutations
from math import factorial

import numpy as np
import pytest
from scipy.special import ndtr

from wassermark.conditional import prepare
from wassermark.fractional import detect, mark, read_rows, represent


@pytest.mark.parametrize("m", range(2, 8))
@pytest.mark.parametrize("geometry", ("U", "R"))
@pytest.mark.parametrize("shape", ("linear", "step"))
def test_group_and_rank(m, geometry, shape):
    rng = np.random.default_rng([665500, m])
    raw = rng.standard_normal((m, 14))
    g = rng.standard_normal((3, 14))
    positions = np.array(list(permutations(range(m))))
    table = prepare(raw, g, geometry=geometry, shape=shape)
    rows = represent(raw, geometry)
    expected = np.array([read_rows(rows[p], g, shape=shape) for p in positions])
    np.testing.assert_allclose(table.score(), expected[0], rtol=0.0, atol=1e-9)
    observed = table.observed[positions]
    got = table.scores(observed)
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-9)
    full = np.mean(expected >= expected[0] - 1e-10)
    assert table.exact_p() == full
    for i in (0, len(positions) // 3, len(positions) - 1):
        cand = observed[i]
        assert table.exact_p(cand) == np.mean(got >= table.cutoff(cand))
        assert table.score(cand) == got[i]
        other = prepare(raw[positions[i]], g, geometry=geometry, shape=shape)
        assert other.score() == table.score(cand)
        assert other.exact_p() == table.exact_p(cand)
    numerators, _ = table._both(observed)
    assert abs(numerators.mean()) < 1e-9
    assert abs(numerators.var() - table.variance_numerator) < 1e-9
    if geometry == "U":
        assert abs(got.var() - table.variance_numerator / table.scale**2) < 1e-9
        assert abs(table.gaussian_p() - ndtr(-got[0] / got.std())) < 1e-9


@pytest.mark.parametrize("m", (6, 9, 12))
@pytest.mark.parametrize("shape", ("linear", "step"))
def test_optimal_order_conditionally(m, shape):
    rng = np.random.default_rng([6655001, m])
    raw = rng.standard_normal((m, 16))
    g = rng.standard_normal((3, 16))
    order = mark(raw, g, shape=shape, geometry="U")
    table = prepare(raw[order], g, shape=shape)
    assert table.exact_p() == (1 if shape == "linear" else factorial(m // 3)**3) / factorial(m)
    expected = detect(raw[order], g, shape=shape)
    assert abs(expected.z - table.score()) < 1e-9


@pytest.mark.parametrize("m", (6, 9, 12))
@pytest.mark.parametrize("geometry", ("U", "R"))
def test_stopping_and_replay(m, geometry):
    rng = np.random.default_rng([6655002, m])
    raw = rng.standard_normal((m, 16))
    g = rng.standard_normal((6, 16))
    table = prepare(raw, g, geometry=geometry)
    chosen = mark(raw, g, geometry=geometry)
    for count in (237, 9999):
        seed = [123, m, count]
        _, z = table.simulate(seed, draws=count)
        for order in (table.observed, table.observed[chosen], table.observed[chosen][::-1]):
            exact = table.monte_carlo(order, seed=seed, draws=count)
            early = table.monte_carlo(order, seed=seed, draws=count, early=True)
            assert exact.complete
            assert exact.pvalue == (1 + (z >= table.cutoff(order)).sum()) / (count + 1)
            assert (z[:early.used] >= table.cutoff(order)).sum() == early.exceedances
            assert early.lower <= exact.pvalue <= early.pvalue
            for alpha in (0.01, 0.001):
                assert (early.pvalue <= alpha) == (exact.pvalue <= alpha)
        reverse = table.monte_carlo(table.observed[chosen][::-1], seed=seed, draws=count, early=True)
        if count == 9999:
            assert not reverse.complete


def test_repeated_inputs_and_uninformative_key():
    rng = np.random.default_rng(6655003)
    raw = rng.standard_normal((6, 10))
    raw[0] = raw[1]
    g = rng.standard_normal((6, 10))
    assert prepare(raw, g) is None
    assert prepare(np.ones_like(raw), g, geometry="R") is None
    table = prepare(raw, g, geometry="R")
    assert table.exact_p() >= 2 / factorial(len(raw))
    raw[0] = rng.standard_normal(10)
    for geo in ("U", "R"):
        zero = prepare(raw, np.zeros_like(g), geometry=geo)
        assert zero.gaussian_p() == zero.exact_p() == zero.monte_carlo(seed=0).pvalue == 1.0
        assert zero.monte_carlo(seed=0, early=True).used == 256


def test_abstain_on_degenerate_raw_order():
    # Opposite rows cancel inside each step band, whereas other orders work.
    x = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    table = prepare(x, np.eye(2), geometry="R", shape="step")
    assert table.score() == -np.inf
    assert table.gaussian_p() == table.exact_p() == table.monte_carlo(seed=42).pvalue == 1
    assert np.isfinite(table.score(table.observed[[0, 3, 1, 2]]))


def test_invalid_arguments_and_exact_limits():
    rng = np.random.default_rng(6655004)
    raw = rng.normal(size=(13, 30))
    g = rng.normal(size=(6, 30))
    table = prepare(raw, g)
    with pytest.raises(ValueError):
        table.exact_p()
    with pytest.raises(ValueError):
        prepare(raw[:10], g, geometry="R").exact_p()
    with pytest.raises(ValueError):
        table.monte_carlo(draws=0)
    with pytest.raises(ValueError):
        table.monte_carlo(alpha=0)
    with pytest.raises(ValueError):
        table.score(np.zeros(13, dtype=int))
    with pytest.raises(ValueError):
        table.scores(np.arange(13))
    with pytest.raises(ValueError):
        prepare(raw, g[:, :2])
    with pytest.raises(ValueError):
        prepare(raw[:1], g)
