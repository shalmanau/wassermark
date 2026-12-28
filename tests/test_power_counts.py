"""Finite conditional forecasts and terminal tilting on independent discrete paths."""
from itertools import product

import numpy as np
from scipy.stats import binom

from research.robust_counts.power_check import (
    GAMMA, cost_bernoulli, disjoint, optimal_indicator, small, threshold)
from research.robust_counts.power_fast import forecast


def test_suffix_forecast_with_unavoidable_repetitions():
    p = np.array([1., .05, .6, .3, 0., 1.])
    q = np.array([1., 0., 0., 1., 1., 0.])-GAMMA
    rows, m, rho = forecast(p, q)
    cumulative = np.r_[0., q.cumsum()]
    baseline = 0.
    weights = np.zeros(len(p)+1)
    for path in product([0, 1], repeat=len(p)):
        mass = np.prod(np.where(path, p, 1.-p))
        weights[sum(path)] += mass
        baseline += mass*cumulative[sum(path)]
        before = m
        for i, x in enumerate(path):
            before += (x-p[i])*rows[i][sum(path[:i])]
        np.testing.assert_allclose(before, cumulative[sum(path)], atol=1.e-13)
    np.testing.assert_allclose(m, baseline, atol=1.e-13)
    support = np.arange(len(weights))
    target = weights@np.abs(support[:, None]-support[None, :])@weights/2.
    np.testing.assert_allclose(rho, target, atol=1.e-13)


def test_tiny_exact_identities():
    output = small()
    assert output['keys'] == 4096 and output['paths'] == 64
    assert output['maximum'] < 1.e-9
    for row in output['rows']:
        assert 0 < row['null'] <= row['alpha']
        assert row['max_fraction'] < 1.


def test_indicator_oracle_handles_impossible_and_saturated_keys():
    prob = np.array([0., .5, 1.])
    mass = np.array([.25, .5, .25])
    s, upper = optimal_indicator(mass, prob, .5*cost_bernoulli(.75))
    np.testing.assert_allclose([s, upper], [np.log(3.), .625], rtol=1.e-10)
    assert optimal_indicator(mass, prob, 1.) == (None, .75)


def test_disjoint_oracle_and_conservative_integer_threshold():
    n = 32
    for alpha in (.01, .001):
        tau = threshold(n, alpha)
        row = disjoint(n, alpha, .02, 6.)
        assert row['threshold'] == tau
        assert row['null'] <= alpha < binom.sf(tau-2, n, GAMMA)
        assert row['optimum'] >= max(row['power'], row['linear']) > row['null']
