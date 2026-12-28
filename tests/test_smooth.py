"""Small independent oracles for the correlated positional hypothesis H5b."""

from itertools import combinations

import numpy as np
import pytest
from scipy.special import logsumexp

from wassermark.assignment import Plan, assign_items, evidence_log, slot_scores
from wassermark.smooth import (
    PROFILES,
    smooth_covariance,
    smooth_key,
    smooth_log,
    smooth_reference,
    smooth_root,
)


def brute(matrix, profile, plan):
    m, n = matrix.shape
    c = smooth_covariance(n, profile)
    row_cov = (np.eye(m) - 1 / m) / (1 - 1 / m)
    lengths, priors = plan.mixture(m, n)
    terms = []
    for k, prior in zip(lengths, priors, strict=True):
        values = []
        for rows in combinations(range(m), k):
            for cols in combinations(range(n), k):
                var = np.sum(row_cov[np.ix_(rows, rows)] * c[np.ix_(cols, cols)])
                values.append(plan.tau * matrix[rows, cols].sum() - 0.5 * plan.tau**2 * var)
        terms.append(logsumexp(values) - np.log(len(values)) + prior)
    return logsumexp(terms)


@pytest.mark.parametrize("profile", PROFILES)
def test_covariance_and_assignment(profile):
    n = 12
    c = smooth_covariance(n, profile)
    root = smooth_root(n, profile)
    assert np.allclose(root @ root.T, c, atol=1e-10)
    assert np.allclose(root, root.T)
    assert np.allclose(np.diag(c), 1)
    if profile == "step":
        signs = np.where(np.arange(n)[:, None] > np.arange(n - 1), 1, -1)
        assert np.allclose(signs @ signs.T / (n - 1), c)
    key = smooth_key(2027, n, 64, profile)
    x = np.random.default_rng(42).standard_normal((12, 64))
    selected = assign_items(x, key)
    assert sorted(selected) == list(range(n))
    marked = slot_scores(x[selected], key)
    assert np.allclose(marked, slot_scores(x, key)[selected], atol=1e-10)
    assert np.array_equal(assign_items(x[selected], key), np.arange(n))


@pytest.mark.parametrize("profile", PROFILES)
def test_enumerated_paths(profile):
    for m in range(2, 6):
        for n in range(2, 6):
            scores = np.random.default_rng(m * 39 + n).normal(size=(m, n))
            for plan in [Plan(), Plan(3, 5, 0.8), Plan(0.35, 0)]:
                value = smooth_log(scores, profile, plan)
                assert abs(value - brute(scores, profile, plan)) < 1e-9
            assert np.isclose(
                smooth_log(1000 * scores, profile),
                brute(1000 * scores, profile, Plan()),
                rtol=0, atol=1e-9,
            )


@pytest.mark.parametrize("profile", PROFILES)
def test_batch_and_reference(profile):
    rng = np.random.default_rng(1544)
    for m, n in [(12, 9), (12, 12), (9, 12)]:
        scores = rng.standard_normal((7, m, n))
        result = smooth_log(scores, profile)
        assert np.allclose(result, [smooth_log(x, profile) for x in scores])
        if profile == "iid":
            assert np.allclose(result, evidence_log(scores), atol=1e-10, rtol=0)
        ref = smooth_reference(m, n, profile, draws=100, chunk=23)
        assert np.allclose(ref, smooth_reference(m, n, profile, draws=100, chunk=19))
        assert np.all(ref[:-1] <= ref[1:])


def test_invalid_profile_and_dimensions():
    with pytest.raises(ValueError):
        smooth_covariance(4, "unknown")
    with pytest.raises(ValueError):
        smooth_log(np.zeros((1, 5)), "iid")
    with pytest.raises(ValueError):
        smooth_reference(9, 12, "step", chunk=0)
    with pytest.raises(ValueError):
        smooth_log(np.full((4, 4), np.nan), "ma1")
