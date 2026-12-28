from itertools import product

import numpy as np
from scipy.stats import norm

from research.prose_choice.transfer.evaluate import read_text
from research.prose_choice.transfer.metric import (
    Metric, fit, inner, moment_error, normalize, tensor_sketch,
)
from research.prose_choice.transfer.verify import derivative, soft_plan


def test_transport_derivative_and_capacity():
    rng = np.random.default_rng(128)
    scores = rng.standard_normal((16, 4))
    p = soft_plan(scores, 1)
    np.testing.assert_allclose(p.sum(axis=0), 4, atol=1e-10)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-10)
    h = 1e-5
    finite = (soft_plan(scores, h)-soft_plan(scores, -h)) / (2*h)
    np.testing.assert_allclose(derivative(scores), finite, atol=1e-7)


def test_group_residual_equals_all_contrasts():
    rng = np.random.default_rng(131)
    x, y = normalize(rng.normal(size=(2, 14, 4, 17)))
    reference = np.mean([x[i, j] @ (y[i, j] - y[i, k])
                         for i, j, k in product(range(len(x)), range(4), range(4))])
    assert np.isclose(reference, inner(x, y))
    weighted, report = fit(x, y, rank=7)
    assert np.isclose(report["transfer"]["objective"], report["normalization"]["before"])
    for model in weighted.values():
        comparison = moment_error(model, y, x)
        assert comparison["absolute_gap"] <= comparison["bound"] + 1e-10


def test_tensor_sketch_matches_explicit_product():
    rng = np.random.default_rng(2027)
    x = rng.normal(size=(5, 11))
    seed = 58202
    result = tensor_sketch(x, 2, seed)
    d = x.shape[1]
    rng = np.random.default_rng(seed)
    pairs = [(rng.integers(d, size=d), 2*rng.integers(2, size=d)-1) for _ in range(2)]
    expected = np.zeros_like(x)
    for i, j in product(range(d), repeat=2):
        col = (pairs[0][0][i] + pairs[1][0][j]) % d
        expected[:, col] += pairs[0][1][i] * pairs[1][1][j] * x[:, i] * x[:, j]
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_reader_uses_observed_length_only():
    cache = {"One.": np.array([1., 0.]), "Two.": np.array([0., 1.])}
    seed = 2027
    seen = read_text(Metric("raw"), "One. Two. Two.", seed, cache)
    g = np.random.default_rng(seed).standard_normal((3, 2))
    expected = (g[0, 0] + g[1, 1] + g[2, 1]) / np.sqrt(3)
    assert np.isclose(seen, expected)
    assert norm.sf(read_text(Metric("raw"), "", seed, cache)) == 1

