"""H9 simulations on generated arrays only, including degenerate candidate sets."""
from itertools import combinations

import numpy as np
import pytest
from scipy.special import ndtr

from wassermark.anchor import (
    BINS, MODES, Readout, balanced_frame, choose, fit, geometry,
    max_mean, moments, monotone_match,
)


def normalized(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.mark.parametrize("case", ("two", "four", "duplicate", "identical", "low_dim"))
def test_balanced_gaussian_choice(case):
    rng = np.random.default_rng(116021)
    k = 2 if case == "two" else 4
    d = 2 if case == "low_dim" else 8
    x = normalized(rng.normal(size=(k, d)))
    if case == "duplicate":
        x[0] = x[1]
    if case == "identical":
        x[:] = x[0]
    b, aux = balanced_frame(x)
    h = np.eye(k) - np.ones((k, k)) / k
    for target, actual in (
        (h, b @ b.T + aux @ aux.T),
        (np.zeros_like(b), aux @ b),
        (aux, aux @ aux),
        (np.zeros(d), b.sum(axis=0)),
    ):
        np.testing.assert_allclose(target, actual, rtol=0, atol=1e-9)
    v = moments(x[None])[0]
    target = np.linalg.svd(h @ x, compute_uv=False).sum() * max_mean(k) / (k - 1)
    assert abs(np.sum(v * x) - target) < 1e-9
    n = 60_000
    z = rng.normal(size=(n, d))
    w = rng.normal(size=(n, k))
    selected = (z @ b.T + w @ aux.T).argmax(axis=1)
    picks = np.eye(k)[selected]
    assert np.max(np.abs(picks.mean(axis=0) - 1/k)) < 5 * np.sqrt((1 - 1/k) / (k * n))
    measured = picks[..., None] * z[:, None, :]
    se = measured.std(axis=0, ddof=1) / np.sqrt(n)
    assert np.all(np.abs(measured.mean(axis=0) - v) < 5 * se)
    assert np.array_equal(choose(np.broadcast_to(x, (4, k, d)), z[:4], w[:4]), selected[:4])


def test_readout_equivariance_and_formula():
    r = np.random.default_rng(116022)
    a = normalized(r.normal(size=(24, 8)))
    x = normalized(a[:, None] + r.normal(scale=.21, size=(24, 4, 8)))
    y = normalized(x + r.normal(scale=.14, size=x.shape))
    y[0, 0] = a[0]
    q, _ = np.linalg.qr(r.normal(size=(8, 8)))
    model = fit(a, x, y)
    rotated = fit(a @ q, x @ q, y @ q)
    np.testing.assert_allclose(model.coefficients, rotated.coefficients, atol=1e-9, rtol=0)
    key = r.normal(size=a.shape)
    for mode in MODES:
        f = model.features(a, y, mode)
        np.testing.assert_allclose(rotated.features(a @ q, y @ q, mode), f @ q, atol=1e-9, rtol=0)
        z = np.sum(f[:, 0] * key) / np.linalg.norm(f[:, 0])
        assert abs(model.pvalue(a, y[:, 0], key, mode) - ndtr(-z)) < 1e-9
    assert model.features(a, y, "tangent")[0, 0].sum() == 0
    assert model.features(a, y, "subtract_unit")[0, 0].sum() == 0
    assert model.pvalue(None, y[:, 0], key, "raw") == model.pvalue(a, y[:, 0], key, "raw")
    stats = geometry(a, x, y, model)
    assert 0 < stats["proxy"] <= stats["upper"] + 1e-9
    assert abs(stats["signal"] - stats["noise"]) < 1e-9
    for _ in range(10):
        alt = Readout(r.normal(size=(len(BINS) + 1, 2)))
        assert geometry(a, x, y, alt)["proxy"] <= stats["proxy"] + 1e-9
    null = Readout(np.zeros_like(model.coefficients))
    assert null.pvalue(a, y[:, 0], key) == 1.


def test_alignment_ties_and_losses():
    r = np.random.default_rng(116023)
    for m in range(1, 7):
        a = r.integers(-2, 3, size=(12, m, 7))
        picks = monotone_match(a)
        options = np.array(list(combinations(range(7), m)))
        for j, scores in enumerate(a):
            truths = scores[np.arange(m), options].sum(axis=1)
            assert np.array_equal(picks[j], options[truths.argmax()])
            assert np.array_equal(picks[j], monotone_match(scores))
    a = np.eye(12)
    y = normalized(a + r.normal(scale=.07, size=a.shape))
    selected = np.array([0, 2, 3, 5, 6, 8, 9, 10, 11])
    model = Readout(np.ones((len(BINS) + 1, 2)))
    g = r.normal(size=a.shape)
    expected = model.pvalue(a[selected], y[selected], g[selected])
    assert abs(model.pvalue(a, y[selected], g) - expected) < 1.e-9
    assert abs(model.pvalue(a[selected], y, g) - expected) < 1.e-9


def test_incompatible_inputs():
    for x in (np.eye(1), np.zeros((4, 6)), np.ones((1, 4, 6))):
        with pytest.raises(ValueError):
            balanced_frame(x)
    with pytest.raises(ValueError):
        monotone_match(np.ones((6, 3)))
    with pytest.raises(ValueError):
        fit(np.eye(3), np.ones((3, 4, 3)), np.ones((3, 2, 3)))
    with pytest.raises(ValueError):
        Readout(np.ones((6, 2))).pvalue(np.eye(3), np.eye(5), np.eye(5))
