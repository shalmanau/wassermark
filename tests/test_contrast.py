"""Numerical and integration checks for H6. Requires only NumPy and SciPy."""

import numpy as np
import pytest
from scipy.special import ndtr

from wassermark.contrast import (
    METHODS, direct_matrix, expected_rows, fit, key_matrix, winner_moments,
)


def test_two_three_four_vertices():
    phi = 1 / np.sqrt(2 * np.pi)
    # The first duplicate wins, interior points contribute no Gaussian mass.
    line = np.array([[-3.0], [1.0], [6.0], [-3.0]])
    assert np.allclose(winner_moments(line).ravel(), [-phi, 0, phi, 0], atol=1e-12)
    assert np.all(winner_moments(np.ones((4, 3))) == 0)
    # Symmetric axes: the score has the mean of max_k of iid normals.
    for k, expected in {
        2: 1 / np.sqrt(np.pi),
        3: 1.5 / np.sqrt(np.pi),
        4: 6 / np.sqrt(np.pi) * (0.25 + np.arcsin(1/3) / (2*np.pi)),
    }.items():
        x = np.eye(k)
        assert np.isclose(np.trace(winner_moments(x)), expected, atol=1e-12, rtol=0)
    square = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    assert np.allclose(winner_moments(square), phi * square / 2, atol=1e-12)
    inside = np.array([[0., 0.], [1., 0.], [0., 1.], [0.2, 0.2]])
    assert np.allclose(winner_moments(inside)[:3], winner_moments(inside[:3]))
    assert np.all(winner_moments(inside)[3] == 0)
    collinear = np.array([[0., 0.], [0., .5], [0., 1.], [1., .5]])
    assert np.all(winner_moments(collinear)[1] == 0)


def test_permutations_rotations_and_shared_offsets():
    rng = np.random.default_rng(763)
    for k in (2, 3, 4):
        x = rng.normal(size=(k, 7))
        q = np.linalg.qr(rng.normal(size=(7, 7)))[0]
        order = rng.permutation(k)
        v = winner_moments(x)
        assert np.allclose(v.sum(0), 0, atol=1e-12)
        transformed = (x[order] + rng.normal(size=7)) @ q
        assert np.allclose(winner_moments(transformed), v[order] @ q, atol=1e-12)


def test_simulation_of_selected_signal():
    rng = np.random.default_rng(571)
    x = rng.normal(size=(4, 4, 6))
    # Exercise duplicate and lower-dimensional configurations as well.
    x[1, 0] = x[1, 1]
    x[2] = np.arange(4)[:, None] * x[2, 0]
    x[3] = 0.0
    y = rng.normal(size=x.shape)
    theoretical = expected_rows(x, y)
    for row, translated, target in zip(x, y, theoretical, strict=True):
        z = rng.normal(size=(60_000, x.shape[-1]))
        best = (z @ row.T).argmax(axis=1)
        scores = (z * translated[best]).sum(axis=1)
        assert abs(float(scores.mean() - target)) < 5 * scores.std(ddof=1) / np.sqrt(len(z))


def test_ridge_and_orthogonal_optima():
    rng = np.random.default_rng(611)
    x, y = rng.normal(size=(2, 36, 4, 9))
    b = direct_matrix(x, y, ridge=1)
    sy = y.reshape(-1, 9).T @ y.reshape(-1, 9) / (36 * 4)
    d = sum(b.T @ winner_moments(a) for a, b in zip(x, y, strict=True)) / len(x)
    assert np.allclose((sy + np.trace(sy)/9 * np.eye(9)) @ b, d, atol=1e-11)
    orth = direct_matrix(x, y, orthogonal=True)
    assert np.allclose(orth.T @ orth, np.eye(9), atol=1e-11)
    assert abs((orth*d).sum() - np.linalg.svd(d, compute_uv=False).sum()) < 1e-10


@pytest.mark.parametrize("method", METHODS)
def test_inference_methods(method):
    rng = np.random.default_rng(232)
    x, y = rng.normal(size=(2, 20, 4, 18))
    lens = rng.integers(5, 23, size=x.shape[:2])
    model = fit(x[:16], y[:16], lens[:16], lens[:16], method)
    key = key_matrix(2027, 4, model.key_dim)
    chosen = model.choose(x[16:], lens[16:], key)
    assert chosen.shape == (4,) and np.all((0 <= chosen) & (chosen < 4))
    pos = np.arange(16, 20), chosen
    pvalue = model.pvalue(y[pos], lens[pos], key)
    assert 0 <= pvalue <= 1
    u = model.observed(y[pos], lens[pos])
    assert np.allclose(np.linalg.norm(u, axis=-1), 1)
    assert pvalue == ndtr(-(key * u).sum() / 2)


def test_invalid_data_and_zero_readout():
    x = np.eye(3)[None, :]
    lengths = np.ones((1, 3))
    with pytest.raises(ValueError):
        winner_moments(np.ones((5, 3)))
    with pytest.raises(ValueError):
        fit(x, x, lengths, lengths, method="unknown")
    with pytest.raises(ValueError):
        fit(x, x, lengths, -lengths)
    with pytest.raises(ValueError):
        fit(x, x, lengths, lengths, ridge=0.0)
    model = fit(x, x, lengths, lengths, method="raw")
    assert model.pvalue(np.zeros((1, 3)), np.ones(1), np.ones((1, 3))) == 1
