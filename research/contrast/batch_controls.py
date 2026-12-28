"""Vectorized matched-choice baselines. Validate against scalar H4 functions."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from wassermark.dispersion import analytic_pvalue, select


CONTROLS = ("semfield", "field_joint", "trait_pos")


def _field_step(total, direction, row):
    # Avoid constructing the draws × K × dimension tensor.
    norm2 = (total * total).sum(axis=1)[:, None] + (row * row).sum(axis=1)
    norm2 += 2 * total @ row.T
    numerator = (total * direction).sum(axis=1)[:, None] + direction @ row.T
    norm = np.sqrt(np.maximum(0.0, norm2))
    score = np.divide(numerator, norm, out=np.zeros_like(numerator), where=norm > 0)
    return score.argmax(axis=1)


def _greedy(x, g, rounds):
    total = np.zeros_like(g)
    choices = np.empty((len(g), len(x)), dtype=int)
    for i, row in enumerate(x):
        choices[:, i] = _field_step(total, g, row)
        total += row[choices[:, i]]
    for _ in range(rounds):
        for i, row in enumerate(x):
            total -= row[choices[:, i]]
            choices[:, i] = _field_step(total, g, row)
            total += row[choices[:, i]]
    return choices, np.abs(_field_score(total, g))


def _field_score(total, g):
    numer = (total * g).sum(axis=-1)
    denom = np.linalg.norm(total, axis=-1)
    return np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)


def positions(key, name):
    if name == "trait_pos":
        return key / np.linalg.norm(key, axis=-1, keepdims=True)
    return key[:, 0, :]


def baseline_choices(x, key, name):
    g = positions(key, name)
    if name == "semfield":
        return _greedy(x, g, 0)[0]
    if name == "field_joint":
        forward, pos = _greedy(x, g, 3)
        backward, neg = _greedy(x, -g, 3)
        return np.where((pos >= neg)[:, None], forward, backward)
    if name == "trait_pos":
        values = np.einsum("ikd,bid->bik", x, g)
        forward = values.max(axis=-1).sum(axis=-1)
        backward = -values.min(axis=-1).sum(axis=-1)
        return np.where((forward >= backward)[:, None], values.argmax(axis=-1), values.argmin(axis=-1))
    raise ValueError(name)


def baseline_pvalues(x, key, name, chosen):
    g = positions(key, name)
    y = x[np.arange(len(x)), chosen]
    if name == "trait_pos":
        denom = np.sqrt((y * y).sum(axis=(-1, -2)) / y.shape[-1])
        return 2 * ndtr(-np.abs((y * g).sum(axis=(-1, -2)) / denom))
    z = _field_score(y.sum(axis=-2), g)
    return ndtr(-z) if name == "semfield" else 2 * ndtr(-np.abs(z))


def cross_check(x, y, key, name, chosen, marked):
    """Match scalar H4 variants and their one- or two-sided significance."""
    g = positions(key, name)
    for i in range(len(key)):
        expected = select(x, g[i], name)
        assert np.array_equal(expected, chosen[i]), (name, i, expected, chosen[i])
        reference = analytic_pvalue(y[np.arange(len(y)), expected], g[i], name)
        assert abs(reference - marked[i]) < 1e-10, (name, i, reference, marked[i])


def verify():
    rng = np.random.default_rng(3179)
    for count in (2, 4):
        x, y = rng.normal(size=(2, 12, count, 35))
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        y /= np.linalg.norm(y, axis=-1, keepdims=True)
        x[0, 0] = x[0, 1]
        key = rng.normal(size=(12, 12, 35))
        for name in CONTROLS:
            choices = baseline_choices(x, key, name)
            marked = baseline_pvalues(y, key, name, choices)
            cross_check(x, y, key, name, choices, marked)


if __name__ == "__main__":
    verify()
    print("Batched SemField, joint SemField and positional TraitMark match H4.")
