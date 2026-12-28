"""P9 readers for a fixed source length of 12, 6 H8 anchor directions and an observed row set."""
from __future__ import annotations

from dataclasses import dataclass
from math import comb, log

import numpy as np
from scipy.linalg import helmert
from scipy.special import logsumexp

from research.fractional_mix.pilot import order_tables
from wassermark.fractional import position_map
from wassermark.payload import basis

N, K, M = 12, 6, 17
A = (.01, .001)
L = position_map(N, K)
EDITS = {9: ("delete",), 12: ("base", "replace", "independent"), 15: ("add",)}
CALIBRATION = 509999
TRAIN = 65536


def generate(rng, size):
    """Assign under the true template. A uniform slot subset is independent of sorted scores."""
    x = order_tables(rng.standard_normal((size, N, K)), L)
    noise = rng.standard_normal(x.shape)
    donor = rng.standard_normal((size, 3, K))
    keep = rng.random((size, N)).argsort(axis=1) >= 3
    insert = {
        m: rng.random((size, m)).argsort(axis=1) >= 3 for m in (12, 15)
    }
    return x, noise, donor, keep, insert


def channel(draw, rho, edit):
    x, noise, donor, keep, insert = draw
    y = rho*x + np.sqrt(1-rho*rho)*noise
    if edit == "base":
        return y
    if edit == "delete":
        return y[keep].reshape(len(y), 9, K)
    if edit == "replace":
        y[~keep] = donor.reshape(-1, K)
        return y
    if edit not in ("independent", "add"):
        raise ValueError("unrecognized P9 edit")
    m = 12 if edit == "independent" else 15
    output = np.empty((len(x), m, K))
    live = insert[m]
    output[live] = y[keep] if edit == "independent" else y.reshape(-1, K)
    output[~live] = donor.reshape(-1, K)
    return output


def linear(y):
    weight = basis(y.shape[-2])
    return np.einsum("...mk,mk->...", y, weight) / np.linalg.norm(weight)


def project(y):
    n, m, d = y.shape
    return (helmert(m) @ y).reshape(n, (m-1)*d)


@dataclass
class Quadratic:
    mean: np.ndarray
    covariance: np.ndarray
    linear_term: np.ndarray
    quadratic_term: np.ndarray
    constant: float

    @classmethod
    def from_moments(cls, count, first, second):
        mu = first / count
        cov = second/count - np.outer(mu, mu)
        cov = .98 * cov + .02 * np.eye(len(mu))
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0 or np.min(np.linalg.eigvalsh(cov)) <= 0:
            raise ArithmeticError("nonpositive fitted covariance")
        prec = np.linalg.inv(cov)
        return cls(mu, cov, prec @ mu, .5*(np.eye(len(mu))-prec),
                   -.5*float(mu @ prec @ mu + logdet))

    def apply(self, z):
        x = z @ self.quadratic_term
        return (z * x).sum(axis=-1) + z @ self.linear_term + self.constant


def train(m=9):
    rng = np.random.default_rng(62311)
    d = (m-1)*K
    args = {edit: [0, np.zeros(d), np.zeros((d, d))] for edit in EDITS[m]}
    for start in range(0, TRAIN, 1024):
        draw = generate(rng, min(1024, TRAIN-start))
        for edit, stats in args.items():
            y = channel(draw, .8, edit)
            z = project(np.concatenate([y, y[:, ::-1, ::-1]], axis=0))
            stats[0] += len(z)
            stats[1] += z.sum(axis=0)
            stats[2] += z.T @ z
    return [Quadratic.from_moments(*vals) for vals in args.values()]


def qda(y, fitted):
    z = project(y)
    if len(fitted) == 1:
        return fitted[0].apply(z)
    return logsumexp(np.stack([model.apply(z) for model in fitted]), axis=0) - log(len(fitted))


def weights(y):
    scores = (y-y.mean(axis=-2, keepdims=True)) @ (2*L.T)
    scores -= scores.max(axis=-1, keepdims=True)
    values = np.exp(scores)
    return N * values / values.sum(axis=-1, keepdims=True)


def path_average(w, survived, *, same=False):
    """Mean of the products over sorted pairs of row and column subsets."""
    m, n = w.shape[-2:]
    if not 1 <= survived <= min(m, n) or (same and m != n):
        raise ValueError("invalid mask mode")
    a, b = m-survived+1, n-survived+1
    if same:
        v = w.diagonal(axis1=-2, axis2=-1)
        state = v[..., :a]
        for j in range(1, survived):
            state = state.cumsum(axis=-1) * v[..., j:j+a]
        return state.sum(axis=-1) / comb(m, survived)
    state = w[..., :a, :b]
    for j in range(1, survived):
        if a > 1:
            state = state.cumsum(axis=-2)
        if b > 1:
            state = state.cumsum(axis=-1)
        state = state * w[..., j:j+a, j:j+b]
    return state.sum(axis=(-2, -1)) / (comb(m, survived)*comb(n, survived))


def alignment(y):
    w = weights(y)
    m = y.shape[-2]
    if m == 9:
        total = path_average(w, 9)
    elif m == 12:
        total = (w.diagonal(axis1=1, axis2=2).prod(axis=-1)
                 + path_average(w, 9, same=True) + path_average(w, 9))/3
    elif m == 15:
        total = path_average(w, 12)
    else:
        raise ValueError("P9 supports only 9, 12 and 15 observed rows")
    if np.min(total) <= 0 or not np.isfinite(total).all():
        raise ArithmeticError("invalid alignment weight")
    return np.log(total)


def score(y, fitted):
    """Columns Q and D for one batch of projected tables."""
    return np.column_stack((qda(y, fitted), alignment(y)))


def calibrated(m, fitted):
    rng = np.random.default_rng([62313, m])
    out = np.empty((CALIBRATION, 2))
    for start in range(0, CALIBRATION, 1024):
        here = out[start:start+1024]
        here[:] = score(rng.standard_normal((len(here), m, K)), fitted)
    out.sort(axis=0)
    return out


def thresholds(calibration):
    h = np.floor(np.array(A) * (len(calibration)+1) / M + 1e-9).astype(int)
    if min(h) <= 0:
        raise ValueError("too few null tables")
    return calibration[-h].T
