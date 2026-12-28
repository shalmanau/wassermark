"""Preserve an arbitrary finite policy on the whole upper-tail event."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, ndtri


@dataclass
class Selection:
    index: np.ndarray
    first: np.ndarray
    proposals: np.ndarray
    extra: np.ndarray


def _check(x, p):
    x = np.asarray(x, dtype=float)
    p = np.asarray(p, dtype=float)
    if (x.ndim != 2 or not x.size or p.shape != (len(x),) or not np.isfinite(x).all()
            or np.any(p <= 0.) or not np.isfinite(p).all() or abs(p.sum()-1.) > 1.e-12):
        raise ValueError('invalid candidate directions or probabilities')
    if np.max(np.abs(np.sum(x*x, axis=1)-1.)) > 1.e-10:
        raise ValueError('candidate directions must have unit norm')
    return x, p


def level(p):
    p = np.asarray(p, dtype=float)
    return min(.5/len(p), float(p.min()))


def conditional(directions, a, rng):
    """Independent isotropic keys conditioned on one specified projection each."""
    x = np.asarray(directions, dtype=float)
    if (x.ndim != 2 or not 0. < a < 1. or not np.isfinite(x).all()
            or np.any(np.abs(np.sum(x*x, axis=1)-1.) > 1.e-10)):
        raise ValueError('invalid projection event')
    u = rng.random(len(x))*a
    v = -ndtri(np.maximum(u, np.nextafter(0., 1.)))
    h = rng.normal(size=x.shape)
    component = np.sum(h*x, axis=1)
    return h+(v-component)[:, None]*x


def preserved(x, p, scores, rng, *, a=None):
    """Batch version of RESIDUAL §2. Only source scores and private extra coins."""
    x, p = _check(x, p)
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != len(x) or not np.isfinite(scores).all():
        raise ValueError('invalid real-key score array')
    if a is None:
        a = level(p)
    if not 0. < a < 1. or a > p.min():
        raise ValueError('invalid preliminary threshold')
    t = -ndtri(a)
    out = scores.argmax(axis=1)
    first = scores[np.arange(len(out)), out] >= t
    remaining = np.flatnonzero(~first)
    trials = np.zeros(len(out), dtype=np.int64)
    extra = np.zeros_like(trials)
    while len(remaining):
        trials[remaining] += 1
        j = rng.choice(len(x), size=len(remaining), p=p)
        out[remaining] = j
        consult = rng.random(len(j)) < a/p[j]
        pending = remaining[consult]
        if not len(pending):
            break
        proposed = j[consult]
        extra[pending] += 1
        g = conditional(x[proposed], a, rng)
        z = g@x.T
        own = z[np.arange(len(z)), proposed]
        if np.any(own < t-1.e-10):
            raise ArithmeticError('conditioned key outside event')
        # The proposed index always clears the threshold. Only a competitor
        # can win the rerun and permit an immediate acceptance.
        remaining = pending[z.argmax(axis=1) == proposed]
    return Selection(out, first, trials, extra)


def orthogonal_race(x, p, g, fallback):
    """Correlated source features, orthogonalized only on the writer side."""
    x, p = _check(x, p)
    left, sigma, right = np.linalg.svd(x, full_matrices=False)
    if len(sigma) < len(x) or sigma.min() < 1.e-9:
        return fallback, False
    h = g@(left@right).T
    return np.argmin(-log_ndtr(h)/p[None, :], axis=1), True


def marginal(index, p):
    n = len(index)
    expected = np.asarray(p, dtype=float)
    hits = np.bincount(index, minlength=len(expected))
    error = np.abs(hits-n*expected)
    sd = np.sqrt(n*expected*(1.-expected))
    return dict(counts=hits.tolist(), tv=float(.5*error.sum()/n),
                standard_max=float(np.max(error/(sd+1./6.))),
                within=bool(np.all(error <= 6.*sd+1.)))


def accounting(result, p, a):
    k = len(p)
    return dict(preliminary=float(result.first.mean()), predicted=k*a,
                extra=float(result.extra.mean()), proposals=float(result.proposals.mean()),
                max_extra=int(result.extra.max()), max_proposals=int(result.proposals.max()))
