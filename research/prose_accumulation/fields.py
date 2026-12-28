"""Orthogonal sentence addresses and an exact conditional law for paired options."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import ndtr

CORE = ('C3S', 'C3F', 'C3U', 'Raw', 'Center')
COUNTER = ('SemField', 'SemField-PL', 'TraitMark')
EPS = 1.e-8
C = np.sqrt(2./np.pi)


@lru_cache(maxsize=256)
def cosine(m):
    """Orthonormal DCT-II with position in rows, common mode index in columns."""
    if m < 1:
        raise ValueError('positive number of positions required')
    mat = np.cos((np.pi/m)*(np.arange(m)[:, None]+.5)*np.arange(m)[None, :])
    mat *= np.sqrt(2./m)
    mat[:, 0] = 1./np.sqrt(m)
    mat.flags.writeable = False
    return mat


def feature(y, name):
    """Normalize once over the whole detected text. No input length on this side."""
    if name not in CORE:
        raise KeyError(name)
    if not len(y):
        return np.zeros_like(y)
    if name == 'Raw':
        z = y
    elif name == 'Center':
        z = y-y.mean(axis=0)
    else:
        z = cosine(len(y)).T@y
        if name != 'C3U':
            z[0] = 0.
        if name == 'C3S':
            z *= np.sinc(np.arange(len(y))/len(y))[:, None]
    norm = np.linalg.norm(z)
    return z/norm if norm > EPS else np.zeros_like(y)


def directions(x):
    """Unit differences, or zero for duplicated alternatives. x has m x 2 x d."""
    if x.ndim != 3 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('expected a finite array with two candidates per position')
    d = x[:, 0]-x[:, 1]
    sigma = np.linalg.norm(d, axis=1, keepdims=True)
    return np.divide(d, sigma, out=np.zeros_like(d), where=sigma > EPS)


def sender_rows(table, m, spectral):
    if table.shape[-2] < m:
        raise ValueError('not enough rows')
    rows = table[..., :m, :]
    return cosine(m)@rows if spectral else rows


def projections(table, d, spectral):
    return np.einsum('...ij,ij->...i', sender_rows(table, len(d), spectral), d)


def select(d, table, coins, spectral=True):
    """Indices 0 and 1 represent signs + and - respectively."""
    z = projections(table, d, spectral)
    return np.where(np.sum(d*d, axis=1) < EPS, coins, z < 0.).astype(int)


def fold(table, d, signs, spectral=True):
    """Sample the exact conditional law of the table given the selected path."""
    z = projections(table, d, spectral)
    update = (signs*np.abs(z)-z)[..., None]*d
    out = table.copy()
    out[..., :len(d), :] += cosine(len(d)).T@update if spectral else update
    return out


def overlaps(v, d, spectral):
    """Missing sender or receiver modes contribute zero to the conditional mean."""
    m, n = len(d), len(v)
    u = np.zeros_like(d)
    u[:min(m, n)] = v[:min(m, n)]
    return projections(u, d, spectral)


def signal(table, v):
    if len(v) > table.shape[-2]:
        raise ValueError('not enough receiver rows')
    return np.einsum('...ij,ij->...', table[..., :len(v), :], v)


def conditional(table, z, v, b, sign):
    """Posterior projection without modifying full keys, plus unmarked control."""
    null = signal(table, v)
    return null+(sign*np.abs(z)-z)@b, null


def moments(b):
    if np.sum(b*b) > 1.+1.e-9:
        raise ArithmeticError('orthogonality violation')
    return C*np.sum(b), 1.-C**2*np.sum(b*b)


def paired_mean(v0, v1, d, spectral):
    """Best mean with an oracle knowing both possible future rewritings."""
    m = len(d)
    u = np.zeros_like(d)
    for sign, v in ((1., v0), (-1., v1)):
        k = min(m, len(v))
        u[:k] += sign*v[:k]
    delta = np.linalg.norm(sender_rows(u, m, spectral), axis=1)
    return float((C/2.)*delta[np.linalg.norm(d, axis=1) > EPS].sum())


def projection_norms(d, y):
    """Numerical span for reporting. No rank estimates used by the detector."""
    if not len(y):
        return np.zeros(len(d))
    _, sv, vt = np.linalg.svd(y, full_matrices=False)
    return np.clip(np.linalg.norm(d@vt[sv > 1.e-12].T, axis=1), 0., 1.)


def second_moment(r):
    if np.any((r < 0.) | (r > 1.)):
        raise ValueError('invalid projections')
    return float(np.prod(1.+(2./np.pi)*np.arcsin(r**2)))


def bound(r, alpha):
    if not 0. < alpha <= .5:
        raise ValueError('alpha must be in (0,1/2]')
    return float(min(1., alpha*2.**np.count_nonzero(r),
                     alpha+np.sqrt(alpha*(1.-alpha)*(second_moment(r)-1.))))


def pvalue(z, v):
    if np.linalg.norm(v) < EPS:
        return np.ones_like(z)
    return ndtr(-z)


def scalar_reader(y, key, name):
    """Direct visible-input p-value for testing optimized experiments."""
    if not len(y):
        return 1.
    if name in CORE:
        v = feature(y, name)
        return float(pvalue(signal(key, v), v))
    if name == 'TraitMark':
        unit = key[:len(y)]/np.linalg.norm(key[:len(y)], axis=1, keepdims=True)
        z = np.sum(y*unit)/np.sqrt(np.sum(y*y)/y.shape[1])
        return float(2.*ndtr(-abs(z)))
    if name not in ('SemField', 'SemField-PL'):
        raise KeyError(name)
    aggregate = np.sum(y, axis=0)
    norm = np.linalg.norm(aggregate)
    if norm <= EPS:
        return 1.
    z = aggregate@key[0]/norm
    return float(ndtr(-z) if name == 'SemField' else 2.*ndtr(-abs(z)))
