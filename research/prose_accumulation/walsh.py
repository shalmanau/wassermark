"""Common semantic field. First Walsh coefficients and polar assignment."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .fields import C, EPS

MATRIX = ('Span', 'Fast', 'Cov', 'Quad')
LINEAR = ('Sum', 'Slope', 'Ends')
NAMES = (*MATRIX, *LINEAR)
TOL = 1.e-10


def cube(m, indices=None):
    if not 1 <= m <= 22:
        raise ValueError('this pilot supports 1 to 22 binary decisions')
    if indices is None:
        indices = np.arange(2**m)
    return 1-2*((np.asarray(indices, dtype=int)[:, None] >> np.arange(m)) & 1)


def pack(signs):
    return ((signs < 0).astype(np.int64))@(1 << np.arange(signs.shape[-1]))


def design(m, rng, blocks=2):
    if m < 1 or blocks < 1:
        raise ValueError('empty design')
    q = (m-1).bit_length()
    t = np.arange(2 << q, dtype=np.int64)
    a = (1 << q)+np.arange(m, dtype=np.int64)
    parity = np.fromiter((i.bit_count() & 1 for i in t), dtype=np.int64)
    base = 1-2*parity[t[:, None] & a[None, :]]
    flips = 1-2*rng.integers(2, size=(blocks, 1, m))
    return (base[None]*flips).reshape(-1, m)


def first(signs, features):
    if len(signs) != len(features) or not len(signs):
        raise ValueError('wrong shape or empty design')
    return signs.T@features/len(signs)


@dataclass
class Assignment:
    reader: np.ndarray
    extra: np.ndarray
    rank: int
    nuclear: float

    def scores(self, g, h):
        return g@self.reader.T+h@self.extra.T


def polar(l):
    u, s, vt = np.linalg.svd(l, full_matrices=False)
    ok = s > TOL
    u, vt = u[:, ok], vt[ok]
    a = u@vt
    p = np.eye(len(l))-u@u.T
    if np.max(np.abs(a@a.T+p@p.T-np.eye(len(l)))) > 1.e-9:
        raise ArithmeticError('nonorthogonal polar factors')
    return Assignment(a, p, int(ok.sum()), float(s[ok].sum()))


def components(signs, f, l, code):
    """Parseval diagnostics for the complete cube in binary index order."""
    norm = float(np.sum(f*f)/len(f))
    w0 = float(np.sum(f.mean(0)**2))
    w1 = float(np.sum(l*l))
    odd = float(np.sum((f-f[::-1])**2)/(4.*len(f)))
    pin = np.linalg.svd(l, compute_uv=False)
    eff = float(pin.sum()**2/w1) if w1 > TOL**2 else 0.
    mu = float(C*np.sum(l*code.reader))
    maximum = float(C*pin.sum())
    if not (-1.e-8 <= w1 <= odd+1.e-8 and w0+odd <= norm+1.e-8 and mu <= maximum+1.e-8):
        raise ArithmeticError('Walsh energy or optimum inconsistent')
    if len(signs) != 2**len(l) or not np.array_equal(signs, -signs[::-1]):
        raise ValueError('not the complete ordered cube')
    return dict(energy=norm, common=w0, first=w1, higher=norm-w0-w1,
                higher_odd=odd-w1, effective_rank=eff, realized=mu, optimum=maximum)


def feature_batch(x, name):
    """Features of equal-length visible texts in a common orthonormal frame."""
    b, n, d = x.shape
    if name not in NAMES:
        raise KeyError(name)
    if n == 0:
        return np.zeros((b, d*d if name in MATRIX else d))
    if name == 'Sum':
        z = x.sum(axis=1)
    elif name == 'Slope':
        weights = np.cos(np.pi*(np.arange(n)+.5)/n)
        z = np.einsum('j,bjk->bk', weights, x)
    elif name == 'Quad':
        z = np.swapaxes(x, 1, 2)@x
    else:
        h = x-x.mean(axis=1, keepdims=True)
        if name == 'Cov':
            z = np.swapaxes(h, 1, 2)@h
        elif name == 'Ends':
            weights = np.tanh(2.*np.einsum('bij,bj->bi', h, x[:, 0]-x[:, -1]))
            z = np.einsum('bi,bij->bj', weights, h)
        else:
            _, s, vt = np.linalg.svd(h, full_matrices=False)
            vt *= (s > EPS)[..., None]
            z = np.swapaxes(vt, 1, 2)@vt
    z = z.reshape(b, -1)
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    return np.divide(z, norm, out=np.zeros_like(z), where=norm > EPS)


def convert(features, cross, matrix):
    """Rows in the origin frame, cross = origin.T @ target."""
    if not matrix:
        return features@cross
    old, new = cross.shape
    source = features.reshape(-1, old, old)
    return (cross.T@source@cross).reshape(-1, new*new)


def frame(x):
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    q = vt[s > 1.e-12].T
    if np.max(np.abs(x-(x@q)@q.T)) > 1.e-10:
        raise ArithmeticError('coordinate loss')
    return q


@dataclass
class Corpus:
    """All possible spans for a *single* view, including omitted sentences."""
    vectors: np.ndarray
    basis: np.ndarray
    slots: np.ndarray

    @classmethod
    def from_rows(cls, vectors, slots):
        q = frame(vectors)
        return cls(vectors, q, slots)

    def positions(self, signs):
        # A slot can be empty, here represented by -1. A slot can never be split
        # on this particular PP1/PP2 material, checked at construction time.
        ids = self.slots[np.arange(len(self.slots)), (signs < 0).astype(int)]
        order = np.argsort(ids < 0, axis=1, kind='stable')
        return np.take_along_axis(ids, order, axis=1), (ids >= 0).sum(axis=1)

    def features(self, signs, name, batch=128):
        indices, counts = self.positions(signs)
        coordinates = self.vectors@self.basis
        d = coordinates.shape[1]
        z = np.empty((len(indices), d*d if name in MATRIX else d))
        for n in np.unique(counts):
            group = np.flatnonzero(counts == n)
            for i in range(0, len(group), batch):
                loc = group[i:i+batch]
                z[loc] = feature_batch(coordinates[indices[loc, :n]], name)
        return z

    def original(self, signs):
        ids = self.slots[np.arange(len(self.slots)), (signs < 0).astype(int)]
        return self.vectors[ids[ids >= 0]]


def alignment(d, y, sign):
    """Raw conditional mean for normal positions and two unavailable oracles."""
    n = len(y)
    if n == 0:
        return [0., 0., 0.]
    if n > len(d):
        raise ValueError('registered only for non-increasing sentence counts')
    cost = C*sign*(d@y.T)/np.sqrt(n)
    previous = np.full(n+1, -np.inf)
    previous[0] = 0.
    for row in cost:
        previous[1:] = np.maximum(previous[1:], previous[:-1]+row)
    i, j = linear_sum_assignment(cost, maximize=True)
    values = [float(cost.trace()), float(previous[n]), float(cost[i, j].sum())]
    if np.min(np.diff(values)) < -1.e-10:
        raise ArithmeticError('non-nested matching oracles')
    return values
