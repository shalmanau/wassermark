"""C2. Geometry and analytical key-null tests for a single visible text."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import re

import numpy as np
from scipy.special import gammainc, ndtr

METHODS = ('C2P', 'C2C', 'SF2', 'SF1', 'Raw', 'H4')
EPS = 1.e-8
BOUNDARY = re.compile(r'''[.!?…][»"'”’\)\]]* (?=[A-ZА-ЯЁ0-9«"'“‘„])''')
ABBR = re.compile(r'(?:^|[^\w])(?:[A-ZА-ЯЁ]|Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|No|г|тыс|млн|млрд|руб|см)\.$')


def split_text(text):
    """No requested sentence count, XML metadata or knowledge of the original."""
    text = ' '.join(text.split())
    parts, start = [], 0
    for hit in BOUNDARY.finditer(text):
        end = hit.end()-1
        if not ABBR.search(text[max(0, end-10):end]):
            parts.append(text[start:end])
            start = end+1
    if text[start:]:
        parts.append(text[start:])
    return tuple(parts)


def unit(x):
    return x/max(EPS, np.linalg.norm(x))


@dataclass
class Features:
    rank: int
    smallest: float
    p: np.ndarray
    c: np.ndarray
    q: np.ndarray
    mean: np.ndarray
    raw: np.ndarray


def geometry(x):
    """Input rows are normalized in the original encoder, once per visible phrase."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('nonempty finite sequence required')
    h = x-x.mean(axis=0)
    _, s, vt = np.linalg.svd(h, full_matrices=False)
    rank = int(np.sum(s > EPS))
    v = vt[:rank]
    return Features(rank, float(s[rank-1]) if rank else 0.,
                    (v.T@v)/np.sqrt(max(1, rank)), unit(h.T@h), unit(x.T@x),
                    unit(x.sum(axis=0)), unit(x))


def incidence(paths, *, paired=False):
    """Unit vectors whose shared-coordinate dot products are the comparison field.

    Paths here must each specify an affine basis. The comparison using single
    fact IDs needs the first ID in common across all paths. Pairs need none.
    """
    if any(len(row) < 2 or len(set(row)) != len(row) for row in paths):
        raise ValueError('choose bases of at least two distinct IDs')
    if not paired and len({row[0] for row in paths}) != 1:
        raise ValueError('single-ID comparison needs a shared lead')
    rows = ([list(combinations(sorted(row), 2)) for row in paths]
            if paired else [row[1:] for row in paths])
    keys = sorted(set().union(*rows))
    return np.array([[int(v in row)/np.sqrt(len(row)) for v in keys] for row in rows])


def keys(rng, draws, d, length):
    """One matrix and one sequence of vectors per key."""
    return (rng.standard_normal((draws, d, d)),
            rng.standard_normal((draws, length, d)))


def projected(g, v, basis):
    return (basis.T@g@basis, v@basis)


def fields(features, g, v):
    """Returns p-values by method x wording x key. No candidate-dependent calibration."""
    f = features
    if not f or len(g) != len(v):
        raise ValueError('empty field or unpaired keys')
    n = len(g)
    flat = g.reshape(n, -1)
    weights = v[:, 0]
    lens = np.array([len(row.raw) for row in f])
    rank = np.array([row.rank for row in f])
    if max(lens) > v.shape[1]:
        raise ValueError('insufficient positional keys')
    p = np.ones((len(METHODS), len(f), n))
    for j, attr in enumerate(('p', 'c', 'q')):
        z = np.stack([getattr(row, attr).ravel() for row in f])
        p[j] = ndtr(-(z@flat.T))
        p[j, np.linalg.norm(z, axis=1) < 1.-1.e-7] = 1.
    mean = np.stack([row.mean for row in f])
    p[3] = ndtr(-(mean@weights.T))
    p[3, np.linalg.norm(mean, axis=1) < 1.-1.e-7] = 1.
    raw = np.zeros((len(f), v.shape[1], v.shape[2]))
    for i, row in enumerate(f):
        raw[i, :len(row.raw)] = row.raw
    p[4] = ndtr(-(raw.reshape(len(f), -1)@v.reshape(n, -1).T))
    outer = (weights[:, :, None]*weights[:, None, :]).reshape(n, -1)
    proj = np.stack([row.p.ravel() for row in f])*np.sqrt(rank[:, None])
    energy = np.maximum(0., proj@outer.T)
    p[5] = gammainc(np.maximum(rank[:, None], 1)/2., energy/2.)
    p[5, rank == 0] = 1.
    p[:, lens < 2] = 1.
    return p


def blind(text, encoder, seed):
    """Single visible text, one fixed key. Return a p-value per method."""
    parts = split_text(text)
    if len(parts) < 2:
        return {name: 1. for name in METHODS}
    x = np.stack([unit(encoder.encode(t).astype(float)) for t in parts])
    g, v = keys(np.random.default_rng([49221, seed]), 1, x.shape[1], len(x))
    p = fields([geometry(x)], g, v)[:, 0, 0].tolist()
    return dict(zip(METHODS, p, strict=True))
