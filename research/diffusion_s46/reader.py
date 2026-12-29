"""S46. Same-row controls, limited to the public S36 rim1 observations."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import betainc, gammaincc, gammaln, ndtr, ndtri

from wassermark.word_tracks import M, cutoffs, tail
from wassermark.wordcode import MIN_WORDS, words

from .train import forecast

METHODS = ("rim1", "exp", "normal", "skip", "S46-D", "S46-N")
ALPHAS = (.01, .001)


@lru_cache(maxsize=256)
def _weights(k, j):
    i = np.arange(k, dtype=float)
    return i, np.log(betainc(j, k-i, .5))-gammaln(1+i)


def contrast_tail(k, j, s):
    """Pr[Gamma(k)-Gamma(j) >= s], independent unit-rate gammas, shape 0 a point mass."""
    if k < 0 or j < 0:
        raise ValueError("invalid shape")
    s = np.asarray(s, dtype=float)
    if not (k or j):
        return (s <= 0).astype(float)
    if not j:
        return gammaincc(k, np.maximum(s, 0.))
    if not k:
        return 1.-gammaincc(j, np.maximum(-s, 0.))

    def positive(a,b,x):
        if not len(x):
            return np.empty(0)
        i, w = _weights(a,b)
        z = np.where(x == 0., -np.inf, np.log(np.maximum(x, 1.e-300)))
        with np.errstate(invalid="ignore"):
            v = np.where(i == 0., 0., z[:, None]*i)
        return np.minimum(1., np.exp(v + w - x[:, None]).sum(axis=1))

    out = np.empty_like(s)
    mask = s >= 0.
    out[mask] = positive(k,j,s[mask])
    out[~mask] = 1.-positive(j,k,-s[~mask])
    return out


@dataclass
class Layout:
    wc: int
    # Positions [0,n) are targets. Extra controls occupy subsequent distinct cells.
    n: int
    cells: list
    weights: np.ndarray
    positives: np.ndarray
    negatives: np.ndarray
    coverage: int
    hard: int
    correct: int
    top: int

    def info(self):
        return dict(words=self.wc,n=self.n,coverage=self.coverage,hard=self.hard,
                    match=self.correct,top=self.top,var=float(self.weights@self.weights))


def layout(race, table, text, limit=None):
    """All word heads except the first two, at ALL original TrackRace addresses."""
    terms = words(text)[:limit]
    enc = race.tok.encode(" ".join(terms), add_special_tokens=False)
    ids = enc.ids
    addresses = race.addresses(ids)
    starts = [i for i,t in enumerate(enc.tokens) if t.startswith("Ġ")]
    if len(starts) != max(0,len(terms)-1):
        raise ValueError("unexpected word splitting")
    n = max(0, len(starts)-1)
    cells = [(addresses[i],ids[i]) for i in starts[1:]]
    weights = [1.]*n
    negative, positive = [], []
    coverage = hard = correct = top = 0
    for j in range(n):
        context, target = cells[j]
        forecasts, m = forecast(table, terms, j+2)
        coverage += bool(forecasts)
        hard += int(m is not None)
        top += int(bool(forecasts) and forecasts[0][0] == target)
        if m == target:
            correct += 1
        else:
            positive.append(j)
        for t, p in forecasts:
            if t == target:
                weights[j] -= p
            else:
                if t == m:
                    negative.append(len(cells))
                cells.append((context,t))
                weights.append(-p)
    assert len(set(a for a,t in cells[:n])) == n
    assert len(set(cells)) == len(cells) and len(negative) == hard-correct
    return Layout(len(terms),n,cells,np.asarray(weights),np.asarray(positive,dtype=int),
                  np.asarray(negative,dtype=int),coverage,hard,correct,top)


def _guard(p, count):
    # Kolmogorov discrepancy of a midpoint-uniform cell is <= 2^-53. This
    # accounts for the ideal grid, not numerical library errors or key reuse.
    return np.minimum(1., p + count*2.**-53)


def evaluate(x, u):
    """Rows are distinct key cells, columns are independent repeated trials."""
    u = np.asarray(u, dtype=float)
    if u.ndim != 2 or u.shape[0] != len(x.cells):
        raise ValueError("one row per cell is required")
    if x.wc < MIN_WORDS:
        return np.ones((u.shape[1], len(METHODS)))
    r = np.searchsorted(cutoffs(3), np.floor(u[:x.n]*M), side="right").sum(axis=0)
    rim = np.array([tail(x.n,int(s),3) for s in r])
    f, z = -np.log1p(-u), ndtri(u)
    plain = _guard(gammaincc(x.n, f[:x.n].sum(axis=0)), x.n)
    normal = _guard(ndtr(-z[:x.n].sum(axis=0)/np.sqrt(x.n)), x.n)
    k,j = len(x.positives),len(x.negatives)
    pos = f[x.positives].sum(axis=0)
    skip = _guard(contrast_tail(k,0,pos),k)
    diff = pos - f[x.negatives].sum(axis=0)
    d = _guard(contrast_tail(k,j,diff), k+j)
    sn = _guard(ndtr(-(x.weights@z)/np.linalg.norm(x.weights)),len(x.cells))
    return np.column_stack((rim,plain,normal,skip,d,sn))


def read(race, table, text, limit=None):
    x = layout(race, table, text, limit)
    u = np.fromiter((race.uniform(a,t) for a,t in x.cells), float, count=len(x.cells))
    p = evaluate(x,u[:,None])[0]
    return x.info(),dict(zip(METHODS,p.tolist(),strict=True))
