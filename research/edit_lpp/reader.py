"""Two-jump EXP reader. Only the canonical text and an instance of ProjectedRace are needed."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import gammaincc, gammaln

from wassermark.exp_scan import contributions, detect as one, peak_sums, scan_sf
from wassermark.wordcode import MIN_WORDS, words

CAP = 6
JUMPS = [d for d in range(-CAP, CAP+1) if d]
PAIRS = np.array(list(product(JUMPS, repeat=2)), dtype=int)
WEIGHT = (2.**(-np.abs(PAIRS))/(2*(1-2.**-CAP))).prod(axis=1)
assert abs(WEIGHT.sum()-1.) < 1e-14


def gram(m, t):
    """Laguerre upper Gram entries in order 00, 01, 02, 11, 12, 22."""
    m, t = np.broadcast_arrays(np.asarray(m), np.asarray(t, dtype=float))
    if m.dtype.kind not in "iu" or np.any(m < 3) or np.any(~np.isfinite(t)) or np.any(t <= 0):
        raise ValueError("expected m>=3 and a positive finite threshold")
    a = np.abs(m-5).astype(float)+1.
    z = t-a
    q = gammaincc(a, t)
    g = np.exp(a*np.log(t)-t-gammaln(a))
    h01 = -g/np.sqrt(a)
    h02 = g*(z-1)/np.sqrt(2*a*(a+1))
    h11 = q + g*(z+1)/a
    h12 = -g*(z*z+a)/(a*np.sqrt(2*(a+1)))
    h22 = q + g*(z*z*(z-1)+(a+2)*z+3*a+2)/(2*a*(a+1))
    return q, h01, h02, h11, h12, h22


def lpp_sf(m, t):
    """Tail for two strictly internal changes in alignment and m contributions."""
    m, t = np.broadcast_arrays(np.asarray(m), np.asarray(t, dtype=float))
    if np.isnan(t).any():
        raise ValueError("threshold is NaN")
    a, b, c, d, e, f = gram(m, np.where(np.isfinite(t) & (t > 0), t, 1.))
    tail2 = a+d-a*d+b*b
    det = a*(d*f-e*e) - b*(b*f-c*e) + c*(b*e-c*d)
    tail3 = tail2+f-(a+d)*f+c*c+e*e+det
    tail = np.where(m == 3, a, np.where(m == 4, tail2, tail3))
    return np.where(t <= 0, 1., np.where(np.isposinf(t), 0., np.clip(tail, 0., 1.)))


def peak(a, b, c, m):
    """Vectorized prefix maxima over 1 <= k < l <= m-1. Last axis may be zero padded."""
    if a.shape != b.shape or b.shape != c.shape or a.shape[-1] < 3:
        raise ValueError("three arrays, each containing at least three positions")
    m = np.asarray(m, dtype=int)
    if np.any((m < 3) | (m > a.shape[-1])):
        raise ValueError("invalid matched length")
    positions = np.arange(a.shape[-1])
    first = np.maximum.accumulate(np.cumsum(a-b, axis=-1)[..., :-2], axis=-1)
    second = np.cumsum(b-c, axis=-1)[..., 1:-1]
    viable = np.arange(2, a.shape[-1]) < m[..., None]
    left = np.max(np.where(viable, first+second, -np.inf), axis=-1)
    right = np.sum(np.where(positions < m[..., None], c, 0.), axis=-1)
    return left+right


def field(race, ids, presence=False):
    """Window h carries the table cell (i+h, observed token i), h in [-12,12]."""
    n = len(ids)
    raw = np.full((4*CAP+1, n), .5)
    for h in range(-2*CAP, 2*CAP+1):
        for j in range(max(-h, 0), n):
            raw[h+2*CAP, j] = race.uniform(j+h, ids[j])
    out = contributions(raw)
    return out[1:] if presence else out


def rows(table):
    n = table.shape[-1]
    cumulative_neg = np.cumsum(np.maximum(-PAIRS, 0), axis=1)
    m = n-cumulative_neg[:, 1]
    retained = m >= 3
    if not retained.any():
        raise ValueError("at least three observations required")
    h = np.cumsum(PAIRS[retained], axis=1)
    positions = cumulative_neg[retained, :, None] + np.arange(n)
    # Right padding is ignored by peak. Every position used in a real sum is valid.
    right = table[:, h[:, :, None]+2*CAP, positions.clip(max=n-1)]
    a = np.broadcast_to(table[:, None, 2*CAP], right[:, :, 0].shape)
    return (a, right[:, :, 0], right[:, :, 1]), m[retained], retained


def two_scores(table):
    parts, m, retained = rows(table)
    maximum = peak(*parts, m)
    scores = lpp_sf(m, maximum)
    penalty = (m-1)*(m-2)/2
    naive = np.minimum(1., penalty*gammaincc(m, maximum))
    return scores, naive, retained


@dataclass(frozen=True)
class Hit:
    p: float
    code: int | None
    depth: int


def choose(values, profiles, previous):
    """Weighted Bonferroni over q<=1 and q=2, with one or two directions."""
    candidate = values / WEIGHT[profiles]
    i, j = np.unravel_index(candidate.argmin(), candidate.shape)
    p = float(candidate[i, j]) * len(candidate) / .4
    if previous.p/.6 <= p:
        return Hit(min(1., previous.p/.6), previous.guess, 1 if previous.shift else 0)
    return Hit(min(1., p), None if len(candidate)==1 else int(i), 2)


def evaluate(race, text, presence=False):
    original = one(race, text, presence=presence, cap=CAP)
    ids = race.ids(text)
    if len(ids) < 3 or len(words(text)) < MIN_WORDS:
        return {k: Hit(1., None, 0) for k in ("B1", "B1b", "penalty", "absolute")}, None
    raw = field(race, ids, presence)
    values, naive, profiles = two_scores(raw)
    out = {
        "B1": Hit(original.p, original.guess, 1 if original.shift else 0),
        "B1b": choose(values, profiles, original),
        "penalty": choose(naive, profiles, original),
    }
    # Absolute test: preserve sign even if the best scan direction differs.
    z = raw[:, 2*CAP].sum(axis=-1)
    out["absolute"] = Hit(original.p_abs, None if presence else int(z.argmax()), 0)
    return out, raw


def diagnostic(table, changes):
    """Known-size profile. Requires original lengths and is *not* usable in blind detection."""
    if table is None:
        return Hit(1., None, -1)
    jumps = [d for d in changes if d]
    n = table.shape[-1]
    if any(abs(d) > CAP for d in jumps):
        return Hit(1., None, -1)
    if not jumps:
        tail = gammaincc(n, table[:, 2*CAP].sum(axis=-1))
    elif len(jumps) == 1:
        d = jumps[0]
        m = n+min(d, 0)
        if m < 1:
            return Hit(1., None, -1)
        v = peak_sums(table[:, 2*CAP, :m], table[:, 2*CAP+d, n-m:])
        tail = scan_sf(m, v)
    else:
        profiles = np.all(PAIRS == jumps, axis=1)
        parts, m, retained = rows(table)
        which = np.flatnonzero(profiles[retained])
        if len(which) == 0:
            return Hit(1., None, -1)
        index = which[0]
        v = peak(*(x[:, index] for x in parts), m[index])
        tail = lpp_sf(m[index], v)
    return Hit(min(1., len(table)*float(tail.min())), None if len(table)==1 else int(tail.argmin()),
               len(jumps))
