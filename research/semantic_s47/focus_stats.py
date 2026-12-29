"""Fresh-key exact marginals and paired simulation of S47-B; math in FOCUS.md."""
from __future__ import annotations

from itertools import combinations
import numpy as np
from scipy.special import ndtr, ndtri, owens_t, log_ndtr, gammaincinv
from scipy.signal import fftconvolve

ALPHAS = (.01, .001)
LENGTHS = (6, 9, 12)
SEEDS = (2027, 2039, 2053)
SERIES = 8192
SIGNALS = ("focus", "slope", "mean")
PAIRS = (("focus", 0), ("slope", 1), ("mean", 2), ("matched", 2))
FEATURES = tuple(k for k, _ in PAIRS) + ("ideal", "perfect", "mean4", "focus4", "neutral")
COND = ("source", "transfer", "both")
TESTS = ("fisher", "normal")


def conditional_tail(z, r):
    """P(Z>=z) where the selected index is the winner of a pair of unit projections."""
    r = np.clip(np.asarray(r), -1., 1.)
    z = np.asarray(z)
    with np.errstate(divide="ignore"):
        a = r/np.sqrt(1 - r*r)
    return ndtr(-z) + owens_t(z, a[..., 0, None]) + owens_t(z, a[..., 1, None])


def convolution(r, alpha, test="fisher", bins=None):
    """Rectangle rounding enclosures in exact arithmetic, not interval arithmetic for FFT."""
    n = len(r)
    if test == "fisher":
        bins = bins or 8192
        q = float(gammaincinv(n, alpha))
        z = ndtri(np.exp(-np.linspace(0., q, bins+1)))
        leftover = 0.
    elif test == "normal":
        bins = bins or 32768
        q = 9*n + np.sqrt(n)*ndtri(alpha)
        z = 9. - np.linspace(0., q, bins+1)
        # Cases with z>9 fall outside the grid. The skew-normal density is <= 2phi.
        leftover = 2*n*ndtr(-9.)
    else:
        raise ValueError(test)
    p = np.diff(conditional_tail(z, r), axis=-1)
    if not np.all(np.isfinite(p)) or p.min() < -1e-10:
        raise ValueError("Nonmonotone cdf")
    # Truncate the polynomial after every product. Only sums of nonnegative powers occur.
    total = np.ones(1)
    for marginal in np.maximum(p, 0.):
        total = fftconvolve(total, marginal)[:bins]
    return np.array([max(0., total[:bins+1-n].sum()), min(1., total.sum()+leftover)])


def pair_indices(v):
    """Select the widest pair of EN projections, without consulting the channel."""
    n, k, d = v.shape
    pairs = np.array(list(combinations(range(k), 2)))
    score = np.sum((v[:, pairs[:, 0]] - v[:, pairs[:, 1]])**2, axis=-1)
    return pairs[np.argmax(score, axis=1)]


def pair_geometry(x):
    """Each sentence carries two choices, each with a unit EN and DE vector."""
    if x.ndim != 4 or x.shape[1:3] != (2,2):
        raise ValueError(x.shape)
    delta = x[:, 0] - x[:, 1]  # [sentence, channel, feature]
    length = np.linalg.norm(delta, axis=-1)
    # Same vectors cannot reveal a selection. Use an independent coin in simulation.
    direction = np.divide(delta, length[...,None], out=np.zeros_like(delta),
                          where=length[...,None] > 1e-10)
    r = np.einsum("nd,nijd->nji", direction[:, 0], x)
    r[:, :, 1] *= -1
    r = np.clip(r, -1., 1.)
    coherence = (direction[:, 0]*direction[:, 1]).sum(axis=-1)
    rbar = .5 * length[:, 1] * coherence
    if not np.allclose(r[:, 1].mean(axis=-1), rbar, atol=1e-10, rtol=0.):
        raise ArithmeticError("Wrong orientation in cosine check")
    return dict(r=r, half_gap=length/2., cosine=coherence,
                own=(x[:, :, 0]*x[:, :, 1]).sum(axis=-1))


def choices(v):
    ident = np.arange(len(v))[:, None]
    ids = {name: pair_indices(v[:, :, 0, j]) for name, j in PAIRS if name != "matched"}
    ids["matched"] = ids["focus"]
    geom = {name: pair_geometry(v[ident, ids[name], :, j]) for name, j in PAIRS}
    zero = v[:, 0, :, 0]
    geom["ideal"] = pair_geometry(np.stack((zero, -zero), axis=1))
    geom["perfect"] = pair_geometry(np.repeat(np.stack((zero, -zero), axis=1)[:, :, :1], 2, axis=2))
    return ids, geom


def projected(v, rng, draws):
    """Joint projections of all methods via the positive square root of the Gram matrix."""
    n, k, b, f, d = v.shape
    u = v.reshape(n, -1, d)
    gram = u @ u.swapaxes(-1,-2)
    values, basis = np.linalg.eigh(gram)
    if values.min() < -1e-7:
        raise ArithmeticError("The Gram matrix should be PSD")
    factor = basis * np.sqrt(np.where(values>1e-12, values, 0.))[:,None,:]
    z = rng.normal(size=(n, draws, k*b*f))
    return (z @ factor.swapaxes(-1,-2)).reshape(n, draws, k, b, f)


def outcomes(scores, ids, geom, rng):
    n, num, k = scores.shape[:3]
    sentences = np.arange(n)[:,None]
    draws = np.arange(num)
    for name, j in PAIRS:
        proj = scores[:, :, :, :, j]
        a, b = ids[name].T
        left = proj[sentences, draws, a[:, None]]
        right = proj[sentences, draws, b[:, None]]
        tie = geom[name]["half_gap"][:, 0, None] <= 5e-11
        choose = np.where(tie, rng.uniform(size=(n,num))<.5, left[:, :, 0]>right[:, :, 0])
        yield name, np.where(choose[...,None], left, right)
    first = scores[:, :, 0, :, 0]
    marked = first*np.sign(first[:, :, 0, None])
    yield "ideal", marked
    yield "perfect", np.repeat(marked[:, :, :1], 2, axis=2)
    for name, j in (("mean4", 2), ("focus4", 0), ("neutral", 0)):
        ix = (rng.integers(0,k,size=(n,num)) if name=="neutral"
              else np.argmax(scores[:, :, :, 0, j], axis=-1))
        yield name, scores[sentences, draws, ix, :, j]


def counts(z, lengths=LENGTHS):
    acc = np.empty((len(lengths),len(TESTS),len(ALPHAS),len(COND)), dtype=np.int64)
    for t, test in enumerate(TESTS):
        vals = np.cumsum(-log_ndtr(z) if test=="fisher" else -z, axis=0)
        for l, n in enumerate(lengths):
            for a, alpha in enumerate(ALPHAS):
                q = gammaincinv(n,alpha) if test=="fisher" else ndtri(alpha)*np.sqrt(n)
                good = vals[n-1] <= q
                acc[l, t, a] = (*good.sum(axis=0), good.all(axis=1).sum())
    return acc


def sample_article(v, article_id, ids, geom, seeds=SEEDS, draws=SERIES, lengths=LENGTHS):
    out = np.empty((len(seeds), len(FEATURES), len(lengths), len(TESTS), len(ALPHAS), len(COND)),
                   dtype=np.int64)
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng([47002, article_id, seed])
        projections = projected(v, rng, draws)
        for name, z in outcomes(projections, ids, geom, rng):
            out[i,FEATURES.index(name)] = counts(z,lengths)
        del projections
    return out


def describe_geometry(geom):
    return {name: dict(
        own=float(g["own"].mean()), source_gap=float(g["half_gap"][:, 0].mean()),
        transfer_gap=float(g["half_gap"][:, 1].mean()), cosine=float(g["cosine"].mean()),
        source_alignment=float(g["r"][:,0].mean()), transfer_alignment=float(g["r"][:,1].mean()),
        missing_source=int((g["half_gap"][:,0] <= 5e-11).sum()),
        missing_transfer=int((g["half_gap"][:,1] <= 5e-11).sum())) for name,g in geom.items()}
