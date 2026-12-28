"""A blind T2 decoder. Text, frozen profile, tokenizer, corpus table and test tape only."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import struct
from time import process_time_ns

import numpy as np
from scipy.special import gammainc, gammaincc
from scipy.stats import binom

from research.pivot_choice.features import Model
from wassermark.clock_race import Classes
from wassermark.wordcode import lexical_text

BINS = 16
EDGES = 1 - np.exp2(-np.arange(1, BINS + 1))
MASS = np.diff(np.r_[0., EDGES, 1.])
CUTS = (EDGES * 2**52).astype(np.int64)
READERS = {"full": 4, "bag": 2, "global": 0}
BASELINES = ("F", "F-first", "C", "D", "cluster", "excess")
NAMES = (*READERS, *BASELINES)


class Features:
    """Summarize equivalent addresses without assuming the generation order."""

    def __init__(self, tok, opus):
        self.classes = Classes(tok)
        self.tok = tok
        self.opus = Model.load(opus)
        self.unigram = Counter()
        for idx, n in self.opus.counts[0].items():
            code = self.classes.code(idx)
            if code:
                self.unigram[code] += n
        self.total = sum(self.unigram.values())

    def __call__(self, text):
        s = lexical_text(text)
        ids = self.tok.encode(s, add_special_tokens=False).ids
        left = [j == 0 or self.tok.id_to_token(t).startswith("Ġ") for j, t in enumerate(ids)]
        right = left[1:] + [True] if ids else []
        counts, probability = Counter(), Counter()
        fragment = set()
        _, local = self.opus.features(self.tok, s, ids)
        for t, p, a, b in zip(ids, local, left, right, strict=True):
            c = self.classes.code(t)
            if not c:
                continue
            counts[c] += 1
            probability[c] += p
            if not a or not b:
                fragment.add(c)

        rows = []
        for c, n in sorted(counts.items()):
            un = self.unigram[c] / self.total
            u = int(np.searchsorted((.0001, .002, .01), un, side="right"))
            tr = int(np.searchsorted((.001, .05, .3), probability[c]/n, side="right"))
            for k in range(n):
                rep = 0 if n == 1 else (1 if k == 0 else 2)
                rows.append((c, k, (rep, u, tr, int(c in fragment))))
        return rows


class Profile:
    def __init__(self, histograms):
        self.hist = histograms

    @lru_cache(maxsize=256)
    def row(self, features):
        prior = MASS
        for stop, shrink in ((0, 1024), (1, 1024), (2, 2048), (4, 4096)):
            if stop > len(features):
                break
            observed = self.hist.get(features[:stop])
            if observed is not None:
                prior = (observed + shrink * prior) / (observed.sum() + shrink)
        score = np.rint(6 * np.log(.2 + .8 * prior / MASS)).astype(int)
        score -= score.min()
        if score.max() > 80:
            raise ValueError("unexpected score range")
        return score

    def dump(self, path):
        data = [[list(k), v.tolist()] for k, v in sorted(self.hist.items())]
        path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        return cls({tuple(k): np.asarray(v) for k, v in json.loads(path.read_text())})


def tape_cell(key, c, k):
    """Integer form of ClockRace.event, to avoid inverting exponential rounding."""
    digest = hashlib.blake2b(struct.pack("<Q", k)+c, key=key, person=b"T1.visible",
                             digest_size=8).digest()
    return int.from_bytes(digest, "little") >> 12


def null_tail(rows):
    if not 1 <= len(rows) <= 4096:
        raise ValueError("invalid test length")
    coeff = np.ones(1)
    for row in rows:
        coeff = np.convolve(coeff, np.bincount(row, weights=MASS))
    tail = coeff[::-1].cumsum()[::-1]
    eps = 512 * len(rows) * np.finfo(float).eps
    if abs(tail[0]-1.) > eps:
        raise ArithmeticError("lost null mass")
    return np.minimum(1., tail + eps)


def learned(features, profile, bins, width):
    rows = [profile.row(f[:width]) for f in features]
    tail = null_tail(rows)
    score = sum(row[b] for row, b in zip(rows, bins, strict=True))
    return float(tail[score])


@lru_cache(maxsize=256)
def components(n):
    k = np.arange(1, n+1)
    return k, binom.pmf(k, n, .5)


def controls(rows, cells):
    n = len(rows)
    # Continuous one-sided controls take lower ends of dyadic cells.
    u = cells * 2.**-52
    f = -np.log1p(-u)
    with np.errstate(divide="ignore"):
        e = -np.log(u)
    start = np.flatnonzero([k == 0 for _, k, _ in rows])
    j = len(start)
    size = np.diff(np.r_[start, n])
    de = np.add.reduceat(e, start)
    df = np.add.reduceat(f, start)
    with np.errstate(divide="ignore"):
        d = -np.log(gammainc(size, de)).sum()
        cluster = -np.log(gammaincc(size, df)).sum()
    excess = np.maximum(0., f - np.log(2)).sum()
    k, m = components(n)
    return {"F": gammaincc(n, f.sum()), "F-first": gammaincc(j, f[start].sum()),
            "C": gammainc(n, e.sum()), "D": gammaincc(j, d),
            "cluster": gammaincc(j, cluster),
            "excess": (m @ gammaincc(k, excess)) if excess > 0 else 1.}


def read(text, key, features, profile):
    """Report CPU time of full only, excluding ablations and other tests."""
    start = process_time_ns()
    rows = features(text)
    if not rows:
        return np.ones(len(NAMES)), (process_time_ns() - start) / 1e6
    cells = np.array([tape_cell(key, c, k) for c, k, _ in rows], dtype=np.int64)
    bins = np.searchsorted(CUTS, cells, side="right")
    sig = [f for _, _, f in rows]
    result = {"full": learned(sig, profile, bins, READERS["full"])}
    cpu = (process_time_ns() - start) / 1e6
    for name in ("bag", "global"):
        result[name] = learned(sig, profile, bins, READERS[name])
    result.update(controls(rows, cells))
    return np.array([result[k] for k in NAMES]), cpu
