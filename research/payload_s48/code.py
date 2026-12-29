"""Experimental S48. One positional letter per normalized word, not per raw token."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import struct

import numpy as np

from wassermark.walsh_clock import WEIGHTS as W, scores
from wassermark.wordcode import words


WIDTHS = (0, 8, 16)
OFFSET = {0: 0, 8: 256, 16: 65536}
Q = 32
HIGH = int(W.max())
MASK = (1 << 17) - 1
# Given d = projection of m xor m', choose the new TRUE symbol y maximizing
# the rival's advantage W[y xor d] - W[y]. A tie suffices to break the promise.
_DIFF = W[np.arange(Q)[:, None] ^ np.arange(Q)] - W
BEST = _DIFF.argmax(axis=1)
DAMAGE = _DIFF.max(axis=1)
PARITY = np.fromiter((i.bit_count() & 1 for i in range(1 << 17)), dtype=np.uint8)


def index(bits, value):
    if (bits not in WIDTHS or (not bits and value is not None)
            or (bits and (type(value) is not int or not 0 <= value < 1 << bits))):
        raise ValueError("Invalid width or value")
    return OFFSET[bits] + (value or 0)


class Null:
    """Exact integer convolutions. Keep only the upper tails as outward doubles."""

    def __init__(self):
        self._row = np.array([1], dtype=object)
        self._tail = [np.array([1., 0.])]

    def _extend(self, n):
        if not 0 <= n <= 512:
            raise ValueError("Study only: 0 to 512 words")
        while len(self._tail) <= n:
            old = self._row
            row = np.zeros(len(old)+HIGH, dtype=object)
            for x in W:
                row[x:x+len(old)] += old
            self._row = row
            den = 1 << (5*len(self._tail))
            raw = row[::-1].cumsum()[::-1]
            if raw[0] != den:
                raise ArithmeticError("wrong total mass")
            values = np.fromiter((v/den for v in raw), float, count=len(raw))
            self._tail.append(np.r_[np.minimum(1., np.nextafter(values, np.inf)), 0.])

    def tail(self, n, s):
        self._extend(n)
        return self._tail[n][np.clip(s, 0, HIGH*n+1)]

    @lru_cache(maxsize=4096)
    def cutoff(self, n, b, alpha):
        if b not in WIDTHS or alpha not in (.01, .001):
            raise ValueError("Unknown budget")
        self._extend(n)
        # 1/den is never exactly dyadic. Verify rounding cannot move the cutoff.
        den = (300 if alpha == .01 else 3000) << b
        a = self._tail[n]
        k = int(np.searchsorted(-a, -1/den, side="left"))
        if k and (a[k-1]*den < 1.+1e-12 or a[k]*den > 1.-1e-12):
            raise ArithmeticError("threshold requires exact comparison")
        return k

    def threshold_bounds(self, n, b, alpha, totals, largest):
        """Conditional bounds over fresh matrices for a hidden true-symbol tape."""
        extra = np.asarray(totals) - self.cutoff(n, b, alpha)
        clean = (extra >= 0) & (n >= 8)
        margin = extra - np.asarray(largest)
        possible = (margin >= 0) & (n >= 8)
        fail = np.zeros_like(margin, dtype=float)
        clean_fail = np.zeros_like(margin, dtype=float)
        for d in WIDTHS:
            k = self.cutoff(n, d, alpha)
            count = (1 << d) - int(d == b)
            fail += count*self.tail(n, k + margin - HIGH)
            clean_fail += count*self.tail(n, k + extra)
        return dict(clean_low=clean*np.maximum(0., 1.-clean_fail), clean_high=clean,
                    robust_low=possible*np.maximum(0., 1.-fail), robust_high=possible)


LAW = Null()


def project(rows, m):
    """Rows n × 5. A scalar message or a vector of rivals."""
    m = np.asarray(m, dtype=np.int64)
    r = np.asarray(rows, dtype=np.int64)
    dest = np.zeros((len(r),) + m.shape, np.uint8)
    for j in range(5):
        dest |= PARITY[np.bitwise_and.outer(r[:, j], m)] << j
    return dest


def symbols(e):
    """Five leading bits of exp(-e), clipping only rounding at 1."""
    return np.minimum(np.exp(-e)*Q, Q-1).astype(np.uint8)


def all_scores(base, rows):
    """Disjoint cosets 0, 256+[0,256), 65536+[0,65536)."""
    base = np.asarray(base, np.uint8)
    rows = np.asarray(rows, np.int64)
    return {0: np.array([W[base].sum()]), **{
        b: scores(base ^ project(rows, OFFSET[b]), rows & ((1 << b)-1), b)
        for b in (8, 16)}}


@dataclass(frozen=True)
class Read:
    bits: int
    value: int | None
    detected: bool
    p: float
    reason: str
    certified: bool = False
    witness: tuple[int, int] | None = None  # position, replacement BASE symbol


def counterexample(base, rows, margins, bits, value):
    """A breaking edit or None over every possible one-symbol substitution."""
    m = index(bits, value)
    gap = int(margins[bits][value or 0])
    shift = project(rows, m)
    truth = base ^ shift
    w = W[truth]
    i = int(w.argmax())
    if gap < w[i]:
        return i, int(shift[i])
    for b, remaining in margins.items():
        feasible = np.flatnonzero(remaining >= gap-2*HIGH)
        feasible = feasible[feasible + OFFSET[b] != m]
        for j in range(0, len(feasible), 256):
            choices = feasible[j:j+256]
            delta = project(rows, m ^ (OFFSET[b] + choices))
            gain = DAMAGE[delta]+w[:, None]-W[truth[:, None] ^ delta]
            broken = gain >= (gap-remaining[choices])[None, :]
            if broken.any():
                i, r = np.unravel_index(int(broken.argmax()), broken.shape)
                return int(i), int(shift[i] ^ BEST[delta[i, r]])
    return None


def read(base, rows, alpha=.01, *, certify=True):
    n = len(base)
    if n < 8:
        return Read(0, None, False, 1., "short")
    base, rows = np.asarray(base, np.uint8), np.asarray(rows, np.int64)
    if base.shape != (n,) or rows.shape != (n, 5) or np.any(base >= Q):
        raise ValueError("invalid input layout")
    totals = all_scores(base, rows)
    margins = {b: a-LAW.cutoff(n, b, alpha) for b, a in totals.items()}
    b = max(WIDTHS, key=lambda x: margins[x].max())
    rank = int(margins[b].max())
    # Logging an aggregate tail is valid even if the biggest integer margin
    # and smallest aggregated tail belong to different widths.
    p = min(1., *(float(3*(1 << k)*LAW.tail(n, int(a.max()))) for k, a in totals.items()))
    if rank < 0:
        return Read(0, None, False, p, "outside")
    if sum(np.count_nonzero(a == rank) for a in margins.values()) != 1:
        return Read(0, None, False, p, "tie")
    value = int(margins[b].argmax()) if b else None
    bad = counterexample(base, rows, margins, b, value) if certify else None
    return Read(b, value, True, p, "payload" if b else "presence", certify and bad is None, bad)


def heads(tok, text):
    return [tok.encode((" " if i else "")+w, add_special_tokens=False).ids[0]
            for i, w in enumerate(words(text))]


class Field:
    """Public deterministic seed for experiments, independent draws in the theory."""

    def __init__(self, seed):
        self.seed = int(seed)
        self.row = lru_cache(maxsize=512)(self._row)

    def _row(self, i):
        raw = hashlib.blake2b(struct.pack("<QI", self.seed, i), person=b"S48 map",
                              digest_size=20).digest()
        return np.frombuffer(raw, "<u4").astype(np.int64) & MASK

    def bits(self, i, token):
        raw = hashlib.blake2b(struct.pack("<QII", self.seed, i, token),
                              person=b"S48 symbol", digest_size=8).digest()
        return int.from_bytes(raw, "little") >> 12

    def base(self, i, token):
        return self.bits(i, token) >> 47

    def time(self, i, token, m):
        v = self.bits(i, token)
        shift = sum(((int(x) & m).bit_count() & 1) << j for j, x in enumerate(self.row(i)))
        u = ((v ^ (shift << 47))+.5)*2.**-52
        return -math.log(u)

    def layout(self, tok, text):
        ids = heads(tok, text)
        return (np.array([self.base(i, t) for i, t in enumerate(ids)], np.uint8),
                np.array([self.row(i) for i in range(len(ids))], np.int64).reshape(-1, 5))

    def detect(self, tok, text, alpha=.01):
        return read(*self.layout(tok, text), alpha)
