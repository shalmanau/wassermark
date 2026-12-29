"""S5: an affine message on unordered lexical clock events.

The upper five bits of an event's uniform draw are displaced by a random
binary linear map of the whole message. The decoder only reads those bits.
See research/walsh_clock for assumptions, controls and experimental status.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import struct
import threading

import numpy as np
from scipy.stats import binom

from .clock_race import Classes, ClockRace, ClockSampler
from .wordcode import MIN_WORDS, words

B = 5
Q = 1 << B
WEIGHTS = np.array([math.floor(-16*math.log1p(-(i+.5)/Q)) for i in range(Q)],
                   dtype=np.int64)
RAW = struct.Struct('<Q6H')
PARITY = np.fromiter((i.bit_count() & 1 for i in range(1 << 16)), dtype=np.uint8)


def fwht(values):
    """Unnormalised transform in natural binary order."""
    y = np.array(values, dtype=np.int64, copy=True, order='C')
    if y.ndim != 1 or len(y) == 0 or len(y) & (len(y)-1):
        raise ValueError('Power-of-two vector required')
    d = 1
    while d < len(y):
        pairs = y.reshape(-1, d*2)
        a, b = pairs[:, :d], pairs[:, d:]
        tmp = a.copy()
        np.add(a, b, out=a)
        np.subtract(tmp, b, out=b)
        d *= 2
    return y


SPECTRUM = fwht(WEIGHTS)
SIGNED = SPECTRUM[None, :] * (1-2*PARITY[
    np.arange(Q)[:, None] & np.arange(Q)[None, :]].astype(np.int64))


def scores(symbols, rows, bits, *, single=False):
    """All candidate sums, with integer arithmetic also when images collide."""
    n = len(symbols)
    if bits not in (8, 16) or symbols.shape != (n,) or rows.shape != (n, B):
        raise ValueError('Invalid event dimensions')
    entries = np.zeros(1 << bits, dtype=np.int64)
    if single:
        np.add.at(entries, rows[:, -1], 2*(symbols.astype(np.int64) >> (B-1))-1)
        return (n + fwht(entries))//2
    addresses = np.zeros((n, Q), dtype=np.uint16)
    for i in range(B):
        half = 1 << i
        addresses[:, half:half*2] = addresses[:, :half] ^ rows[:, i, None]
    np.add.at(entries, addresses.ravel(), SIGNED[symbols].ravel())
    return fwht(entries)//Q


class ScoreLaw:
    """Positive convolution for a fair independent sequence of 32-symbol scores.

    The distribution is extended on demand. Only the useful part of each
    survival curve is cached. Trimming the cache never alters the next PMF.
    """
    def __init__(self):
        self.kernel = np.bincount(WEIGHTS)/Q
        self.mass = np.array([1.])
        self.rows = [(0, self.mass)]
        self.lock = threading.RLock()

    def _extend(self):
        self.mass = np.convolve(self.mass, self.kernel)
        tail = self.mass[::-1].cumsum()[::-1]
        low = int(np.searchsorted(self.mass.cumsum(), 1.e-18))
        high = len(tail) - int(np.searchsorted(tail[::-1], 1.e-24))
        self.rows.append((low, tail[low:high].copy()))

    def sf(self, n, s):
        """Conservative evaluation of Pr(sum >= s); key bits are not sampled here."""
        if n < 0:
            raise ValueError('Negative count')
        if s <= 0:
            return 1.
        if s > n*int(WEIGHTS[-1]):
            return 0.
        with self.lock:
            while len(self.rows) <= n:
                self._extend()
            lo, values = self.rows[n]
        if s < lo:
            return 1.
        p = float(values[s-lo]) if s < lo+len(values) else 1.e-24
        # A nonnegative convolution (at most len(kernel) products per entry)
        # followed by one cumulative sum. Round outward, including subnormal loss.
        ops = 4*len(self.kernel)*max(n, 1)
        u = ops*np.finfo(np.float64).eps
        return float(min(1., p/(1.-u) + 1.e-200))


LAW = ScoreLaw()


@lru_cache(maxsize=4096)
def tail(n, s, single=False):
    if single:
        return float(binom.sf(s-1, n, .5))
    return LAW.sf(n, s)


@dataclass(frozen=True)
class Decoding:
    guess: int
    p: float
    tied: int
    units: int
    types: int

    def accepted(self, alpha=.01):
        return self.guess if self.p <= alpha else None


def decide(values, *, units, types, count_words, single=False, score_law=None):
    best = int(values.argmax())
    s = int(values[best])
    p = 1.
    if count_words >= MIN_WORDS and units:
        # A custom law only describes the full 32-symbol score. The sign-only
        # ablation always uses its own binomial law.
        upper = (tail(units, s, single) if single or score_law is None
                 else score_law.sf(units, s))
        p = min(1., len(values)*upper)
    return Decoding(best, p, int(np.count_nonzero(values == s)), units, types)


class WalshClock(ClockRace):
    """Reader and encoder. One fresh 32-byte key is needed per experimental session."""

    def __init__(self, classes: Classes, key: bytes, *, bits=8, message=None, mirror=False):
        super().__init__(classes, key)
        if bits not in (8, 16):
            raise ValueError('Choose an 8- or 16-bit payload')
        if message is not None and (not isinstance(message, int) or not 0 <= message < 1 << bits):
            raise ValueError('Message outside the declared alphabet')
        self.bits, self.message, self.mirror = bits, message, mirror
        self._tag = b'S5.Clock.v1'+bytes([bits])

    def _material(self, code, index):
        return hashlib.blake2b(struct.pack('<Q', index)+code, key=self._key,
                               person=self._tag, digest_size=RAW.size).digest()

    def uniform(self, code, index):
        """Only this operation needs the message. The remaining 47 bits are private jitter."""
        if self.message is None:
            raise ValueError('Message required to generate')
        x, *labels, group = RAW.unpack(self._material(code, index))
        m = self.message
        if self.mirror:
            if (m >> (group & (self.bits-1))) & 1:
                x ^= (1 << 64)-1
        else:
            shift = sum(((m & a).bit_count() & 1) << j for j, a in enumerate(labels))
            x ^= shift << (64-B)
        return ((x >> 12)+.5)*2.**-52

    def sampler(self, rng):
        if self.message is None:
            raise ValueError('Message required to generate')
        return ClockSampler(self, rng)

    def tables(self, counts):
        """The message and generation order are intentionally absent from this path."""
        if any(not c or n <= 0 for c, n in counts.items()):
            raise ValueError('Invalid class histogram')
        raw = b''.join(self._material(c, j) for c, n in counts.items() for j in range(n))
        # RAW holds one uint64, five uint16 labels and one uint16 selector.
        a = np.frombuffer(raw, dtype='<u2').reshape(-1, 10)
        symbols = a[:, 3] >> (16-B)
        if self.mirror:
            row = np.left_shift(np.uint16(1), a[:, 9] & (self.bits-1))
            rows = np.broadcast_to(row[:, None], (len(a), B))
        else:
            rows = a[:, 4:9] & ((1 << self.bits)-1)
        return symbols, rows

    def detect(self, text: str, *, single=False):
        counts = self.classes.histogram(text)
        symbols, rows = self.tables(counts)
        values = scores(symbols, rows, self.bits, single=single)
        return decide(values, units=len(symbols), types=len(counts),
                      count_words=len(words(text)), single=single)
