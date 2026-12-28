"""T1. Order-free sampling and reading from visible lexical frequencies.

One session covers a single answer. Start new clocks for each answer. The
marginal sampling argument concerns independent random tapes across answers.
A fixed key reused across prompts is not such a tape.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import math
import struct

import numpy as np
from scipy.special import gammaincc

from .prose_token import VOCAB
from .wordcode import lexical_text


class Classes:
    """A fixed many-to-one observation map. Empty codes have no clock."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.code = lru_cache(maxsize=VOCAB)(self._code)

    def _code(self, token: int) -> bytes:
        if not 0 <= token < VOCAB:
            return b''
        decoded = self.tok.decode([int(token)], skip_special_tokens=False)
        return lexical_text(decoded).encode()

    def histogram(self, text: str):
        ids = self.tok.encode(lexical_text(text), add_special_tokens=False).ids
        return Counter(code for t in ids if (code := self.code(t)))


class ClockRace:
    """Per-class Exp(1) tape shared by a generator and a blind reader."""

    def __init__(self, classes: Classes, key: bytes):
        if not isinstance(key, bytes) or len(key) != 32:
            raise ValueError('expected 32 bytes')
        self.classes = classes
        self._key = key

    def uniform(self, code: bytes, index: int) -> float:
        digest = hashlib.blake2b(struct.pack('<Q', index)+code, key=self._key,
                                person=b'T1.visible', digest_size=8).digest()
        return ((int.from_bytes(digest, 'little') >> 12)+.5) * 2.**-52

    def event(self, code: bytes, index: int) -> float:
        return -math.log(self.uniform(code,index))

    def intervals(self, counts):
        """Return all completed, first completed and one pending clock per type."""
        completed, first, following = [], [], []
        for code, n in sorted(counts.items()):
            if not code or n < 1:
                raise ValueError('invalid visible histogram')
            first.append(self.event(code, 0))
            completed.append(first[-1])
            completed.extend(self.event(code, i) for i in range(1, n))
            following.append(self.event(code, n))
        return completed, first, following

    def detect(self, text: str) -> dict:
        """One fixed test (F+L). The null is for a key independent of the text."""
        completed, _, following = self.intervals(self.classes.histogram(text))
        f = -math.fsum(math.log(-math.expm1(-e)) for e in completed)
        l = math.fsum(following)
        n, j = len(completed), len(following)
        p = float(gammaincc(n+j, f+l)) if n else 1.
        return dict(units=n, types=j, completed=f, following=l, p=p)


class ClockSampler:
    """Advance the selected branch even if there is only one possible class."""

    def __init__(self, race: ClockRace, rng):
        self.race = race
        self.rng = rng
        self.counts = Counter()
        self.residual = {}

    def draw(self, probability, ids) -> int:
        """Sample the token id, not its index. Positive masses need not sum to 1."""
        p = np.asarray(probability, dtype=np.float64)
        if p.ndim != 1 or len(p) != len(ids) or not np.isfinite(p).all() or p.min(initial=0.) < 0:
            raise ValueError('invalid distribution')
        total = p.sum()
        if not 0 < total < math.inf:
            raise ValueError('invalid total mass')
        # A private categorical coin chooses between the visible branch and
        # each individual unobservable option (punctuation, whitespace, EOS).
        cum = np.cumsum(p/total)
        probe = min(len(p)-1, int(cum.searchsorted(self.rng.random()*cum[-1], side='right')))
        code = self.race.classes.code
        if not code(int(ids[probe])):
            return int(ids[probe])

        groups = defaultdict(list)
        mass = defaultdict(float)
        for i, t in enumerate(ids):
            if p[i] > 0 and (c := code(int(t))):
                groups[c].append(i)
                mass[c] += float(p[i])/total
        dt, winner = math.inf, None
        r = self.residual
        for c, rate in mass.items():
            if c not in r:
                r[c] = self.race.event(c, 0)
            if rate and r[c]/rate < dt:
                dt, winner = r[c]/rate, c
        if winner is None:
            raise ArithmeticError('visible waiting time out of range')
        for c, rate in mass.items():
            r[c] = max(0., r[c]-dt*rate)
        self.counts[winner] += 1
        r[winner] = self.race.event(winner, self.counts[winner])
        candidates = groups[winner]
        if len(candidates) == 1:
            return int(ids[candidates[0]])
        cdf = np.cumsum(p[candidates])
        j = min(len(candidates)-1, int(cdf.searchsorted(self.rng.random()*cdf[-1], side='right')))
        return int(ids[candidates[j]])
