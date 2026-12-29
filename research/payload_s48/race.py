"""One causal pass over available logits. Only the emitted text is read back."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from wassermark.local_race import LocalRace, VOCAB
from wassermark.projected_race import weighted_choice
from wassermark.projector import QwenProjector
from wassermark.wordcode import lexical_text, words
from .code import Field, index


class Projection:
    """Identify both B4c word-head groups and the original local control."""

    def __init__(self, tok):
        self.tok = tok
        self.project = QwenProjector(self)
        self.starts = lru_cache(maxsize=16384)(lambda x: tok.id_to_token(x).startswith("Ġ"))

    address = staticmethod(LocalRace.address)

    def ids(self, text):
        return self.tok.encode(lexical_text(text), add_special_tokens=False).ids

    def __call__(self, prefix, ids):
        if any(t >= VOCAB for t in prefix):
            return None
        raw = self.tok.decode(prefix, skip_special_tokens=False)
        pos = len(words(raw))
        addr, codes = self.project(prefix, ids)
        heads = [x if x is not None and (not pos or self.starts(x)) else None for x in codes]
        return pos, heads, addr, codes


def grouped(codes, p):
    options = {}
    for j, c in enumerate(codes):
        if p[j] > 0:
            options.setdefault(c, []).append(j)
    return options


def temper(q):
    """Minimum inverse temperature from .8 to 1 under both bounds."""
    logp = np.log(q)

    def at(beta):
        logq = beta*logp
        z = np.exp(logq)
        z /= z.sum()
        return z, float(z @ (np.log(z)-logp)), float(np.max(z/q))

    lo, hi = .8, 1.
    z, kl, ratio = at(lo)
    if kl <= .02 and ratio <= 3.:
        return z, kl
    best, price = q, 0.
    for _ in range(32):
        beta = (lo+hi)/2
        z, kl, ratio = at(beta)
        if kl <= .02 and ratio <= 3.:
            hi, best, price = beta, z, kl
        else:
            lo = beta
    return best, price


@dataclass
class Chance:
    heads: list
    mass: dict
    other: list
    cutoff: float
    total: float
    price: float

    @staticmethod
    def make(codes, p, *, tilted=False):
        groups = grouped(codes, p)
        other = groups.pop(None, [])
        if not groups:
            return None
        masses = np.array([math.fsum(p[j] for j in g) for g in groups.values()])
        a, b = math.fsum(masses), math.fsum(p[j] for j in other)
        q = masses/a
        z, kl = temper(q) if tilted and len(q)>1 else (q, 0.)
        # Use b rather than 1-P even when the skip probability is tiny.
        cutoff = math.log1p(a/b) if b else math.inf
        return Chance(list(groups), dict(zip(groups, z, strict=True)), other,
                      cutoff, a/(a+b), kl)


def choose(candidates, probs, rng):
    return int(candidates[weighted_choice(np.asarray(probs)[candidates], rng)])


class Sampler:
    """G is the independent gate. C and T keep elapsed time across skipped heads."""

    def __init__(self, tok, seed, bits, value, rng, mode="C"):
        if mode not in ("G", "C", "T"):
            raise ValueError("unknown mode")
        self.projection = Projection(tok)
        self.field = Field(seed)
        self.message = index(bits, value)
        self.mode, self.rng = mode, rng
        self.left = {}
        self.finished = set()
        self.divergence = 0.

    def draw(self, probability, ids, prefix):
        return self.compete(probability, ids, self.projection(prefix, ids))

    def compete(self, probability, ids, views):
        if views is None or views[0] in self.finished:
            return int(ids[weighted_choice(probability, self.rng)])
        pos, codes, _, _ = views
        race = Chance.make(codes, probability, tilted=self.mode == "T")
        if race is None:
            return int(ids[weighted_choice(probability, self.rng)])
        self.divergence += race.total*race.price
        if self.mode == "G" and race.other and self.rng.random() >= race.total:
            return int(ids[choose(race.other, probability, self.rng)])
        for h in race.heads:
            if (pos,h) not in self.left:
                self.left[pos,h] = self.field.time(pos, h, self.message)
        arrival, h = min((self.left[pos,x]/race.mass[x], x) for x in race.heads)
        if self.mode != "G" and arrival >= race.cutoff:
            for x in race.heads:
                self.left[pos,x] = max(0., self.left[pos,x]-race.mass[x]*race.cutoff)
            return int(ids[choose(race.other, probability, self.rng)])
        self.finished.add(pos)
        group = [i for i, t in enumerate(codes) if t == h]
        return int(ids[choose(group, probability, self.rng)])
