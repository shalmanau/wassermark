"""Minimum-cost choice of ordinary formulations for a whole-word checksum.

The blind reader sees a single sequence of normalized words. Sentence
segmentation, the prompt and the candidate pool are encoder side only.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import pairwise
from math import isfinite

import numpy as np

from .wordcode import MIN_WORDS, Option, words


@dataclass(frozen=True)
class Path:
    text: str
    price: float
    indices: tuple[int, ...]


@dataclass(frozen=True)
class Reachable:
    costs: np.ndarray
    final: np.ndarray
    previous: list
    shifts: list
    choices: list

    @property
    def count(self):
        return int(np.isfinite(self.costs).sum())

    def recover(self, residue):
        if not 0 <= residue < len(self.costs):
            raise ValueError('bad residue')
        score = float(self.costs[residue])
        if not isfinite(score):
            return None
        index = int(self.final[residue])
        r = residue
        order = []
        for back, table in zip(self.previous[::-1], self.shifts[::-1], strict=True):
            order.append(index)
            before = int(back[index, r])
            r = (r - int(table[index, before])) % len(self.costs)
            index = before
        if r or index:
            raise ArithmeticError('bad lattice path')
        indices = tuple(reversed(order))
        text = ' '.join(group[i].text for group, i in zip(self.choices, indices, strict=True))
        return Path(text, score, indices)


class PhraseCode:
    """A fixed detector under a uniformly random offset, chosen before use."""

    def __init__(self, key, offset, *, modulus=401, pairs=True):
        if type(modulus) is not int or not 3 <= modulus <= 65535:
            raise ValueError('bad modulus')
        if type(offset) is not int or not 0 <= offset < modulus:
            raise ValueError('bad offset')
        if not isinstance(key, bytes) or not 1 <= len(key) <= 64:
            raise ValueError('bad key')
        self.key = key
        self.offset = offset
        self.modulus = modulus
        self.pairs = pairs

    def _weight(self, s):
        b = hashlib.blake2b(s.encode(), key=self.key, digest_size=8).digest()
        return int.from_bytes(b, 'little') % self.modulus

    def _sum(self, tokens):
        units = (a+' '+b for a,b in pairwise(tokens)) if self.pairs else tokens
        return sum(self._weight(x) for x in units) % self.modulus

    def read(self, text):
        v = words(text)
        if len(v) < MIN_WORDS:
            return None
        r = (self._sum(v)+self.offset) % self.modulus
        return r if r < 2 else None

    def table(self, choices):
        """Conditional on last variant, only the residue matters for the future.

        For transition i -> j we charge the new phrase and, in the pair
        detector, the bigram that crosses the visible sentence boundary.
        Time O(M * sum K_{t-1} K_t). All finite entries are reachable.
        """
        choices = [tuple(group) for group in choices]
        if not choices or any(not 1 <= len(g) < 65535 for g in choices):
            raise ValueError('expected nonempty groups')
        m = self.modulus
        prev = np.full((1, m), np.inf)
        prev[0, 0] = 0.
        endings = [None]
        shift_tables, backpointers = [], []
        for group in choices:
            tokens = [words(opt.text) for opt in group]
            if any(not t for t in tokens):
                raise ValueError('empty word projection')
            shifts = np.empty((len(group), len(endings)), np.int64)
            back = np.zeros((len(group), m), np.uint16)
            best = np.full((len(group), m), np.inf)
            for j, (opt, seq) in enumerate(zip(group, tokens, strict=True)):
                if not isinstance(opt, Option) or opt.cost < 0 or not isfinite(opt.cost):
                    raise ValueError('invalid option')
                inside = self._sum(seq)
                for i, last in enumerate(endings):
                    edge = self._weight(last+' '+seq[0]) if last and self.pairs else 0
                    shift = (inside + edge) % m
                    shifts[j, i] = shift
                    candidate = np.roll(prev[i], shift) + opt.cost
                    change = candidate < best[j]
                    best[j, change] = candidate[change]
                    back[j, change] = i
            prev = best
            endings = [seq[-1] for seq in tokens]
            shift_tables.append(shifts)
            backpointers.append(back)
        return Reachable(prev.min(axis=0), prev.argmin(axis=0), backpointers, shift_tables, choices)

    def send(self, table, bit):
        if type(bit) is not int or bit not in (0,1):
            raise ValueError('expected one bit')
        if len(table.costs) != self.modulus:
            raise ValueError('bad modulus')
        answer = table.recover((bit-self.offset) % self.modulus)
        if answer is not None and self.read(answer.text) != bit:
            raise ValueError('unreadable message or different key')
        return answer
