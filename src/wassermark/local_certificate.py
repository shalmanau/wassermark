"""Sufficient conditions for a single lexical edit to preserve a one-sided LocalRace hit.

See research/certificate/THEORY.md. No edit candidates or vocabulary enumeration.
The tokenizer is the specific Qwen3 lexical tokenizer checked at construction time.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import hashlib
from functools import lru_cache
import math

import numpy as np

from .local_race import LocalRace
from .wordcode import MIN_WORDS, words

# Hash of the unmodified tokenizer's compact tokenizers.Tokenizer.to_str() representation.
QWEN_SERIALIZED = "a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794"
SCALE = 1 << 26
RULES = ("discard", "count", "syntax")


@lru_cache(maxsize=2048)
def poisson_upper(n: int, units: int) -> float:
    """Upper bound on Q(n,x), x=(units-1)/2^26. Positive, outward-rounded Horner form."""
    if n < 1 or units <= 1:
        return 1.
    with localcontext() as ctx:
        ctx.prec = 48
        ctx.rounding = ROUND_CEILING
        x = Decimal(int(units)-1)/Decimal(SCALE)
        v = Decimal(1)
        for k in range(n-1, 0, -1):
            v = 1+x*v/k
        # Decimal.exp is correctly rounded to nearest, not directed.
        p = v*((-x).exp().next_plus())
        return min(1., math.nextafter(float(p), math.inf))


def optimize(cost, changes):
    """Min-plus convolution over all capacities in parallel. Zero occurrences are valid."""
    out = cost.copy()
    for e in range(1, changes.shape[1]):
        np.minimum(out[:, e:], cost[:, :-e]+changes[:, e, None], out=out[:, e:])
    return out


@dataclass
class Bounds:
    """Quantized lower bounds on S. Shapes are [rule, edit position, maximum new length]."""
    original: int
    original_n: int
    deleted: np.ndarray
    delete_n: np.ndarray
    substituted: np.ndarray
    substitute_n: np.ndarray
    inserted: np.ndarray
    words: int

    def summary(self):
        def worst(values, lengths):
            if self.words < MIN_WORDS:
                return 1.
            return max(poisson_upper(int(length), int(values[lengths == length].min()))
                       for length in np.unique(lengths))

        clean = poisson_upper(self.original_n, self.original) if self.words >= MIN_WORDS else 1.
        deleted = worst(self.deleted, self.delete_n) if self.words > MIN_WORDS else 1.
        out = {"clean": clean, "delete": max(clean, deleted)}
        for j, rule in enumerate(RULES):
            sub = []
            ins = []
            for k in range(1, self.inserted.shape[-1]+1):
                sub.append(max(clean, worst(self.substituted[j, :, k-1], self.substitute_n+k)))
                minimum = int(self.inserted[j, :, k-1].min())
                # After inserting before the first word, its leading space can change token count.
                if len(self.inserted[j]) > 1:
                    pr = poisson_upper(self.original_n+k, int(self.inserted[j, 1:, k-1].min()))
                    p0 = poisson_upper(self.insert_first_n+k, int(self.inserted[j, 0, k-1]))
                    ins.append(max(clean, pr, p0))
                else:
                    ins.append(max(clean, poisson_upper(self.insert_first_n+k, minimum)))
            out[rule] = {"sub": np.maximum.accumulate(sub).tolist(),
                         "ins": np.maximum.accumulate(ins).tolist()}
        return out

    insert_first_n: int


class LocalCertificate:
    def __init__(self, race: LocalRace):
        if not isinstance(race, LocalRace) or race.version != 1:
            raise ValueError("the occurrence-addressed LocalRace v1 reader is required")
        if hashlib.sha256(race.tok.to_str().encode()).hexdigest() != QWEN_SERIALIZED:
            raise ValueError("unexpected tokenizer; cannot certify lexical boundaries")
        self.race = race

    def _value(self, previous, count, token):
        u = self.race.uniform((int(previous), int(count)), int(token))
        return math.floor(-math.log1p(-u)*SCALE)

    def _direct(self, ids):
        return sum(self._value(*address, t) for address, t in zip(
            self.race.addresses(ids), ids, strict=True))

    def _ranges(self, ids, starts, ends, k):
        """A simultaneous bound for replacing every [start,end), including empty spans."""
        n = len(ids)
        if n > 4096:
            raise ValueError("response too long for this implementation")
        prefix = np.zeros(n+1, dtype=np.int64)
        locations = defaultdict(list)
        addresses = self.race.addresses(ids)
        for i, t in enumerate(ids):
            prefix[i+1] = prefix[i]+self._value(*addresses[i], t)
            if i+1 < n:
                locations[t].append(i)
        base = prefix[starts].copy()
        free = np.zeros((len(starts), k+1), dtype=np.int64)
        interior = [free, free]
        lead = np.zeros((2, len(starts)), dtype=np.int64)
        clean_groups = [np.zeros((len(starts), k), dtype=np.int64)]
        for c, positions in locations.items():
            pos = np.asarray(positions)
            first = np.searchsorted(pos, ends)
            dropped = first-np.searchsorted(pos, starts)
            width = int(dropped.max())
            table = np.zeros((len(pos)+1, width+k+1), dtype=np.int64)
            for h, idx in enumerate(pos):
                for shift in range(max(-width, -h), k+1):
                    table[h, width+shift] = self._value(c, h+shift, ids[idx+1])
            table = np.cumsum(table[::-1], axis=0)[::-1]
            score = table[first[:, None], width-dropped[:, None]+np.arange(k+1)]
            base += score[:, 0]
            clean_groups.append(np.where(dropped == 0, score[:, 0], 0)[:, None])
            delta = score-score[:, :1]
            free = optimize(free, delta)
            # ByteLevel maps space to Ġ. Latin bytes are ASCII lowercase, Cyrillic
            # UTF-8 bytes are non-ASCII, even for an incomplete code point.
            piece = self.race.tok.id_to_token(c)
            leading = piece.startswith("Ġ")
            content = piece[1:] if leading else piece
            scripts = (0, 1) if not content else (int(not content.isascii()),)
            for language in scripts:
                if leading:
                    lead[language] = np.minimum(lead[language], delta[:, 1])
                else:
                    interior[language] = optimize(interior[language], delta)
        lost = np.sort(np.column_stack(clean_groups), axis=1)
        discard = (prefix[starts, None]+lost.sum(axis=1, keepdims=True)
                   - np.cumsum(lost[:, ::-1][:, :k], axis=1))
        count = base[:, None]+free[:, 1:]
        constraints = [np.where(starts[:, None] == 0, interior[lang][:, 1:],
                                lead[lang, :, None]+interior[lang][:, :-1]) for lang in range(2)]
        syntax = base[:, None]+np.minimum(*constraints)
        if not (np.all(syntax >= count) and np.all(count >= discard)):
            raise ArithmeticError("the relaxations should be nested")
        return np.stack((discard, count, syntax)), base, addresses, int(prefix[-1])

    def bounds(self, text: str, k=6):
        if not isinstance(k, int) or not 1 <= k <= 32:
            raise ValueError("expected an integer budget from 1 through 32")
        tokens = words(text)
        if len(tokens) < 2:
            raise ValueError("at least two lexical words are required")
        tok = self.race.tok
        pieces = [tok.encode((" " if i else "")+t, add_special_tokens=False).ids
                  for i, t in enumerate(tokens)]
        ids = [t for part in pieces for t in part]
        if ids != self.race.ids(text) or not all(pieces):
            raise ValueError("word boundaries are not independent")
        boundaries = np.r_[0, np.cumsum(list(map(len, pieces)))]
        w = len(tokens)
        a = np.r_[boundaries[:-1], boundaries[1:]]
        b = np.r_[boundaries[1:], boundaries[1:]]
        all_bounds, deletes, addresses, original = self._ranges(ids, a, b, k)
        n = len(ids)
        deleted = deletes[:w].copy()
        substitute_n = n-np.diff(boundaries)
        delete_n = substitute_n.copy()
        for i in range(1, w-1):
            deleted[i] += self._value(*addresses[a[i]], ids[b[i]])
        after_first = self.race.ids(" ".join(tokens[1:]))
        deleted[0] = self._direct(after_first)
        delete_n[0] = len(after_first)
        # Insertion at the very beginning changes the former first word's leading space.
        all_after = tok.encode(" "+" ".join(tokens), add_special_tokens=False).ids
        zero = np.zeros(1, dtype=int)
        first = self._ranges(all_after, zero, zero, k)[0]
        inserted = np.concatenate((first, all_bounds[:, w:]), axis=1)
        return Bounds(original, n, deleted, delete_n, all_bounds[:, :w], substitute_n,
                      inserted, w, len(all_after))
