"""S84. Data through semantic selection with a shared reference article.

This is a codec for a known transmission, not a presence test. No key,
expected number or sender-side list of choices is used for alignment.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np

_STOP = re.compile(r'''[.?!…]+["»”’']?(?=\s+["«“'‘(]?[А-ЯЁA-Z0-9]|$)''')
_ABBR = re.compile(r"\b(?:[A-ZА-ЯЁ]|Mr|Mrs|Ms|Dr|St|Gen|Sen|Rep|Prof|г|ул|им|млн|млрд|тыс)\.$")


def split(text: str) -> list[str]:
    """Ignore whitespace, including paragraph breaks. Keep visible sentence marks."""
    text = " ".join(text.split())
    parts = []
    start = 0
    for m in _STOP.finditer(text):
        piece = text[start:m.end()].strip()
        if m.end() < len(text) and _ABBR.search(piece):
            continue
        parts.append(piece)
        start = m.end()
    if text[start:].strip():
        parts.append(text[start:].strip())
    return parts


class Book:
    """Lexicographic ranking of constant-weight sets with a given sum.

    Position zero (the lead) is mandatory, positions 1..n-1 have distinct
    residues modulo n-1. Set modulus to one for the unprotected baseline.
    """
    def __init__(self, n: int, protect: bool = True):
        if not 4 <= n <= 96:
            raise ValueError('Нужно от 4 до 96 предложений в источнике.')
        self.n, self.k = n, 1 + (n-1)//2
        self.mod = m = n-1 if protect else 1
        # ways[i][j][r] counts j-element subsets of i..n-1 with sum r.
        ways = {n: [[1] + [0]*(m-1)] + [[0]*m for _ in range(self.k-1)]}
        for i in reversed(range(1,n)):
            nxt = ways[i+1]
            ways[i] = [nxt[0]] + [
                [x + nxt[j-1][(r-i) % m] for r,x in enumerate(nxt[j])]
                for j in range(1,self.k)]
        self._ways = ways
        counts = ways[1][self.k-1]
        self.size = max(counts)
        self.target = counts.index(self.size)
        self.capacity = min(64, self.size.bit_length()-1)

    def unrank(self, rank: int) -> tuple[int,...]:
        if not 0 <= rank < self.size:
            raise ValueError('Неверный номер конспекта.')
        rows = [0]
        j, r = self.k-1, self.target
        for i in range(1,self.n):
            if not j:
                break
            block = self._ways[i+1][j-1][(r-i) % self.mod]
            if rank < block:
                rows.append(i)
                r = (r-i) % self.mod
                j -= 1
            else:
                rank -= block
        return tuple(rows)

    def rank(self, rows) -> int:
        rows = tuple(rows)
        if (len(rows) != self.k or rows[0] != 0 or rows[-1] >= self.n or
                tuple(sorted(set(rows))) != rows or sum(rows) % self.mod != self.target):
            raise ValueError('Выбор предложений не согласуется с кодом.')
        j, r, rank = self.k-1, self.target, 0
        for i in range(1,rows[-1]+1):
            if i in rows:
                j -= 1
                r = (r-i) % self.mod
            else:
                rank += self._ways[i+1][j-1][(r-i) % self.mod]
        return rank

    def repair(self, rows) -> tuple[int,...]:
        """Complete a subset after one erasure, given correct surviving IDs."""
        rows = tuple(rows)
        if len(rows) == self.k-1 and self.mod > 1:
            missing = (self.target - sum(rows)) % self.mod
            if 0 not in rows:
                missing = 0
            elif not missing:
                missing = self.mod
            rows = tuple(sorted((*rows,missing)))
        self.rank(rows)
        return rows

    def check(self, bits):
        if not 1 <= bits <= self.capacity:
            raise ValueError(f'В источнике {self.n} предложений. Вместимость с защитой — '
                             f'{self.capacity} бит. Уменьшите число битов или добавьте текст.')

    def select(self, vectors, value: int, bits: int, optimize=True) -> tuple[int,...]:
        self.check(bits)
        stride = 1 << bits
        if not 0 <= value < stride:
            raise ValueError(f'Нужно целое число от 0 до {stride-1}.')
        if not optimize:
            return self.unrank(value)
        total = 1 + (self.size-1-value)//stride
        count = min(total,256)
        candidates = [self.unrank(value + stride*(i*(total-1)//max(1,count-1)))
                      for i in range(count)]
        # Facility location, preference for connected runs and important
        # opening sentences, small penalty for very large omissions.
        ix = np.array(candidates)
        sim = vectors @ vectors.T
        coverage = sim[ix].max(axis=1).mean(axis=1)
        gaps = np.diff(ix,axis=1)
        continuity = (gaps == 1).mean(axis=1)
        links = sim[ix[:,:-1],ix[:,1:]].mean(axis=1)
        lead = np.exp(-ix/3).mean(axis=1)
        score = coverage + .15*continuity + .08*links + .3*lead - .012*gaps.max(axis=1)
        return candidates[int(score.argmax())]


@lru_cache(maxsize=4)
def book(n, protect=True):
    return Book(n,protect)


def align(scores):
    """Maximum total similarity monotone one-to-one assignment, gaps in source."""
    k,n = scores.shape
    if not 1 <= k <= n or not np.isfinite(scores).all():
        raise ValueError('Неверное число предложений в конспекте.')
    dp = np.full((k+1,n+1),-np.inf)
    dp[0] = 0
    for j in range(1,k+1):
        dp[j,1:] = np.maximum.accumulate(dp[j-1,:-1]+scores[j-1])
    ids = []
    i = n
    for j in range(k,0,-1):
        i = int(np.argmax(dp[j-1,:i]+scores[j-1,:i]))
        ids.append(i)
    return tuple(reversed(ids))


@dataclass(frozen=True)
class Reading:
    value: int
    corrected: bool
    rows: tuple[int,...]


def read(code: Book, scores, bits: int) -> Reading:
    code.check(bits)
    k,n = scores.shape
    if n != code.n or k not in (code.k,code.k-1):
        raise ValueError(f'Ожидается конспект из {code.k} предложений или на одно короче. '
                         f'Распознано {k}. Проверьте границы предложений.')
    ids = align(scores)
    matches = scores[np.arange(k),ids]
    if matches.mean() < .48:
        raise ValueError('Конспект слабо соответствует этой статье.')
    try:
        full = code.repair(ids)
    except ValueError:
        # A questionable match at full length can be treated as an erasure.
        if k != code.k or code.mod == 1:
            raise
        j = int(matches.argmin())
        full = code.repair(ids[:j]+ids[j+1:])
        if full[:j]+full[j+1:] != ids[:j]+ids[j+1:]:
            raise ValueError('Не удалось согласовать порядок предложений.') from None
        if scores[j,full[j]] < matches[j]-.15:
            raise ValueError('Конспект не прошёл проверку суммы позиций.') from None
    return Reading(code.rank(full) % (1 << bits), ids != full, full)
