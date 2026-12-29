"""S58c. One open question about two intact sentences. No text-specific table."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .meaning_frames import BY_LENGTH, F, HEADS, INV, PAIRS
from .quotes import (ALPHA, DOMAIN, LETTERS, LOW, SEP, TOKEN,
                     Refusal, message, payload, words)

MAX_SENTENCES = 32
MAX_CHARS = 12000
MAX_QUERY = 1600


def _check_shift(s):
    if not isinstance(s, int) or not 0 <= s < DOMAIN:
        raise Refusal("Неверный сдвиг")


def _mult(g):
    a = 104729
    while math.gcd(g, a) != 1:
        a += 2
    return a


@dataclass(frozen=True)
class Space:
    n: int  # number of visible sentences
    offset: int
    g: int
    multiplier: int
    inv: int
    k: int
    price: Fraction

    def unrank(self, rank):
        if not 0 <= rank < self.g:
            raise Refusal("Ранг вне таблицы")
        pair, frame = divmod((rank*self.multiplier+self.offset) % self.g, F)
        i, j = divmod(pair, self.n-1)
        return i, j + int(j >= i), frame

    def rank(self, i, j, frame):
        if not (0 <= i < self.n and 0 <= j < self.n and i != j and 0 <= frame < F):
            raise Refusal("Неверное положение цитаты")
        p = i*(self.n-1)+j-int(j > i)
        return ((p*F+frame-self.offset)*self.inv) % self.g

    def aliases(self, index, shift):
        if not -257 <= index < LETTERS:
            raise Refusal("Только присутствие, один байт или две строчные латинские буквы")
        _check_shift(shift)
        for u in range(index+257, LOW*self.k, LOW):
            yield (u+shift) % self.g

    def detect(self, rank, shift):
        _check_shift(shift)
        u = (rank-shift) % self.g
        if not 0 <= u < LOW*self.k:
            raise Refusal("Нет метки")
        return payload(u % LOW - 257)


@lru_cache(maxsize=64)
def space(lengths, alpha=ALPHA):
    n = len(lengths)
    if not 2 <= n <= MAX_SENTENCES:
        raise Refusal("Число предложений вне допустимых границ")
    g = n*(n-1)*F
    atom = Fraction((DOMAIN+g-1)//g, DOMAIN)
    level = Fraction(str(alpha))
    if not 0 < level <= Fraction(1, 100):
        raise ValueError("Invalid budget")
    k = level//(atom*LOW)
    mult = _mult(g)
    # This public offset varies the exercise across documents, and is
    # invariant under substitution of a single normalized word.
    offset = 0
    for length in lengths:
        offset = (1009*offset+length) % g
    return Space(n, offset, g, mult, pow(mult, -1, g), k, LOW*k*atom)


def split_source(source):
    if not isinstance(source, str) or not source or len(source) > MAX_CHARS:
        raise Refusal("Неверный размер текста")
    parts = SEP.split(source.rstrip())
    data = tuple(words(part) for part in parts)
    if not all(data) or not 30 <= sum(map(len, data)) <= 300:
        raise Refusal("Нужно от 30 до 300 слов без пустых фраз")
    return parts, data


def _near(x, y, radius):
    if len(x) != len(y):
        return radius+1
    d = 0
    for a, b in zip(x, y):
        if a != b:
            d += 1
            if d > radius:
                break
    return d


def _patterns():
    # A radius-two match must keep at least one of the first three words.
    result = {}
    for i, clause in enumerate(HEADS):
        for k in range(3):
            result.setdefault((k, clause.tokens[k]), []).append(i)
    return result


PATTERNS = _patterns()


def _lead_matches(data, radius):
    indices = set()
    for k in range(min(3, len(data))):
        indices.update(PATTERNS.get((k, data[k]), ()))
    for i in sorted(indices):
        seq = HEADS[i].tokens
        n = len(seq)
        d = _near(data[:n], seq, radius)
        if d <= radius:
            yield i, n, d


def rank_question(source, query, cap, radius):
    """Refuse ambiguity BEFORE considering the shift or decoded number."""
    assert radius in (1, 2)
    if not isinstance(query, str) or len(query) > MAX_QUERY:
        raise Refusal("Слишком длинный вопрос")
    data = words(query)
    ranks = set()
    for h, n, d0 in _lead_matches(data, radius):
        for i, x in enumerate(source):
            a = n + len(x)
            left = radius-d0-_near(data[n:a], x, radius-d0)
            if left < 0 or a >= len(data):
                continue
            for j, y in enumerate(source):
                if i == j:
                    continue
                b = len(data)-len(y)
                choices = BY_LENGTH.get(b-a-1)
                if not choices:
                    continue
                budget = left-_near(data[b:], y, left)
                if budget < 0:
                    continue
                middle = data[a+1:b]
                for h2, tokens in choices:
                    mismatch = _near(tokens, middle, budget)
                    if mismatch <= budget:
                        frame = INV.get((h, h2))
                        if frame is None:
                            continue
                        link = "а" if HEADS[h].operation == HEADS[h2].operation else "и"
                        if int(data[a] != link) + mismatch > budget:
                            continue
                        ranks.add(cap.rank(i, j, frame))
                        if len(ranks) > 1:
                            raise Refusal("Неоднозначное чтение")
    if len(ranks) != 1:
        raise Refusal("Нет однозначного вопроса")
    return ranks.pop()


def parse(text, *, alpha=ALPHA):
    if not isinstance(text, str) or len(text) > MAX_CHARS+MAX_QUERY+1:
        raise Refusal("Слишком длинная строка")
    sep = tuple(SEP.finditer(text))
    if not sep:
        raise Refusal("Вопрос не найден")
    _, source = split_source(text[:sep[-1].start()])
    cap = space(tuple(map(len, source)), alpha)
    if not cap.k:
        raise Refusal("Мало предложений для всех значений")
    return cap, rank_question(source, text[sep[-1].end():], cap, 1)


def read(text, shift, *, alpha=ALPHA):
    cap, r = parse(text, alpha=alpha)
    return cap.detect(r, shift)


@dataclass(frozen=True)
class Candidate:
    rank: int
    pair: tuple[int, int]
    query: str
    merit: tuple


class Writer:
    """One deterministic preference for factual, compact, non-redundant prompts."""

    def __init__(self, source, alpha=ALPHA):
        parts, self.data = split_source(source)
        self.body = source
        self.alpha = alpha
        self.cap = space(tuple(map(len, self.data)), alpha)
        if not self.cap.k:
            raise Refusal("Мало предложений для всех значений")
        if not all(p.endswith(".") and p[:-1].rstrip() for p in parts):
            raise Refusal("Нужны завершённые повествовательные предложения с точкой")
        self.sentences = tuple(p[:-1].strip() for p in parts)

    def preference(self, r):
        i, j, f = self.cap.unrank(r)
        u, v = PAIRS[f]
        first, second = HEADS[u], HEADS[v]
        x, y = self.sentences[i], self.sentences[j]
        if (min(len(self.data[i]), len(self.data[j])) < 4 or
                max(len(self.data[i]), len(self.data[j])) > 26 or
                any(t in x+y for t in '«»"“”!?…')):
            return
        link = ", а" if first.operation == second.operation else " и"
        query = f"{first.phrase} «{x}»{link} {second.phrase.lower()} «{y}»?"
        if len(query) > MAX_QUERY:
            return
        # Prefer two distinct operations, one of them a request for a retelling.
        # Avoid repeated expressions and lengthy quotations.
        ops = {first.operation, second.operation}
        precise = int(bool(ops & {"title", "paraphrase"})) + int(bool(ops & {"detail", "fact"}))
        a, b = first.tokens, second.tokens
        repeats = int(a[-1] == b[-1]) + int(a[:2] == b[:2])
        length = len(self.data[i])+len(self.data[j])
        merit = (precise-repeats, int(i < j), -abs(i-j), -abs(length-19), -len(a)-len(b))
        return Candidate(r, (i, j), query, merit)

    def best(self, index, shift):
        options = [c for r in self.cap.aliases(index, shift) if (c := self.preference(r))]
        for c in sorted(options, key=lambda x: x.merit, reverse=True):
            try:
                if rank_question(self.data, c.query, self.cap, 2) == c.rank:
                    return c
            except Refusal:
                continue
        raise Refusal("Нет пары цитат с гарантией")

    def encode(self, raw, shift):
        candidate = self.best(message(raw), shift)
        text = self.body+" "+candidate.query
        if read(text, shift, alpha=self.alpha) != raw:
            raise Refusal("Самопроверка не прошла")
        return text
