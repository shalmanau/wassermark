"""S64. Small-alphabet edit-correcting code for three ordered streams.

All computations are integers. The public reproduction seeds demonstrate an
idealized uniform-draw construction; they do not supply a security claim.
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

N = 16
Q = 4
ROLES = 3
CHECKS = 1024
M = sum(256**j for j in range(9))
B = 1+N*(Q-1)
PRICE = Fraction(M*B**ROLES, Q**(ROLES*N))
Tape = tuple[int, ...]
Bundle = tuple[Tape, Tape, Tape]


class Refusal(ValueError):
    """No applicable code point."""


def message(raw: bytes | None) -> int:
    if raw is None:
        return 0
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= 8:
        raise Refusal("Нужны от одного до восьми байтов либо пустая метка")
    return sum(256**j for j in range(len(raw))) + int.from_bytes(raw, "big")


def payload(index: int) -> bytes | None:
    if type(index) is not int or not 0 <= index < M:
        raise Refusal("Выход за границу сообщений")
    if index == 0:
        return None
    for length in range(1, 9):
        index -= 256**(length-1)
        if index < 256**length:
            return index.to_bytes(length, "big")
    raise AssertionError(index)


def _weight(i, a):
    # GF(16), the polynomial x^4 + x + 1. Digits use the first two bits.
    t = (i << 1) ^ (19 if i & 8 else 0)
    return (i if a & 1 else 0) ^ (t if a & 2 else 0)


WEIGHT = tuple(tuple(_weight(i, a) for a in range(Q)) for i in range(N))
LOCATION = {(a, WEIGHT[i][a]): i for a in range(1, Q) for i in range(N)}
assert len(LOCATION) == N*(Q-1)


def _digest(seq):
    # The upper two bits hold XOR, the middle four weighted XOR, the
    # lower four the ascent sum mod 16. The first comparison has weight 0.
    xor = check = vt = prev = 0
    for i, a in enumerate(seq):
        xor ^= a
        check ^= WEIGHT[i][a]
        if a >= prev:
            vt += i
        prev = a
    return (xor << 8) | (check << 4) | (vt & 15)


def _remaining(target, i, prev, a):
    higher = (target & 1008) ^ (a << 8) ^ (WEIGHT[i][a] << 4)
    return higher | ((target-(i if a >= prev else 0)) & 15)


@lru_cache(maxsize=1)
def _dp():
    """dp[i][prev][t] counts suffixes from i contributing exactly t."""
    base = (1,) + (0,)*(CHECKS-1)
    dp = [None]*N + [(base,)*Q]
    for i in reversed(range(N)):
        level = []
        for prev in range(Q):
            table = [0]*CHECKS
            for a in range(Q):
                upper = (a << 8) ^ (WEIGHT[i][a] << 4)
                inc = i if a >= prev else 0
                suffix = dp[i+1][a]
                for t in range(CHECKS):
                    table[((t & 1008)^upper) | ((t+inc) & 15)] += suffix[t]
            level.append(tuple(table))
        dp[i] = tuple(level)
    return tuple(dp)


def counts():
    return _dp()[0][0]


def rank(seq: Tape, check: int) -> int:
    if len(seq) != N or any(not 0 <= a < Q for a in seq):
        raise Refusal("Неверная лента")
    dp = _dp()
    index, prev, target = 0, 0, check
    for i, a in enumerate(seq):
        for smaller in range(a):
            index += dp[i+1][smaller][_remaining(target, i, prev, smaller)]
        target, prev = _remaining(target, i, prev, a), a
    if target:
        raise Refusal("Лента вне класса")
    return index


def unrank(index: int, check: int) -> Tape:
    if not 0 <= index < counts()[check]:
        raise Refusal("Ранг вне класса")
    dp = _dp()
    seq = []
    prev, target = 0, check
    for i in range(N):
        for a in range(Q):
            rest = _remaining(target, i, prev, a)
            count = dp[i+1][a][rest]
            if index < count:
                target, prev = rest, a
                seq.append(a)
                break
            index -= count
        else:
            raise AssertionError((index, check, i))
    assert target == index == 0
    return tuple(seq)


def _xor(seq):
    x = 0
    for a in seq:
        x ^= a
    return x


def repair(seq: Sequence[int], check: int) -> Tape:
    if not N-1 <= len(seq) <= N+1 or any(type(a) is not int or not 0 <= a < Q for a in seq):
        raise Refusal("Размер или алфавит ленты не совпадает")
    seq = tuple(seq)
    if len(seq) == N:
        d = _digest(seq)^check
        if d == 0:
            return seq
        value = d >> 8
        pos = LOCATION.get((value, (d >> 4) & 15))
        if pos is None:
            raise Refusal("Нет однословной поправки")
        candidate = seq[:pos]+(seq[pos]^value,)+seq[pos+1:]
        if _digest(candidate) != check:
            raise Refusal("Несогласованная поправка")
        return candidate
    missing = (check >> 8)^_xor(seq)
    if len(seq) == N-1:
        choices = (seq[:i]+(missing,)+seq[i:] for i in range(N))
    else:
        choices = (seq[:i]+seq[i+1:] for i, a in enumerate(seq) if a == missing)
    good = {c for c in choices if _digest(c) == check}
    if len(good) != 1:
        raise Refusal("Нет однозначной поправки")
    return good.pop()


def _draw_below(n, read):
    bits = (n-1).bit_length()
    while True:
        x = int.from_bytes(read((bits+7)//8), "big") & ((1 << bits)-1)
        if x < n:
            return x


@lru_cache(maxsize=128)
def _stride(volume):
    # A reversible spacing of nearby message indices. The uniform offset,
    # not this spacing, supplies the one-use probability law.
    step = (volume * 2654435761) >> 32
    while math.gcd(step, volume) != 1:
        step += 1
    return step


def _volume(checks):
    sizes = counts()
    a, b, c = checks
    return sizes[a]*sizes[b]*sizes[c]


@dataclass(frozen=True)
class Book:
    checks: tuple[int, int, int]
    start: int

    def __post_init__(self):
        if len(self.checks) != ROLES or any(type(c) is not int or not 0 <= c < CHECKS
                                            for c in self.checks):
            raise Refusal("Нужны три допустимых класса")
        if type(self.start) is not int or not 0 <= self.start < self.volume or self.volume < M:
            raise Refusal("Неверное начало диапазона")

    @property
    def volume(self):
        return _volume(self.checks)

    @classmethod
    def draw(cls, read: Callable[[int], bytes]) -> "Book":
        """read(k) supplies k independent uniform bytes in the probability model."""
        checks = []
        for _ in range(ROLES):
            digits = int.from_bytes(read(4), "big")
            checks.append(_digest(tuple((digits >> (2*i)) & 3 for i in range(N))))
        return cls(tuple(checks), _draw_below(_volume(checks), read))

    @classmethod
    def demo(cls, seed: int):
        """Public simulation. No confidentiality or fixed-seed guarantee."""
        return cls.draw(random.Random(seed).randbytes)

    def write(self, raw: bytes | None) -> Bundle:
        index = (self.start + _stride(self.volume)*message(raw)) % self.volume
        parts = []
        for check in self.checks:
            index, r = divmod(index, counts()[check])
            parts.append(unrank(r, check))
        return tuple(parts)

    def read(self, tapes: Sequence[Sequence[int]]) -> bytes | None:
        if len(tapes) != ROLES:
            raise Refusal("Нужны три роли")
        index, mul = 0, 1
        for seq, check in zip(tapes, self.checks):
            clean = repair(seq, check)
            index += rank(clean, check)*mul
            mul *= counts()[check]
        return payload(((index-self.start)*pow(_stride(mul), -1, mul)) % mul)


def price(tapes: Sequence[Sequence[int]]) -> Fraction:
    """Exact pointwise acceptance probability for the ideal one-use draw."""
    if len(tapes) != ROLES:
        return Fraction(0)
    num = M
    for seq in tapes:
        if not N-1 <= len(seq) <= N+1 or any(type(a) is not int or not 0 <= a < Q for a in seq):
            return Fraction(0)
        num *= (1+sum(a != b for a,b in zip(seq,seq[1:])) if len(seq) == N+1 else B)
    return Fraction(num, Q**(N*ROLES))
