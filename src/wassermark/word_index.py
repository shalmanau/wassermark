"""S57-I. Explicit, visible vocabulary line. No claim about its surrounding text.

The whole signal is in the choice and order of ordinary topic words.
One independent uniform table entry per (length, position, lemma) gives
a uniform total even with other entries fixed. A document has only one
eligible suffix. Never search sentence windows for the best result.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import re

import numpy as np

from .live_events import payload_fields
from .live_mark import MarkError
from .prose_codec import _index, _payload

MOD = 1 << 30
COUNT = 84_458
SHORT = 966
BASE = 7
BONUS = 400
MARK = 65_536
ACCEPT = MARK + BONUS * SHORT + BASE * COUNT
PRICE = ACCEPT / MOD
MAX_TERMS = 24
LABEL = "Слова из текста"
_LABEL = re.compile(r"\bслова\s+из\s+текста\b", re.I)
_WORD = re.compile(r"[а-яё]{3,48}\Z", re.I)
_TRAILING = re.compile(r"[\s,:;.!?—–-]+")
if PRICE > .001:
    raise ArithmeticError("index costs more than reserved")

def interval(index):
    """Half-open range of residues for a public catalogue index."""
    if not 0 <= index < COUNT:
        raise MarkError("В указателе помещаются до двух байтов, до двух строчных "
                        "русских букв или до трёх строчных латинских букв.")
    lo = (MARK if index else 0) + BONUS * min(index, SHORT) + BASE * index
    return lo, lo + BASE + (BONUS if index < SHORT else 0) + (MARK if index == 0 else 0)


def inverse(value):
    if not 0 <= value < ACCEPT:
        return None
    if value < MARK:
        return 0
    value -= MARK
    return value // (BASE+BONUS) if value < SHORT*(BASE+BONUS) else (value-SHORT*BONUS)//BASE


def _fold(word):
    return word.lower().replace("ё", "е")


def suffix(text):
    """Purely public routing. There is no signal in letter case or separators."""
    labels = list(_LABEL.finditer(text))
    if len(labels) != 1:
        return None
    m = labels[0]
    if not text[:m.start()].strip():
        return None
    parts = [w for w in _TRAILING.split(text[m.end():]) if w]
    if not 4 <= len(parts) <= 7 or not all(_WORD.fullmatch(w) for w in parts):
        return None
    if len(set(map(_fold, parts))) != len(parts):
        return None
    return parts


@lru_cache(maxsize=6)
def permutations(n, size):
    """Small position arrays only. No submitted words are cached."""
    if not 1 <= size <= 4 or not size <= n <= MAX_TERMS:
        raise ValueError("invalid index bounds")
    data = np.indices((n,)*size, dtype=np.uint8).reshape((size, -1))
    mask = np.ones(data.shape[1], dtype=bool)
    for i in range(size):
        for j in range(i):
            mask &= data[i] != data[j]
    rows = np.ascontiguousarray(data[:, mask].T)
    flags = np.bitwise_or.reduce(1 << rows.astype(np.uint32), axis=1)
    rows.flags.writeable = flags.flags.writeable = False
    return rows, flags


def _half(table):
    length, n = table.shape
    rows, flags = permutations(n, length)
    sums = np.zeros(len(rows), dtype=np.int64)
    for i, line in enumerate(table):
        sums += line[rows[:, i]]
    return rows, flags, sums % MOD


def _matches(x, y, low, high):
    """Yield matching row indices, including intervals crossing residue zero."""
    perm = np.argsort(y)
    table = y[perm]
    begin = (low - x) % MOD
    end = begin + high - low
    left = np.searchsorted(table, begin)
    right = np.searchsorted(table, np.minimum(end, MOD))
    for ix in np.flatnonzero(right > left):
        for iy in perm[left[ix]:right[ix]]:
            yield ix, iy
    for ix in np.flatnonzero(end > MOD):
        for iy in perm[:np.searchsorted(table, end[ix] - MOD)]:
            yield ix, iy


def choose(table, low, high):
    """Exact minimum sum of public lemma ranks with no repeated word."""
    k, n = table.shape
    if not 4 <= k <= min(n, 7) or not 0 <= low < high <= MOD:
        raise ValueError("invalid index search")
    a, af, x = _half(table[:k//2])
    b, bf, y = _half(table[k//2:])
    best = None
    for i, j in _matches(x, y, low, high):
        if af[i] & bf[j]:
            continue
        row = tuple(map(int, a[i])) + tuple(map(int, b[j]))
        candidate = (sum(row), row)
        if best is None or candidate < best:
            best = candidate
    return None if best is None else best[1]


class WordIndex:
    def __init__(self, base_key):
        self._key = hashlib.blake2b(b"wassermark/index/v1", key=base_key, digest_size=32).digest()

    def _value(self, size, pos, word):
        address = bytes((size, pos)) + _fold(word).encode("utf-8")
        tag = hashlib.blake2b(address, key=self._key, digest_size=4).digest()
        return int.from_bytes(tag, "big") % MOD

    def find(self, terms, raw):
        terms = terms[:MAX_TERMS]
        if (len(set(map(_fold, terms))) != len(terms)
                or not all(_WORD.fullmatch(word) for word in terms)):
            raise MarkError("Не удалось выделить разные слова без неоднозначных написаний.")
        low, high = interval(_index(raw))
        for size in range(4, min(len(terms), 7)+1):
            table = np.array([[self._value(size, i, w) for w in terms]
                              for i in range(size)], dtype=np.int64)
            answer = choose(table, low, high)
            if answer is not None:
                return [terms[i] for i in answer]
        return None

    def detect(self, text):
        parts = suffix(text)
        i = None
        if parts:
            total = sum(self._value(len(parts), j, w) for j, w in enumerate(parts))
            i = inverse(total % MOD)
        return dict(channel="index", profile="index", detected=i is not None,
                    nominal=.001, p=PRICE if i is not None else 1.,
                    cost=PRICE if parts else 0., count=len(parts or []),
                    **payload_fields(None if i is None else _payload(i)))

    def write(self, source, raw):
        if not source.strip() or len(source) > 24_000:
            raise MarkError("Вставьте абзац длиной до 24 000 символов.")
        if _LABEL.search(source):
            raise MarkError("В исходнике уже есть фраза «Слова из текста». Нужен один указатель.")
        from .prose_topics import topics
        try:
            terms = topics(source)
        except ImportError as exc:
            raise MarkError("Для указателя нужен локальный русский словарь.") from exc
        answer = self.find(terms, raw)
        if not answer:
            raise MarkError("Не удалось собрать указатель для этого сообщения. "
                            "Добавьте текст по теме или сократите сообщение.")
        text = source + "\n\n" + LABEL + ": " + ", ".join(answer) + "."
        if len(text) > 24_000:
            raise MarkError("Для указателя не хватает места. Немного сократите исходник.")
        check = self.detect(text)
        if not check["detected"] or check["hex"] != payload_fields(raw)["hex"]:
            raise MarkError("Не удалось проверить указатель. Запись отменена.")
        return dict(check, text=text, selected=answer)

