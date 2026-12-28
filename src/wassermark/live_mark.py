"""One fixed codebook for 4-bit H8 messages plus a no-data marker.

Receiving the text does not require the original, metadata or a message log.
p-values refer to a key independent of the particular input, not authorship.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import secrets
import unicodedata

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import log_ndtr

from .fractional import position_map, represent

ALPHA = 0.01
COUNT = 17
# Remove only structural list syntax. Ordinary numbers (including years) stay.
_PREFIX = re.compile(r'^\s*(?:(?:[-–—•*+▪◦‣]|\d{1,2}[).:]|\(\d{1,2}\))\s+)')


class MarkError(ValueError):
    """Human-readable validation failure in the demonstration."""


def parse_lines(text):
    """Keep punctuation and internal whitespace, normalise Unicode composition."""
    return [s for row in text.splitlines()
            if (s := _PREFIX.sub('', unicodedata.normalize("NFC", row).strip(), count=1).strip())]


def canonical_item(line):
    """Letters in each item. Ignore styling, case, numerals and bullet conventions.

    Keep all languages supported by MiniLM. Lines are the visible item boundaries.
    """
    s = unicodedata.normalize("NFC", line).casefold().replace("ё", "е")
    result = " ".join(re.findall(r"[^\W\d_]+", s))
    if not result:
        raise MarkError("В каждом пункте нужны слова.")
    return result


def display_lines(items):
    return '\n'.join('• ' + line for line in items)


def material(path: Path, size: int):
    """Local only. Output is never returned by the HTTP service."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        with path.open('xb') as f:
            path.chmod(0o600)
            f.write(secrets.token_bytes(size))
    if path.stat().st_mode & 0o077:
        raise PermissionError('Restrict demo secret permissions to 0600')
    raw = path.read_bytes()
    if len(raw) != size:
        raise ValueError('Wrong demo key length')
    return raw


def load_book(directory, dim=384):
    # Fixed private Gaussian codebook for this instance. This is a statistical
    # marker. No payload, source text or message log is stored on disk.
    words = material(Path(directory) / 'order-v1.wmkey', 32)
    return np.random.default_rng(int.from_bytes(words, 'big')).standard_normal((COUNT, 6, dim))


def exact_probability(m):
    return -math.expm1(COUNT * math.log1p(-1 / math.factorial(m)))


@dataclass
class Assignment:
    orders: np.ndarray
    scores: np.ndarray
    contribution: np.ndarray


def _assignment(x, book):
    # Compute in a canonical order so numerical ties cannot inherit the received order.
    canonical = np.array(sorted(range(len(x)), key=lambda i: x[i].tobytes()))
    rows = represent(x[canonical], 'U')
    if rows is None:
        raise MarkError('Совпадающие или линейно зависимые пункты. Нужны разные формулировки.')
    m = len(rows)
    design = position_map(m, 6)
    field = rows @ book.transpose(0, 2, 1)
    cells = field @ design.T
    orders = np.empty((COUNT, m), dtype=np.int64)
    for k, table in enumerate(cells):
        row, col = linear_sum_assignment(table, maximize=True)
        orders[k, col] = canonical[row]
    centered = design - design.mean(axis=0)
    weights = centered / np.linalg.norm(centered)
    parts = np.einsum('kmj,mj->km', field[:, canonical.argsort()], weights)
    return Assignment(orders, parts.sum(axis=1), parts)


def _decode(assignment, order):
    """Scores above include the supplied order. Exact matches dominate at m>=7."""
    m = len(order)
    exact = np.flatnonzero((assignment.orders == order[None, :]).all(axis=1))
    e = exact_probability(m)
    exact_branch = e <= ALPHA and len(exact) > 0
    z = assignment.scores
    hypothesis = int(exact[0]) if exact_branch else int(z.argmax())
    if exact_branch:
        p = e
    else:
        p = min(1., (e if e <= ALPHA else 0.) - math.expm1(COUNT * float(log_ndtr(z.max()))))
    accepted = bool(p <= ALPHA)
    ambiguous = bool(exact_branch and len(exact) != 1)
    return dict(
        channel='semantic', detected=accepted, exact=bool(exact_branch), ambiguous=ambiguous,
        count=m, p=p, alpha=ALPHA, tested=COUNT, z=float(z[hypothesis]),
        number=hypothesis if accepted and not ambiguous and hypothesis < COUNT - 1 else None,
        contributions=assignment.contribution[hypothesis].tolist(),
    )


class ListChannel:
    """No plaintext or list fingerprints are retained between requests."""

    def __init__(self, encoder, book, *, words_only=False):
        self.words_only = words_only
        self.encoder = encoder
        self.book = np.asarray(book, dtype=float)
        if self.book.ndim != 3 or self.book.shape[:2] != (COUNT, 6) or not np.isfinite(self.book).all():
            raise ValueError('Wrong book shape')

    def _vectors(self, items):
        if len(set(items)) < len(items):
            raise MarkError('В списке есть одинаковые строки. Нужны разные пункты.')
        if any(len(x) > 500 for x in items):
            raise MarkError('Один из пунктов длиннее 500 символов. Сократите его.')
        if self.words_only:
            items = [canonical_item(s) for s in items]
            if len(set(items)) < len(items):
                raise MarkError('Совпадают слова нескольких пунктов. Одних различий в цифрах недостаточно.')
        return np.stack([self.encoder.encode(x) for x in items])

    def mark(self, items, number=None):
        if not (8 <= len(items) <= 24):
            raise MarkError('Для передачи порядком нужно от 8 до 24 разных пунктов.')
        if number is not None and (type(number) is not int or number not in range(16)):
            raise MarkError('Код списка — целое число от 0 до 15.')
        x = self._vectors(items)
        a = _assignment(x, self.book)
        code = COUNT - 1 if number is None else number
        order = a.orders[code]
        permuted = [items[i] for i in order]
        text = display_lines(permuted)
        if parse_lines(text) != permuted:
            raise MarkError('Вложенный или многострочный пункт. Используйте один пункт в строке.')
        # Independent read in the emitted order, even when the score is low.
        result = _decode(_assignment(x[order], self.book), np.arange(len(items)))
        if not result['exact'] or result['ambiguous'] or result['number'] != number:
            raise MarkError('Для этого списка совпали коды. Добавьте ещё один другой пункт.')
        return text, result

    def detect(self, items):
        if not 5 <= len(items) <= 32:
            return dict(channel='none', detected=False, count=len(items),
                        reason='Для анализа порядка нужно от 5 до 32 непустых строк.')
        try:
            a = _assignment(self._vectors(items), self.book)
        except MarkError as err:
            return dict(channel='none', detected=False, count=len(items), reason=str(err))
        return _decode(a, np.arange(len(items)))
