"""S64c. Structural extension for two missing or extra words of the same role.

All plausible *source* tapes and their public price are fixed before consulting
the book. Existing S64 decisions on lengths 15..17 are unchanged.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product

from . import code as c
from . import panel


@lru_cache(maxsize=4096)
def align(roles: tuple[int, ...], special: int, n: int = c.N) -> tuple[tuple[int, ...], ...]:
    """Distinct missing source indices or extra input indices, zero based.

    The cache retains only strings of role labels, never texts or values.
    """
    base = tuple(range(3))*n
    delta = tuple(roles.count(a)-n for a in range(3))
    prefix = [(0, 0, 0)]
    for role in roles:
        row = list(prefix[-1])
        row[role] += 1
        prefix.append(tuple(row))

    @lru_cache(maxsize=None)
    def visit(i, j):
        if i == len(base) and j == len(roles):
            return frozenset(((),))
        masks = set()
        if i < len(base) and j < len(roles) and base[i] == roles[j]:
            masks.update(visit(i+1, j+1))
        if i < len(base):
            role = base[i]
            used = i//3-prefix[j][role]
            if 0 <= used < -delta[role]:
                # Omit an originally present symbol of this role.
                step = (i//3,) if role == special else ()
                masks.update(step+m for m in visit(i+1, j))
        if j < len(roles):
            role = roles[j]
            used = prefix[j][role]-(i+2-role)//3
            if 0 <= used < delta[role]:
                # Remove a spurious observed symbol of this role.
                step = (prefix[j][role],) if role == special else ()
                masks.update(step+m for m in visit(i, j+1))
        return frozenset(masks)

    result = tuple(sorted(visit(0, 0)))
    visit.cache_clear()
    return result


def sources(observed: c.Tape, masks: tuple[tuple[int, ...], ...]):
    if len(observed) == c.N-2:
        for i, j in masks:
            for a, b in product(range(c.Q), repeat=2):
                yield observed[:i]+(a,)+observed[i:j-1]+(b,)+observed[j-1:]
    elif len(observed) == c.N+2:
        for i, j in masks:
            yield observed[:i]+observed[i+1:j]+observed[j+1:]
    else:
        raise c.Refusal("Расширение только для двух пропусков или двух вставок")


@dataclass(frozen=True)
class Plan:
    tapes: c.Bundle
    price: Fraction
    special: int | None = None
    choices: tuple[tuple[int, c.Tape], ...] = ()
    alignments: int = 0
    candidates: int = 0
    ambiguous: int = 0
    over: bool = False

    def read(self, book: c.Book) -> bytes | None:
        if not self.price:
            raise c.Refusal("Нет допустимого выравнивания с заданной ценой")
        if self.special is None:
            return book.read(self.tapes)
        clean = dict(self.choices).get(book.checks[self.special])
        if clean is None:
            raise c.Refusal("Совместимый класс не найден или неоднозначен")
        data = list(self.tapes)
        data[self.special] = clean
        return book.read(data)


def plan(roles: tuple[int, ...], tapes: c.Bundle) -> Plan:
    lengths = tuple(map(len, tapes))
    if (len(tapes) != 3 or len(roles) != sum(lengths)
            or any(roles.count(a) != lengths[a] for a in range(3))
            or any(not c.N-2 <= length <= c.N+2 for length in lengths)
            or any(type(a) is not int or not 0 <= a < c.Q for seq in tapes for a in seq)):
        return Plan(tapes, Fraction(0))
    outliers = [i for i, k in enumerate(lengths) if abs(k-c.N) == 2]
    if not outliers:
        return Plan(tapes, c.price(tapes))
    if len(outliers) > 1:
        return Plan(tapes, Fraction(0))
    target, = outliers
    masks = align(roles, target)
    # First merge equal tapes resulting from different alignments. Then
    # completely suppress each check label shared by *distinct* tapes.
    possible = set(sources(tapes[target], masks))
    classes = sorted((c._digest(x), x) for x in possible)
    frequency = Counter(label for label, _ in classes)
    choices = tuple((label, x) for label, x in classes if frequency[label] == 1)
    reference = list(tapes)
    reference[target] = (0,)*c.N
    cost = c.price(reference)*len(choices)/c.B
    over = cost > c.PRICE
    return Plan(tapes, Fraction(0) if over else cost, target,
                () if over else choices, len(masks), len(possible),
                len(possible)-len(choices), over)


def public(text: str) -> Plan:
    values = ([], [], [])
    roles = []
    for hit in panel.find(text):
        values[hit.role].append(hit.symbol)
        if len(values[hit.role]) > c.N+2:
            raise c.Refusal("Слишком много упоминаний одной роли")
        roles.append(hit.role)
    return plan(tuple(roles), tuple(tuple(x) for x in values))

