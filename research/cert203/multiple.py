"""Exact rational lower bounds for simultaneous word edits at distinct positions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import comb, lcm

from wassermark.meaning_resilience import _Masks, _position_counts
from wassermark.meaning_text import _pieces


@dataclass(frozen=True)
class Survival:
    """The numerator of the order-k probability is mass[k], not a sample count."""

    targets: int
    scale: int
    mass: tuple[int, ...]

    def exact(self, k):
        if type(k) is not int or k < 0 or k >= len(self.mass):
            raise ValueError("order not available")
        return Fraction(self.mass[k], comb(self.targets, k) * self.scale**k)


def rows(text, active, *, include_singletons=True, excluded_groups=frozenset()):
    p = _pieces(text)
    masks = _Masks(p, active)
    return tuple(
        _position_counts(
            p, masks, Counter(p.groups), include_singletons, frozenset(excluded_groups)
        )
    )


def bound(counts, limit, weights=(1, 1, 1)):
    """Count conservative successes without rounding, up to min(limit,N)."""
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    if len(weights) != 3 or any(type(w) is not int or w < 0 for w in weights) or not sum(weights):
        raise ValueError(
            "supply nonnegative integer weights for deletion, replacement and insertion"
        )
    wd, wr, wi = weights
    n = len(counts)
    degree = min(limit, n)
    if not degree:
        return Survival(n, 1, (1,))
    scale = 1
    if wr or wi:
        scale = lcm(*(set(r[2] for r in counts)))
        if not scale:
            raise ValueError("no other word form is available")
    # free[k] counts cases in which the current last position does not
    # consume the edge to its right. blocked[k] ends in a replacement or
    # deletion and is usable only after a gap or group boundary.
    free = [1] + [0] * degree
    blocked = [0] * (degree + 1)
    prev, group = -2, None
    for index, (j, g, size, d, r, i) in enumerate(counts, 1):
        adjacent = g == group and j == prev + 1
        factor = scale // size if wr or wi else 0
        insert = wi * i * factor
        change = wd * d * scale + wr * r * factor
        for k in range(min(degree, index), 0, -1):
            prior = free[k - 1] if adjacent else free[k - 1] + blocked[k - 1]
            free[k] += blocked[k] + insert * prior
            blocked[k] = change * prior
        prev, group = j, g
    return Survival(n, scale * sum(weights), tuple(f + b for f, b in zip(free, blocked)))


def multiple(
    text,
    active,
    limit=10,
    *,
    weights=(1, 1, 1),
    include_singletons=True,
    excluded_groups=frozenset(),
):
    """Bound preservation of the fixed projection, not competing decoders.

    Draw k distinct positions uniformly from alphabetic targets. Independently
    draw an operation at each target with the given weights, then an occurrence
    of a different normalized word for insertions/substitutions. All positions
    and words refer to the unmodified input, even if some are later erased.
    """
    scans = rows(
        text, active, include_singletons=include_singletons, excluded_groups=excluded_groups
    )
    return bound(scans, limit, weights)
