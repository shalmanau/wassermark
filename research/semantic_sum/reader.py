"""Decode a pair of positive products with one unlabelled total.

Reuses the frozen S16 catalog, key, family correction and threshold decisions.
Only the list reconstruction and agreement scores differ.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations, product
from math import comb

from wassermark.paired_examples import (
    DOMAINS, MAX_COMBINATIONS, P, assess, facts_from, fives, rank, recover,
    stage, unrank,
)


def observations(domain, r: int) -> tuple[tuple, tuple, tuple]:
    """Two rates, two durations, three same-unit results with multiplicity."""
    i, j = unrank(r)
    a, b, u = domain.values(i)
    x, y, v = domain.values(j)
    return (a, x), (b, y), (u, v, u+v)


def _emit(i, j):
    if i is not None and j is not None and i != j:
        r = rank(i, j)
        if r < P:
            yield r


def _factors(domain, number):
    if len(domain.x) <= len(domain.y):
        for a in domain.x:
            if number % a == 0:
                yield stage(domain, a, number//a)
    else:
        for b in domain.y:
            if number % b == 0:
                yield stage(domain, number//b, b)


def _list(domain, a, b, c):
    """All compatible scenarios for exactly five observations, by output count."""
    if len(c) == 1:  # Both rates and both times. Output may have any of three roles.
        for durations in (b, b[::-1]):
            u, v = a[0]*durations[0], a[1]*durations[1]
            if c[0] in (u, v, u+v):
                yield from _emit(stage(domain, a[0], durations[0]), stage(domain, a[1], durations[1]))
        return
    if len(c) == 2:  # Either both products, or the smaller product and total.
        u, v = sorted(c)
        for left, right in ((u, v), (u, v-u)):
            if right > 0:
                r = fives(domain, (a, b, (left, right)))
                if r is not None and r < P:
                    yield r
        return
    u, v, total = sorted(c)
    if u+v != total:
        return
    if not b:
        for p, q in ((u, v), (v, u)):
            yield from _emit(recover(domain, a[0], None, p), recover(domain, a[1], None, q))
    elif not a:
        for p, q in ((u, v), (v, u)):
            yield from _emit(recover(domain, None, b[0], p), recover(domain, None, b[1], q))
    elif a[0]*b[0] in (u, v):
        i = stage(domain, a[0], b[0])
        for j in _factors(domain, total-a[0]*b[0]):
            yield from _emit(i, j)
    else:
        for p, q in ((u, v), (v, u)):
            yield from _emit(recover(domain, a[0], None, p), recover(domain, None, b[0], q))


def lists(domain, a, b, c) -> set[int]:
    if len(a)+len(b)+len(c) != 5 or len(a)>2 or len(b)>2 or not 1<=len(c)<=3:
        raise ValueError("need a compatible five-subset shape")
    return set(_list(domain, a, b, c))


def group(domain, facts):
    raw = [Counter() for _ in range(3)]
    for tag, val in facts:
        if tag not in domain.tags:
            continue
        role = domain.tags.index(tag)
        factor = domain.factors[role]
        if val <= 0 or val % factor:
            continue
        number = int(val // factor)
        if ((role == 0 and number not in domain.x) or
                (role == 1 and number not in domain.y) or
                (role == 2 and number > 2*domain.x[-1]*domain.y[-1])):
            continue
        # The total of two strictly positive products cannot repeat a product.
        if raw[role][number]<2:
            raw[role][number] += 1
    return raw


SHAPES = ((2,2,1), (2,1,2), (1,2,2), (0,2,3), (2,0,3), (1,1,3))


def candidates(domain, counts, budget=MAX_COMBINATIONS):
    sizes = [c.total() for c in counts]
    total = sum(comb(sizes[0], a)*comb(sizes[1], b)*comb(sizes[2], c) for a,b,c in SHAPES)
    if total > budget:
        return None
    if not total:
        return {}
    values = tuple(tuple(a.elements()) for a in counts)
    found = {}
    for shape in SHAPES:
        if any(n<s for n,s in zip(sizes, shape, strict=True)):
            continue
        groups = [combinations(a,n) for a,n in zip(values,shape,strict=True)]
        for a,b,c in product(*groups):
            for r in _list(domain, a,b,c):
                if r not in found:
                    matches = 0
                    for observed, required in zip(counts, observations(domain,r), strict=True):
                        matches += sum(min(observed[n], k) for n,k in Counter(required).items())
                    if matches < 5:
                        raise ArithmeticError("invalid candidate")
                    found[r] = matches
    return found


def possible(facts):
    values = tuple(facts)
    return [candidates(d, group(d,values)) for d in DOMAINS]


def read(text, keys, *, alpha=.001):
    return assess(possible(facts_from(text)), keys, alpha=alpha)
