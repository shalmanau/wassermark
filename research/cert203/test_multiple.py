"""Enumerate weighted simultaneous transformations of short documents."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb, prod

import pytest

from research.rank201.observe import Project
from wassermark.meaning_resilience import local
from wassermark.meaning_text import _pieces

from .multiple import multiple
from .test_project import _terms


def _check_many(text, gates, weights, include, exclude):
    p = _pieces(text)
    sizes = Counter(p.groups)
    ref = _terms(p, gates)
    value = Project(p, gates).value()
    choices = {}
    for j, w in enumerate(p.tokens):
        if not w.isalpha() or (not include and sizes[p.groups[j]] == 1):
            continue
        a, b = p.starts[j], p.ends[j]
        alternatives = [t for t in p.tokens if t.isalpha() and t != w]
        options = []
        for op, variants in enumerate(
            [[""], alternatives, [t + " " + text[a:b] for t in alternatives]]
        ):
            if not weights[op]:
                continue
            q = Fraction(weights[op], sum(weights) * len(variants))
            for variant in variants:
                changed = _pieces(text[:a] + variant + text[b:])
                safe = (
                    p.groups[j] not in exclude
                    and p.n == changed.n
                    and _terms(changed, gates) == ref
                )
                options.append((op, variant, q, safe))
        choices[j] = options

    cert = multiple(
        text, gates, 3, weights=weights, include_singletons=include, excluded_groups=exclude
    )
    assert cert.targets == len(choices)
    for k in range(min(3, len(choices)) + 1):
        mass = Fraction(0)
        for indices in combinations(choices, k):
            for edits in product(*(choices[j] for j in indices)):
                if not all(e[3] for e in edits):
                    continue
                if any(
                    a + 1 == b and p.groups[a] == p.groups[b] and e[0] != 2
                    for a, b, e in zip(indices, indices[1:], edits)
                ):
                    continue
                changed = text
                for j, e in reversed(list(zip(indices, edits))):
                    changed = changed[: p.starts[j]] + e[1] + changed[p.ends[j] :]
                observed = _pieces(changed)
                assert p.n == observed.n
                assert _terms(observed, gates) == ref
                assert Project(observed, gates).value() == value
                mass += prod(e[2] for e in edits)
        assert mass / comb(len(choices), k) == cert.exact(k)


@pytest.mark.parametrize("weights", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (1, 3, 7)])
@pytest.mark.parametrize(
    "text,gates,include,exclude",
    [
        ("Я я ты сад", {"t11", "Bад"}, True, set()),
        ("Я ты. Мы вы.", {"T12", "t22", "Wмы"}, False, set()),
        ("Вода. Зима лето. Кино.", {"Bма", "h1ма"}, True, {2}),
        ("Годы 7 море и сны.", {"Y1море", "qи", "d1"}, True, set()),
    ],
)
def test_weighted_exact_for_separated_changes(text, gates, weights, include, exclude):
    _check_many(text, gates, weights, include, exclude)


def test_adjacent_actions_are_allowed_after_earlier_insertion():
    text = "А Б В Г"
    q = multiple(text, (), 20)
    assert [q.exact(k) for k in range(5)] == [1, 1, Fraction(2, 3), Fraction(2, 9), Fraction(1, 27)]
    for weights in [(0, 1, 0), (1, 0, 0)]:
        assert multiple(text, (), 2, weights=weights).exact(2) == Fraction(1, 2)
    assert multiple(text, (), 4, weights=(0, 0, 1)).exact(4) == 1
    with pytest.raises(ValueError):
        q.exact(5)


def test_same_first_order_as_single_certificate():
    text = "Раз две три. Начало. Снова первые три года. Вновь и снова."
    gates = {"Wтри", "T12", "xXто"}
    for omitted in ({0, 1}, {2}, set()):
        for singles in (True, False):
            options = dict(include_singletons=singles, excluded_groups=omitted)
            first = local(text, gates, **options)
            for weights in [(0, 1, 0), (1, 0, 0), (0, 0, 1), (1, 3, 1)]:
                q = multiple(text, gates, 5, weights=weights, **options)
                assert float(q.exact(1)) == pytest.approx(
                    sum(w * f for w, f in zip(weights, first.rates)) / sum(weights)
                )


def test_empty_channels_and_bad_parameters():
    assert multiple("123.", set()).exact(0) == 1
    with pytest.raises(ValueError):
        multiple("Дом дом.", set(), weights=(0, 1, 0))
    assert multiple("Дом дом.", set(), weights=(1, 0, 0)).exact(1) == 1
    for bad in [(-1, 1, 1), (0, 0, 0), (0, 0, 1.0), (1,)]:
        with pytest.raises(ValueError):
            multiple("Дом и сад.", (), weights=bad)
    with pytest.raises(ValueError):
        multiple("Дом и сад.", (), -1)
