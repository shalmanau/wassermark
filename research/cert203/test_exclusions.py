"""Public certificate API, including deliberately excluded target groups."""

from __future__ import annotations

from collections import Counter
from itertools import product
from statistics import mean

import pytest

from wassermark.meaning_rank import RULES, Ranked
from wassermark.meaning_resilience import local
from wassermark.meaning_text import _pieces

from .test_project import _terms


def _reference(text):
    p = _pieces(text)
    terms = _terms(p, RULES)
    original = Ranked(p).value()
    for j, w in enumerate(p.tokens):
        if not w.isalpha():
            continue
        choices = [v for v in p.tokens if v.isalpha() and v != w]
        a, b = p.starts[j], p.ends[j]
        cells = []
        for variants in ([""], choices, [v + " " + text[a:b] for v in choices]):
            valid = 0
            for v in variants:
                after = _pieces(text[:a] + v + text[b:])
                if p.n == after.n and _terms(after, RULES) == terms:
                    valid += 1
                    assert Ranked(after).value() == original
            cells.append((valid, len(variants)))
        yield p.groups[j], cells


@pytest.mark.parametrize(
    "text",
    [
        "Сад. Сад сад река. Кино и река. Вновь.",
        "Вновь. В мае они уехали. 2024! В мае снова.",
        "К примеру, осенью. Дети. Ёлка ёлка и еж. 1 2.",
        "Лето. Зима. Осень.",
        "Ёж ёж. Еж.",
        "123. 456.",
    ],
)
def test_every_subset_of_excluded_groups(text):
    p = _pieces(text)
    sizes = Counter(p.groups)
    positions = list(_reference(text))
    assert local(text, RULES) == local(
        text, RULES, include_singletons=True, excluded_groups=frozenset()
    )
    for include in (True, False):
        rows = [(g, cells) for g, cells in positions if include or sizes[g] > 1]
        for bits in product([False, True], repeat=p.n):
            excluded = {j for j, value in enumerate(bits) if value}
            got = local(text, RULES, include_singletons=include, excluded_groups=excluded)
            assert got.singletons == sum(sizes[g] == 1 for g, _ in positions)
            for i in range(3):
                counts = [(0 if g in excluded else cell[i][0], cell[i][1]) for g, cell in rows]
                assert got.total[i] == sum(n for _, n in counts)
                assert got.same[i] == sum(q for q, _ in counts)
                rates = [q / n for q, n in counts if n]
                if rates:
                    assert got.rates[i] == pytest.approx(mean(rates))
                else:
                    assert got.rates[i] is None


def test_source_pool_includes_excluded_groups_and_all_repetitions():
    # Eligible targets are the two copies of 'море'. The only possible
    # replacement word lives in an excluded, singleton group.
    text = "Море море. Поле."
    result = local(text, (), include_singletons=False, excluded_groups={1})
    assert result.total == (2, 2, 2)
    assert result.same == result.total
    assert result.rates == (1, 1, 1)
    first = local(text, (), excluded_groups={0})
    assert first.total == (3, 4, 4)
    assert first.same == (0, 2, 2)
    # Equal weight per target. The two individual pairs in group 1 are
    # both successes, but only one of the three targets is in group 1.
    assert first.rates == (0, 1 / 3, 1 / 3)
