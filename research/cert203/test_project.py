"""Brute-force tests with Project's original feature generator and full strings."""

from __future__ import annotations

from collections import Counter
from itertools import product
from random import Random

import pytest

from research.rank201.observe import Project, features
from wassermark.meaning_text import _pieces

from .project import local


def _terms(p, active):
    result = set()
    a = ""
    for j, w in enumerate(p.tokens):
        g = p.groups[j]
        edges = [(a, w)]
        a = w
        if j + 1 == len(p.tokens) or g != p.groups[j + 1]:
            edges.append((w, ""))
            a = ""
        for u, v in edges:
            for gate, detail in features(u, v):
                if gate in active:
                    result.symmetric_difference_update({(g, gate, detail)})
    return result


def _check(text, active, include_singletons, *, values=True):
    p = _pieces(text)
    lower = local(text, active, include_singletons=include_singletons)
    baseline = _terms(p, active)
    pre = Project(p, active).value() if values else None
    sizes = Counter(p.groups)
    singles = 0
    kept = [0, 0, 0]
    totals = [0, 0, 0]
    rates = [[], [], []]
    for j, w in enumerate(p.tokens):
        if not w.isalpha():
            continue
        if sizes[p.groups[j]] == 1:
            singles += 1
            if not include_singletons:
                continue
        a, b = p.starts[j], p.ends[j]
        other = [t for t in p.tokens if t.isalpha() and t != w]
        for kind, mode in enumerate([[""], other, [v + " " + text[a:b] for v in other]]):
            if not mode:
                continue
            accepted = 0
            for replacement in mode:
                modified = text[:a] + replacement + text[b:]
                after = _pieces(modified)
                if after.n == p.n and _terms(after, active) == baseline:
                    accepted += 1
                    if values:
                        assert Project(after, active).value() == pre
            kept[kind] += accepted
            totals[kind] += len(mode)
            rates[kind].append(accepted / len(mode))
    assert lower.singletons == singles
    assert lower.total == tuple(totals)
    assert lower.same == tuple(kept), (text, active, kept, lower)
    for measured, expected in zip(lower.rates, rates):
        if not expected:
            assert measured is None
        else:
            assert measured == pytest.approx(sum(expected) / len(expected))


def _all(text):
    symbols = set(_pieces(text).tokens) | {""}
    return sorted({g for pair in product(symbols, repeat=2) for g, d in features(*pair)})


@pytest.mark.parametrize(
    "families",
    [
        "W",
        "B",
        "S",
        "F",
        "L",
        "R",
        "Y",
        "X",
        "T",
        "A",
        "C",
        "D",
        "d",
        "y",
        "x",
        "t",
        "h",
        "p",
        "q",
        "xyt",
        "pq",
        "dhB",
        "LXADtq",
        "",
    ],
)
def test_each_feature_family(families):
    text = "Дождь. На краю в мае маки и реки и руки, а в поле море. 87 cats."
    active = {g for g in _all(text) if g[0] in families}
    assert families == "" or active
    _check(text, active, True)


@pytest.mark.parametrize("include", [True, False])
def test_shape_edge_cases(include):
    cases = [
        "",
        "Слово.",
        "Один. Два! Три.",
        "И и и. И.",
        "Числа 12 и 23.",
        "Мама мама мама папа мама. Ёлка ёлка и иголка.",
        "A1B 1000 баллов и мёд. Полёт льда.",
        "Музыка века. Время года весна. И зима, и зима. Век веком.",
        "A B b. ß Ы я ёж. Xyz and XYZ, 100000 и 100.",
        "Поля поля поля поля. Пионы пионы пионы. Реки, берега, леса.",
    ]
    rng = Random(20306)
    for text in cases:
        possible = _all(text)
        for frac in [0, 0.07, 0.13, 0.5, 1.0]:
            active = {gate for gate in possible if rng.random() < frac}
            _check(text, active, include)


def test_partial_coarse_gates_repeated_contexts():
    rng = Random(20311)
    pool = "там там ели пели денек реки и руки или сад a кот кот 300 осень баня".split()
    for i in range(30):
        text = " ".join(rng.choices(pool, k=6)) + ". " + " ".join(rng.choices(pool, k=3))
        possible = _all(text)
        active = {
            gate for gate in possible if rng.random() < (0.3 if gate[0] in "xytpqdBh" else 0.008)
        }
        _check(text, active, bool(i % 2))


def test_future_unknown_gate_is_reported():
    with pytest.raises(ValueError):
        local("Первое предложение.", {"Zfuture"})
