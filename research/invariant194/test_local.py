"""Brute-force the complete position channel, including repeated words."""

from collections import Counter
from itertools import product
from random import Random

import pytest

from research.invariant194.local import _vocabulary, local
from wassermark.meaning_contrast import Contrast, _edge, _node
from wassermark.meaning_invariant import _RULES, Invariant, _active, _label
from wassermark.meaning_text import _pieces


def _reference(p, profile):
    terms = set()
    for i, w in enumerate(p.tokens):
        g = p.groups[i]
        left = p.tokens[i - 1] if i and p.groups[i - 1] == g else ""
        if _node(w) if profile is Contrast else "W" + _label(w) in _RULES:
            terms.symmetric_difference_update({(g, w)})
        edge = _edge if profile is Contrast else _active
        if edge(left, w):
            terms.symmetric_difference_update({(g, left, w)})
        if i + 1 == len(p.tokens) or p.groups[i + 1] != g:
            if edge(w, ""):
                terms.symmetric_difference_update({(g, w, "")})
    return terms


def _exhaust(text, profile, key, width):
    p = _pieces(text)
    reference = _reference(p, profile)
    mask = (1 << width) - 1
    original = profile(p, key=key).value() & mask
    sizes = Counter(p.groups)
    truth = [0, 0, 0]
    totals = [0, 0, 0]
    rates = [[], [], []]
    for j, w in enumerate(p.tokens):
        if not w.isalpha() or sizes[p.groups[j]] < 2:
            continue
        a, b = p.starts[j], p.ends[j]
        subs = [v for v in p.tokens if v.isalpha() and v != w]
        for kind, choices in enumerate([[""], subs, [v + " " + text[a:b] for v in subs]]):
            if not choices:
                continue
            correct = 0
            for v in choices:
                q = _pieces(text[:a] + v + text[b:])
                if _reference(q, profile) == reference:
                    assert original == profile(q, key=key).value() & mask
                    correct += 1
            truth[kind] += correct
            totals[kind] += len(choices)
            rates[kind].append(correct / len(choices))
    result = local(text, profile)
    assert result.total == tuple(totals)
    assert result.same == tuple(truth)
    for found, terms in zip(result.rates, rates):
        if terms:
            assert found == pytest.approx(sum(terms) / len(terms))
        else:
            assert found is None


@pytest.mark.parametrize("profile", [Invariant, Contrast])
def test_equal_to_every_edit_and_conservative_for_every_projected_width(profile):
    rng = Random(19501)
    fixed = [
        "",
        "Вновь.",
        "И И И. И!",
        "А ещё 2024 года. Да.",
        "Мама мама мама папа мама. И папа тот же.",
        "И я, и мы. Вновь в Минске, вновь в мае!",
        "A 10B C D. Eins zwei и три. В границах 2024 года.",
        "ß ёж ЕЖ. Снова встретили ежа. К примеру, его не было.",
    ]
    pool = "примерно вновь года января над сад еще игра дети и но по край тот лишь много кино 100 имя in".split()
    docs = fixed + [
        " ".join(rng.choices(pool, k=6)) + ". " + " ".join(rng.choices(pool, k=4))
        for _ in range(10)
    ]
    for i, t in enumerate(docs):
        _exhaust(t, profile, rng.randbytes(10), (1, 8, 44)[i % 3])


@pytest.mark.parametrize("profile", [Invariant, Contrast])
def test_neighbour_masks_reproduce_active_gates(profile):
    # Include all frozen literals as possible words and vary shape partners.
    corpus = "согласно по мне января годов мост вновь и киносей словно слова исток веками имя кольцо на века слово 123 E é 1x"
    from wassermark.meaning_contrast import _COMBINED

    sample = []
    for rule in sorted(_COMBINED):
        if rule[0] in "LR":
            sample.append(rule[1:])
        if rule[0] in "PQ":
            sample.append(rule[2:])
        if rule[0] in "SU":
            sample.append("га" + rule[1:])
    p = _pieces(corpus + " " + " ".join(sample))
    occ, nodes, edge, after, before = _vocabulary(p, profile)
    for known, candidate in product(nodes, occ):
        bits = occ[candidate]
        assert (after[known] & bits) == (0 if nodes[candidate] or edge(known, candidate) else bits)
        assert (before[known] & bits) == (0 if nodes[candidate] or edge(candidate, known) else bits)


def test_refuse_unknown_projection():
    with pytest.raises(ValueError):
        local("Сравним две версии.", object)
