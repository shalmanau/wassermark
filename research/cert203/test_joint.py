"""Cross-check finite-vocabulary translation and one-group allowance by enumeration."""

from fractions import Fraction
from itertools import combinations, product
from math import comb

import pytest

from wassermark.meaning_contrast import Contrast, _edge, _node
from wassermark.meaning_rank import RULES, features
from wassermark.meaning_text import _pieces

from .joint import joint, translated
from .test_project import _terms


def _contrast(p):
    terms = set()
    a = ""
    for j, w in enumerate(p.tokens):
        g = p.groups[j]
        if _node(w):
            terms.symmetric_difference_update({(g, w)})
        if _edge(a, w):
            terms.symmetric_difference_update({(g, a, w)})
        a = w
        if j + 1 == len(p.tokens) or g != p.groups[j + 1]:
            if _edge(a, ""):
                terms.symmetric_difference_update({(g, a, "")})
            a = ""
    return terms


def test_vocabulary_covers_compiled_contrast():
    words = _pieces(
        "Вновь весьма конечно в например и там однако 22 1999 снова вначале согласно года января A ABC гость называемый иной примерно рассказывать дети мысли и решили о нем разные итоги десять я"
    ).tokens
    gates = translated(words)
    for a, b in product(("", *words), repeat=2):
        fired = [g for g, _ in features(a, b) if g in gates]
        assert any(g[0] == "W" for g in fired) == bool(b and _node(b))
        assert any(g[0] != "W" for g in fired) == _edge(a, b)


@pytest.mark.parametrize(
    "text", ["Вновь дом. Лето снова.", "И вот примерно. Ещё.", "Дерево и два дерева."]
)
@pytest.mark.parametrize("gates", [frozenset(), RULES])
def test_enumerated_pair_guarantees(text, gates):
    p = _pieces(text)
    n0 = _terms(p, gates)
    c0 = _contrast(p)
    merged = translated(p.tokens) | gates
    m0 = _terms(p, merged)
    ref = tuple(Contrast(p).symbols(5))
    options = {}
    for i, w in enumerate(p.tokens):
        a, b = p.starts[i], p.ends[i]
        others = [v for v in p.tokens if v != w]
        opts = []
        for op, variants in enumerate([[""], others, [v + " " + text[a:b] for v in others]]):
            for value in variants:
                after = _pieces(text[:a] + value + text[b:])
                if p.n != after.n:
                    continue
                n = _terms(after, gates) == n0
                c = _contrast(after) == c0
                assert (_terms(after, merged) == m0) == (n and c)
                if n:
                    opts.append((op, value, c, Fraction(1, 3 * len(variants))))
        options[i] = opts
    for marked in product([True, False], repeat=p.n):
        safe = {g for g, flag in enumerate(marked) if flag}
        found = joint(text, gates, limit=2, safe_groups=safe)
        strict = permitted = all_n = Fraction(0)
        for i, j in combinations(options, 2):
            for x, y in product(options[i], options[j]):
                if i + 1 == j and p.groups[i] == p.groups[j] and x[0] != 2:
                    continue
                mass = x[3] * y[3] / comb(len(options), 2)
                all_n += mass
                altered = {p.groups[z] for z, q in ((i, x), (j, y)) if not q[2]}
                if not altered:
                    strict += mass
                if len(altered) <= 1 and altered <= safe:
                    permitted += mass
                    changed = text[: p.starts[j]] + y[1] + text[p.ends[j] :]
                    changed = changed[: p.starts[i]] + x[1] + changed[p.ends[i] :]
                    result = _pieces(changed)
                    assert result.n == p.n and _terms(result, gates) == n0
                    symbols = tuple(Contrast(result).symbols(5))
                    assert {g for g, (a, b) in enumerate(zip(ref, symbols)) if a != b} <= altered
        assert found.both.exact(2) == strict
        assert found.one.exact(2) == permitted
        assert found.ranked.exact(2) == all_n
