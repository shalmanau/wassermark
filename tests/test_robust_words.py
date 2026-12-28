"""B2 construction checks, including independent complete short-lattice searches."""

from collections import Counter
from itertools import product
from math import prod

import pytest

from wassermark import robust_words as b
from wassermark.wordcode import Choice, MarkError, Option, example, words


def pack(x):
    return sum(v*prod(b.RADICES[:i]) for i, v in enumerate(x))


def test_edit_balls_exhaustive():
    assert len(b.COLOURS) == len(set(b.COLOURS)) == 17
    assert len(b.CENTRES) == len(set(b.CENTRES)) == 17
    assert min(sum(x != y for x, y in zip(a, c, strict=True))
               for a, c in product(b.CENTRES, repeat=2) if a != c) == 8
    # Compute each old-colour/new-colour combination independently, including
    # zero for absence. Several differences within a single ball coincide.
    labels = bytearray(b.SIZE)
    for code, centre in enumerate(b.CENTRES):
        for old, new in product(b.COLOURS, repeat=2):
            v = tuple((x-a+c) % m for x, a, c, m in zip(centre, old, new, b.RADICES, strict=True))
            assert b._READ[v] == code
            assert labels[pack(v)] in (0, code+1)
            labels[pack(v)] = code+1
    counts = Counter(labels)
    assert counts[0] == b.SIZE - 17*244
    assert all(counts[i] == 244 for i in range(1, 18))
    assert b.ALPHA == 4148/1_889_568 < 24/4093
    assert b.EXACT == 17/1_889_568 < .001 < b.ALPHA


def test_prepared_lattice_is_a_bijection():
    text, slots = example()
    variable = set()
    for slot in slots:
        counters = [Counter(words(opt.text)) for opt in slot.options]
        for w in set().union(*counters):
            if len({c[w] for c in counters}) > 1:
                variable.add(w)
    assert variable == set(b._FIXED)
    code = b.RobustWords(b"public-test", 731)
    edges, minimum = code._groups(text, slots)
    assert minimum == 0
    used = set()
    for group in edges:
        active = {i for e in group for i, v in enumerate(e.delta) if v}
        assert len(active) == 1
        i = active.pop()
        assert {e.delta[i] for e in group} == set(range(b.RADICES[i]))
        used.add(i)
    assert len(used) == len(slots) == 15
    assert prod(map(len, edges)) == b.SIZE


@pytest.mark.parametrize("number", [None, 0, 3, 10, 15])
def test_every_position_and_colour(number):
    code = b.RobustWords(b"public-test", 731)
    text, slots = example()
    sent, info = code.mark(text, slots, number)
    assert info["number"] == number and info["exact"] and info["p"] == b.EXACT
    seq = words(sent)
    assert code.detect("  ".join(seq).upper()) == info
    replacements = [g.split()[0] for g in b.VOCABULARY]
    for i in range(len(seq)+1):
        for v in replacements:
            for removed in (0, 1):
                out = code.detect(" ".join(seq[:i] + [v] + seq[i+removed:]))
                assert out["detected"] and out["number"] == number
        out = code.detect(" ".join(seq[:i] + seq[i+1:]))
        assert out["detected"] and out["number"] == number


def test_cheapest_path_including_word_count():
    # Several spans share a colour. The full Cartesian product is small here.
    options = [
        ("кажется", "выглядит", "нередко кажется"),
        ("самом деле", "действительности", "вот"),
        ("друг друга", "меняются", "фазы"),
        ("выглядит", "кажется"),
    ]
    text, slots = "раз два три ", []
    for group in options:
        start = len(text)
        text += group[0]
        slots.append(Choice(start, len(text), tuple(Option(word, j) for j, word in enumerate(group))))
        text += " "
    mapper = b.RobustWords(b"public-test", 0)
    prices = {}
    for pick in product(*(s.options for s in slots)):
        out = "раз два три " + " ".join(o.text for o in pick) + " "
        if len(words(out)) < 9:
            continue
        vector = mapper._sum(words(out))
        cost = sum(o.cost for o in pick)
        prices.setdefault(vector, {})[out] = cost
    for goal, candidate_costs in prices.items():
        code = b.RobustWords(b"public-test", pack(b._minus(b.CENTRES[7], goal)))
        chosen, info = code.mark(text, slots, 7)
        assert info["exact"] and candidate_costs[chosen] == min(candidate_costs.values())
        assert len(words(chosen)) >= 9


def test_empty_invalid_and_persistent(tmp_path):
    a = b.RobustWords.load(tmp_path)
    c = b.RobustWords.load(tmp_path)
    text, slots = example()
    new, result = a.mark(text, slots, 5)
    assert c.detect(new) == result
    assert all(p.stat().st_mode & 0o077 == 0 for p in tmp_path.iterdir())
    assert a.detect("")["p"] == 1.
    with pytest.raises(MarkError):
        a.mark(new, [], 4)
    with pytest.raises(MarkError):
        a.mark("в этом примере меньше девяти слов", [])
    with pytest.raises(MarkError):
        a.mark(text, slots, True)
    with pytest.raises(ValueError):
        a.mark(text, slots[::-1])
    with pytest.raises(ValueError):
        a.mark(text, [Choice(0, 3, (Option(text[:3], 0.),))])
    with pytest.raises(ValueError):
        a.mark(text, [Choice(0, 5, (Option("ничего", 0.),))])
    with pytest.raises(ValueError):
        b.RobustWords(b"K", b.SIZE)
