from fractions import Fraction
from itertools import combinations, product

import pytest

from research.semantic_examples.quantity import mentions
from research.semantic_examples.reader import Matcher, tail
from research.semantic_examples.render import paragraph
from research.semantic_examples.worlds import DOMAINS, N, PUBLIC, book, book_mask, describe


@pytest.fixture(scope="module")
def matcher():
    return Matcher()


def test_exhaustive_pairs():
    seen = set()
    for spec in DOMAINS:
        assert len(spec.x) * len(spec.y) == N
        for j in range(N):
            a, b, c = spec.values(j)
            assert a > 0 and b > 0 and c == a * b
            for pair in combinations(spec.quantities(j), 2):
                k = tuple(sorted(pair))
                assert k not in seen
                seen.add(k)
    assert len(seen) == 6 * N * 3


def test_small_hypergeometric():
    for k in (1, 2):
        groups = list(combinations(range(5), k))
        for a, b in product(range(6), repeat=2):
            successes = sum(min(x) < a or min(y) < b for x, y in product(groups, repeat=2))
            assert tail((a, b), n=5, k=k) == Fraction(successes, len(groups) ** 2)
    assert tail((1, 0, 0, 0, 0, 0)) == Fraction(1, 1024)


def test_roles_reversibility(matcher):
    plans = book(PUBLIC[0])
    key = book_mask(plans)
    for d, group in enumerate(plans):
        for j in group:
            for drop in (None, 0, 1, 2):
                data = matcher.match(paragraph(d, j, drop=drop))
                main = data["Any2"]
                assert list(describe(main.pairs)) == [(DOMAINS[d].name, j)]
                assert main.max_level(key) == (3 if drop is None else 2)
                assert main.pvalue(key) == Fraction(1, 1024)
                assert data["Inputs"].max_level(key) == (0 if drop in (0, 1) else 2)


def test_multiple_candidates_and_refusal(matcher):
    plans = book(PUBLIC[0])
    key = book_mask(plans)
    a = paragraph(0, plans[0][0])
    b = paragraph(1, plans[1][0])
    both = matcher.match(a + " " + b)["Any2"]
    assert Fraction(1, 1000) < both.pvalue(key) < Fraction(1, 100)
    without = matcher.match("The train covers 1000 meters.")["Any2"]
    assert not without.pairs and without.pvalue(key) == 1
    # In the raw baseline a ticket's cost can coincide with the number sold.
    once = matcher.match("The ticket costs $10.")["Digits"]
    twice = matcher.match("The 10 tickets each cost $10.")["Digits"]
    assert not once.pairs and twice.pairs
    assert matcher.match(a + " Contradiction: 500 meters.")["Any2"].max_level(key) == 3


def test_lexicon_and_arithmetic():
    vals = list(mentions(
        "Thirty-five meters per second, forty seconds and one thousand, four hundred meters. "
        "1,2 кВт·ч, одна тысяча двести ватт-часов, 36 km/h, 0.015 m³, $12,000."
    ))
    assert [z.quantities[0] for z in vals] == [
        ("speed", 35), ("time", 40), ("length", 1400), ("energy", 1200),
        ("energy", 1200), ("speed", 10), ("volume", 15), ("usd", 12000),
    ]


def test_one_mention_cannot_cover_two_roles(matcher):
    first_two = tuple(DOMAINS[0].quantities(50)[:2])
    single, _ = matcher._levels(matcher.typed, [first_two])
    doubled, _ = matcher._levels(matcher.typed, [first_two, first_two])
    assert not single.pairs and doubled.pairs


def test_transfers(matcher):
    for d in range(len(DOMAINS)):
        for j in (0, 31, 1599, N - 1):
            for variant in ("units", "russian"):
                obs = matcher.match(paragraph(d, j, variant))["Any2"]
                assert list(describe(obs.triples)) == [(DOMAINS[d].name, j)]


def test_paired_prompts(matcher):
    from research.semantic_examples.gpu_data import make
    rows, truth = make()
    assert len(rows) == len(truth) == 12
    for d in range(6):
        x, y = rows[2*d:2*d + 2]
        assert x["source"] == y["source"] and x["seed"] == y["seed"]
        assert x["system"] == y["system"] and x["arm"] == "plain" and y["arm"] == "marked"
    for row, label in zip(rows, truth):
        assert set(row) == {"source", "prompt", "seed", "arm", "system"}
        assert row["source"] == label["source"] and row["arm"] == label["arm"]
        matches = matcher.match(row["prompt"])["Any2"]
        assert list(describe(matches.triples)) == [(label["domain"], label["index"])]
        if row["arm"] == "marked":
            assert matches.pvalue(book_mask(book(label["key_seed"]))) == Fraction(1, 1024)
