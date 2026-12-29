"""S17-R tests, including malformed inputs and an independent exhaustive reader."""
from itertools import combinations
from math import comb
from random import Random

import pytest

from research.paired_entities.rs_check import (
    as_facts, brute, direct, key, operations, probability,
)
from wassermark.entity_rs import SLOTS, candidates, encode


IDENTITY = (tuple(range(160)),) * 3


def test_edges_and_omissions():
    assert encode(IDENTITY, 0) == ((0, 0, 0), (80, 80, 80))
    for k in (0, 1, 256, 257, 79**2, SLOTS - 1):
        a, b = encode(IDENTITY, k)
        assert all(0 <= v < 79 for v in a)
        assert all(80 <= v < 159 for v in b)
        full = [(t % 3, v) for t, v in enumerate(a + b)]
        for subset in combinations(full, 4):
            observed = as_facts(2 * subset)
            assert candidates(IDENTITY, observed) == {k: 4}
        assert candidates(IDENTITY, as_facts(full[:3])) == {}


def test_highest_score_is_original():
    rng = Random(617301)
    permutations = key(rng)
    for k in (1, 256, 257, 12600, SLOTS - 1):
        a, b = encode(permutations, k)
        items = [(i % 3, e) for i, e in enumerate(a + b)]
        for _, observed, expected in operations(items, rng):
            facts = as_facts(observed)
            found = candidates(permutations, facts)
            assert found[k] == expected
            assert all(i == k or score < expected for i, score in found.items())
            assert probability(tuple(map(len, facts)), expected) <= .001


def test_ambiguous_mixture_and_complete_search():
    rng = Random(617303)
    perms = key(rng)
    bank = direct(perms)
    observed = as_facts((i % 3, e) for k in (0, 207, 59901) for i, e in enumerate(bank[k]))
    results = candidates(perms, observed)
    assert results == brute(bank, observed)
    assert sum(s == 6 for s in results.values()) >= 3
    entire = (frozenset(range(160)),) * 3
    assert candidates(perms, entire) == dict.fromkeys(range(SLOTS), 6)


def test_tails_and_dictionary_size():
    q = 160
    denominator = comb(q, 2)**3
    for m, t, count in [
        ((2, 2, 2), 6, 1),
        ((1, 2, 2), 5, 159),
        ((0, 2, 2), 4, 12720),
        ((1, 1, 2), 4, 25281),
        ((2, 2, 2), 5, 949),
        ((1, 3, 2), 5, 477),
        ((3, 2, 2), 6, 3),
        ((2, 2, 2), 4, 337726),
    ]:
        assert probability(m, t) == SLOTS * count / denominator
    assert probability((1, 1, 2), 4, 151) > .001
    assert probability((1, 1, 2), 4, 152) <= .001


def test_empty_spare_and_bad_ids():
    assert candidates(IDENTITY, (frozenset(),) * 3) == {}
    assert candidates(IDENTITY, (frozenset({79, 159}),) * 3) == {}
    for bad in (-1, SLOTS, True, 9.5):
        with pytest.raises(ValueError):
            encode(IDENTITY, bad)
    for bad in (-1, 160, False, 8.5):
        with pytest.raises(ValueError):
            candidates(IDENTITY, (frozenset({bad}),) * 3)
    with pytest.raises(ValueError):
        candidates(IDENTITY, (frozenset(),) * 2)
    for rows in (IDENTITY[:2], ((0,) * 160,) * 3, ((0,),) * 3):
        with pytest.raises(ValueError):
            encode(rows, 1)
