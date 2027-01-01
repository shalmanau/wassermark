from random import Random
from itertools import combinations
import pytest

from wassermark.meaning_select import Choice
from wassermark.meaning_certificate import certify


def test_exact_small_proof_with_dependent_checks():
    choices = [Choice(0, 1, 3, 1), Choice(1, 2, 7, 1), Choice(2, 3, 8, 2)]
    w = certify(choices, 3, 2, 12)
    assert w.bits == 2
    for v in range(4):
        word = 3
        for i in w.choose(v):
            word ^= choices[i].delta
        assert word == v << 2
    assert certify(choices, 2, 2, 12) is None
    assert certify(choices, 2, 2, 12, tag=1).bits == 2
    with pytest.raises(ValueError):
        w.choose(4)
    with pytest.raises(ValueError):
        certify(choices, 0, 2, 4, tag=4)


def test_all_certified_words_have_a_compatible_witness():
    rng = Random(19607)
    for _ in range(160):
        choices = []
        for i in range(13):
            start = rng.randrange(24)
            choices.append(
                Choice(
                    start, start + rng.randrange(1, 5), rng.randrange(256), rng.random()
                )
            )
        origin = rng.randrange(256)
        c = rng.randrange(1, 5)
        tag = rng.randrange(1 << c)
        w = certify(choices, origin, c, 8 - c, tag=tag)
        if not w:
            continue
        for bits in range(w.bits + 1):
            for m in range(1 << bits):
                idx = w.choose(m, bits)
                word = origin
                for i in idx:
                    word ^= choices[i].delta
                assert word % (1 << (c + bits)) == tag | (m << c)
                for i, j in combinations(idx, 2):
                    a, b = choices[i], choices[j]
                    assert a.end <= b.start or b.end <= a.start
