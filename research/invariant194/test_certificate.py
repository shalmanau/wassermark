"""Compare certified counts against exhaustive deletion sets in tiny texts."""

from itertools import combinations
from math import comb

import pytest

from research.invariant194.certificate import _stays, compact, orbit, spread
from wassermark.meaning_invariant import Invariant
from wassermark.meaning_junction import Junction
from wassermark.meaning_orbit import Channel
from wassermark.meaning_spread import LinkProfile, read_fixed
from wassermark.meaning_text import _pieces


def _remove(text, positions):
    p = _pieces(text)
    for j in sorted(positions, reverse=True):
        text = text[: p.starts[j]] + text[p.ends[j] :]
    return text


def _check(text, cert, read):
    n = len(_pieces(text).tokens)
    source = read(text)
    assert source is not None
    for count, guarantee in enumerate(cert.counts):
        ok = sum(read(_remove(text, idx)) == source for idx in combinations(range(n), count))
        assert cert.total[count] == comb(n, count)
        assert 0 <= guarantee <= ok
        if count <= 1:
            assert guarantee == ok


@pytest.mark.parametrize("model", [Invariant, Junction])
def test_multigroup_and_singleton_reindexing(model):
    text = "Одно. Сначала лежали луна осина сад розы. Вновь."
    cert = compact(text, 8, 44, model)

    def decode(s):
        p = _pieces(s)
        return model(p).value() & ((1 << 44) - 1) if p.n else None

    _check(text, cert, decode)


@pytest.mark.parametrize("sync", [False, True])
def test_spread_correction_and_group_loss(sync):
    text = "89. Было 11 слов. Он снова был рад."
    cert = spread(text, 8, 4, guard=0, b=2, sync=sync)

    def decode(s):
        found = read_fixed(s, 4, 0, 2, sync=sync)
        return found.data if found else None

    _check(text, cert, decode)
    assert cert.corrected[1] > 0


def test_orbit_complete_loss_of_one_group():
    text = "1927. 1169 значений. еще 839 слов в статье."
    cert = orbit(text, 8, 4, guard=0)

    def decode(s):
        found = Channel(4, 0).read(s)
        return found[0] if found else None

    _check(text, cert, decode)
    assert cert.fractions[1] == 1
    assert cert.disappeared[1] == 1


def test_exact_small_group_distribution():
    text = "Сначала было три лодки и один автомобиль"
    p = _pieces(text)
    for bits in (2, 3, 5, 7):
        profile = LinkProfile(p, bits)
        size = len(p.tokens)
        actual = _stays(p.tokens, lambda a, b: profile._links(a, (), b), bits, size, exact=True)
        reference = tuple(profile.symbols())
        expected = [
            sum(
                tuple(LinkProfile(_pieces(_remove(text, ids)), bits).symbols()) == reference
                for ids in combinations(range(size), k)
            )
            for k in range(size)
        ]
        assert actual == tuple(expected + [0])
