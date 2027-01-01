"""Small exact checks for the two communication primitives, independent of NLP."""

from itertools import product
from random import Random

import pytest

from wassermark.meaning_orbit import COLUMNS, Channel, _errors, correct, fold
from wassermark.meaning_spread import (
    Layer,
    LinkProfile,
    _POLY,
    candidates,
    mul,
    read_fixed,
)
from wassermark.meaning_text import Edit, _pieces, apply
from research.communication194 import mwriter, pprobe


def toy(n=77):
    prose = []
    edits = []
    for j in range(n):
        prefix = f"Раздел {j} "
        offset = sum(map(len, prose)) + len(prefix)
        prose.append(prefix + "сейчас доступен. ")
        edits.append(Edit(offset, offset + 6, "теперь", 0.5, "test"))
    return "".join(prose), edits


def test_all_colour_pairs_corrected():
    assert len(_errors()) == 8129
    for u, v in product(COLUMNS, repeat=2):
        word = Channel().frame(0x003FFF09)
        assert correct(word ^ u ^ v) == (word >> 14, u != v)
        assert Channel().decode(word ^ u ^ v) == (0x003FFF09, u != v)


def test_field_parameters():
    # Frobenius identity plus gcd(X^(2^k)-X, f)=1 for each k <= m//2.
    def rem(x, y):
        while x and x.bit_length() >= y.bit_length():
            x ^= y << (x.bit_length() - y.bit_length())
        return x

    for m, f in _POLY.items():
        x = 2
        for k in range(1, m + 1):
            x = mul(x, x, m)
            if k <= m // 2:
                a, b = f, x ^ 2
                while b:
                    a, b = b, rem(a, b)
                assert a == 1
        assert x == 2


@pytest.mark.parametrize(
    "n,b", [(13, 2), (14, 4), (32, 5), (63, 6), (64, 3), (65, 5), (97, 7), (258, 8)]
)
def test_spread_disjointness(n, b):
    layer = Layer(n, b)
    seen = set()
    for i in range(n):
        for d in range(1, 1 << b):
            v = layer.column(i, d)
            assert v ^ layer.column(i, 1) == layer.column(i, d ^ 1)
            assert v & ((1 << layer.r) - 1) not in seen
            seen.add(v & ((1 << layer.r) - 1))
    assert len(seen) == n * ((1 << b) - 1)


def test_resync_matches_every_possible_small_centre():
    for n in (1, 2, 3, 4):
        layer = Layer(n, 2)
        mask = (1 << layer.r) - 1
        for m in (n - 1, n + 1):
            for seq in product(range(4), repeat=m):
                if m < n:
                    possible = (
                        seq[:i] + (x,) + seq[i:] for i in range(n) for x in range(4)
                    )
                else:
                    possible = (seq[:i] + seq[i + 1 :] for i in range(n + 1))
                truth = {v for s in possible if not (v := layer.value(s)) & mask}
                assert set(layer.resynchronise(seq)) == truth


@pytest.mark.parametrize("payload", [0, 0x71B3, 0xFFFF])
def test_multiset_real_text(payload):
    t, edits = toy()
    ch = Channel(16, 6)
    result = mwriter.write(t, mwriter.alternatives(t, edits), ch, payload)
    assert result and result.text != t
    assert apply(t, result.edits) == result.text
    parts = result.text.strip().split(". ")
    parts[-1] = parts[-1].rstrip(".")
    Random(987).shuffle(parts)
    assert ch.read(". ".join(parts))[0] == payload
    for j in range(len(parts)):
        for cut, replace in (
            (1, []),
            (0, ["Тут два новых слова"]),
            (1, ["Полностью другая фраза"]),
        ):
            s = ". ".join(parts[:j] + replace + parts[j + cut :])
            assert ch.read(s)[0] == payload


def test_spread_prose_boundaries():
    t, edits = toy()
    result = pprobe.write(t, edits, 0x0000FE18, 32)
    assert result and result.text != t
    assert apply(t, result.edits) == result.text
    parts = result.text.strip().split(". ")
    for i in range(len(parts)):
        copy = parts.copy()
        copy[i] = "Иное предложение с другими словами"
        val = read_fixed(". ".join(copy), 32)
        assert val and val.data == 0xFE18
    assert read_fixed(result.text.upper(), 32).data == 0xFE18


def test_indel_candidates_cover_full_clean_positions():
    t, edits = toy()
    result = pprobe.write(t, edits, 65535, 16, guard=12)
    seq = tuple(LinkProfile(_pieces(result.text)).symbols())
    for i in range(len(seq)):
        for alt in (seq[:i] + seq[i + 1 :], seq[:i] + (5,) + seq[i:]):
            output = list(candidates(alt, 5, 12))
            assert any(r.data & 65535 == 65535 for r in output)


def test_empty_and_malformed_cases():
    assert read_fixed("", 32) is None
    assert Channel().read("...") is None
    for n, b in ((0, 3), (3, 1), (3, 9), (9000, 7)):
        with pytest.raises(ValueError):
            Layer(n, b)
    with pytest.raises(ValueError):
        Channel(80, 40)
    with pytest.raises(ValueError):
        Channel(4).frame(16)
    with pytest.raises(ValueError):
        read_fixed("a", 32, -1)
    assert fold([]) != 0
