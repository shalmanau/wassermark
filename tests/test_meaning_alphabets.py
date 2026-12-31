from random import Random

import pytest

from wassermark import meaning_alphabets as codes
from wassermark import meaning_junction as junction
from wassermark import meaning_literal as legacy
from wassermark import meaning_short as short
from wassermark import meaning_text as text


def _old_width(message):
    form = legacy.literal(message)
    return form[1] if form else text.width_for(message) + 2


@pytest.mark.parametrize(
    "message, expected",
    [
        ("test", (583128503, 34)),
        ("TEST", (63580812727, 36)),
        ("Test", (60712236471, 36)),
        ("sos", (1702204855, 32)),
        ("SOS", (3545732535, 33)),
        ("Sos", (4172305847, 33)),
        ("да", (8656311, 26)),
        ("ждё", (5884106167, 34)),
        ("Ёжё", (19853227447, 35)),
        ("МИР", (13077829047, 35)),
        ("рука", (392673932727, 39)),
        ("Рука", (508016899511, 40)),
        ("РУКА", (788655158711, 40)),
        ("0078", (940348855, 31)),
        ("hi!", (284596942263, 39)),
        ("AaБ", (165763610039, 41)),
        ("a1A2", (1377847276983, 41)),
        ("dQ4!", (1039960176055, 41)),
        (" a b", (1946447426999, 41)),
        ("🚀", (320050615, 32)),
        ("𐐀", (289515681207, 40)),
    ],
)
def test_stable_vectors_and_exact_recovery(message, expected):
    value, width = expected
    assert codes.frame(message) == expected
    assert width < _old_width(message)
    assert codes.parse(value) == message
    assert codes.parse(value | (0x123456789ABCDEF << width)) == message
    for bit in range(codes.CHECK):
        assert codes.parse(value ^ (1 << bit)) is None


def test_tag_is_free_on_both_carriers(monkeypatch):
    assert 0 < codes.TAG < (1 << codes.CHECK)
    assert codes.CHECK == 13
    for tag, size in (
        (0, text.CHECK),
        (short.MODE, short.CHECK),
        legacy._HEX,
        legacy._UPPER,
        legacy._MIXED,
        legacy._TEXT,
        (legacy._HEX[0], legacy._HEX[1] - 1),
        (junction.TAG, junction.CHECK),
        (0, 1),  # Every inherited skeleton code on J starts with a clear bit.
    ):
        assert (tag ^ codes.TAG) & ((1 << min(size, codes.CHECK)) - 1)

    parts = text._pieces("Проверяем проекции. " * 300)
    plain = text._Profile(parts, False, text.SEED)
    other = junction.Junction(parts)
    for message in ("аа", "000", "Test", "dQ4!", "🌱"):
        raw, width = codes.frame(message)
        value = raw | ((1 << text.WIDTH) - (1 << width))
        monkeypatch.setattr(plain, "value", lambda: value)
        monkeypatch.setattr(other, "value", lambda: value)
        assert plain.read() is None
        assert short.short_value(value) is None
        assert legacy.extract(value) is None
        assert legacy.flexible_read(value) is None
        assert junction.parse(value) is None
        assert other.read() is None


def test_all_decimal_codes_keep_zeroes_and_are_prefix_free():
    seen = set()
    for digits, width in ((3, 29), (4, 31)):
        for i in range(10**digits):
            message = str(i).zfill(digits)
            value, actual = codes.frame(message)
            assert actual == width
            assert value < 1 << width
            assert codes.parse(value) == message
            for extended in range(value, 1 << 31, 1 << width):
                assert extended not in seen
                seen.add(extended)
    assert len(seen) == 14000


def test_all_class_intervals_are_disjoint_and_leave_reserved_space():
    rng = Random(182)
    end = 0
    for start, spec in codes._RECORDS:
        step = 1 << (41 - spec.width)
        assert start == end and start % step == 0
        assert len(set(spec.first)) == len(spec.first)
        assert len(set(spec.tail)) == len(spec.tail)
        end = start + step * spec.count
        for rank in [0, 1, spec.count - 1, *(rng.randrange(spec.count) for _ in range(100))]:
            value, width = codes._pack(start, spec, rank)
            assert value < 1 << width
            bits = f"{value:0{width}b}"[::-1][codes.CHECK:]
            assert int(bits, 2) * step == start + rank * step
            candidate = spec.unrank(rank)
            if candidate is not None:
                assert spec.rank(candidate) == rank
            decoded = codes.parse(value | (rng.getrandbits(1024) << width))
            if candidate is None or codes.frame(candidate) != (value, width):
                assert decoded is None
            else:
                assert decoded == candidate
                assert width < _old_width(candidate)
    assert end == 267823590 < 1 << 28
    for unused in (end, end + 1, (1 << 28) - 1):
        word = int(f"{unused:028b}"[::-1], 2)
        assert codes.parse((word << codes.CHECK) | codes.TAG) is None


@pytest.mark.parametrize("message", ["000", "test", "Ёжё", "🚀"])
def test_wider_alias_is_rejected(message):
    encodings = []
    for start, spec in codes._RECORDS:
        if len(message) == spec.size and (rank := spec.rank(message)) is not None:
            encodings.append(codes._pack(start, spec, rank))
    assert len(encodings) >= 2
    assert codes.frame(message) == encodings[0]
    for value, width in encodings[1:]:
        assert codes.parse(value | (1 << width)) is None


def test_invalid_or_unprofitable_representations_are_rejected():
    for message in ("", " ", "    ", "a", "ab ", "A B", "Да", "ab\n", "\ud800", "abcde"):
        assert codes.frame(message) is None
    for message in ("00000000", "00012abc", "ABCDEF01", "Cafe05eC"):
        assert codes.frame(message) is None
        old, _ = legacy.literal(message)
        assert legacy.extract(old) == message
        assert codes.parse(old) is None
    for value in (0, 1, -1, None, "test"):
        assert codes.parse(value) is None
    for start, spec in codes._RECORDS:
        if spec.kind == "scalar":
            for rank in (0, 0xD800, 0xDFFF, 0x10FFFF, ord("a")):
                assert codes.parse(codes._pack(start, spec, rank)[0]) is None
