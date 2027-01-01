"""Small exact checks for local addressing and one-bucket pair decoding."""

from itertools import combinations, product
from random import Random

import pytest

from . import codec
from .channel import wire_width
from .codec import Book, CAPITAL, NUMBER, SEPARATORS
from .joint import Joint, fields, independent_model, original_options, unique_pair


TEXT = "Новая Река видна с холма. В июле 007 человек нашли 17 лодок. Лето и зима."


def test_lossless_and_prefixes():
    book = Book(TEXT)
    messages = [
        "Новая Река", "Река", "007", "17", "Лето", "лодок", "с холма",
        "В июле 007 человек", "лодок. Лето", "привет", "01", "0000",
    ]
    messages += ["Новая Река" + sep + "007" for sep in SEPARATORS]
    rng = Random(202)
    for rank in (False, True):
        table = []
        for message in messages:
            packet = book.pack(message, rank=rank)
            assert packet and packet.value.bit_length() <= packet.width
            table.append(packet)
            for high in (0, 1, rng.getrandbits(256), (1 << 256) - 1):
                raw = packet.value | high << packet.width
                assert Book(TEXT).unpack(raw, rank=rank) == message
                method = "rank" if rank else "hybrid"
                assert wire_width(raw, message, method) == packet.width
        for a, b in combinations(table, 2):
            assert (a.value ^ b.value) % (1 << min(a.width, b.width))


def test_changed_dictionary_and_disappearing_target(monkeypatch):
    # Every word lands in the same slot. A unique owner survives additions
    # only if they belong to a different dictionary.
    monkeypatch.setattr(codec, "labels", lambda _: 0)
    old = Book("007 река")
    packet = old.pointer("007")
    assert packet
    assert Book("007 лес").unpack(packet.value) == "007"
    assert Book("007 123 лес").unpack(packet.value) is None
    assert Book("лес").unpack(packet.value) is None
    assert Book("123 лес").unpack(packet.value) == "123"
    assert Book("007 123").pointer("007") is None


def test_rejection_and_multiple_possible_messages():
    for value in (None, -1, True, 2.3):
        assert Book(TEXT).unpack(value) is None
        assert Joint(Book(TEXT)).unpack(value) is None
    for message in ("", " ", "а" * 50):
        assert codec.pack(TEXT, message) is None
        assert Joint(Book(TEXT)).options(message) == []
    a, b = [Book(TEXT).pointer(w) for w in ("007", "17")]
    assert a and b and a.value != b.value
    assert codec.unpack(TEXT, a.value) == "007"
    assert codec.unpack(TEXT, b.value) == "17"


def test_joint_aliases_and_types():
    book = Book(TEXT)
    joint = Joint(book)
    pairs = [("Новая Река", "007"), ("007", "Новая Река"), ("В", "Река")]
    rng = Random(202)
    for x, y in pairs:
        for i, sep in enumerate(SEPARATORS):
            txt = x + sep + y
            values = joint.options(txt)
            assert values
            for packet in values:
                raw = packet.value | (rng.getrandbits(256) << packet.width)
                assert Joint(Book(TEXT)).unpack(raw) == txt
                if packet.value & 3 == 3:
                    assert fields(raw)[0] == i
            for packet in original_options(book, txt):
                assert book.unpack(packet.value) == txt
    one = next(joint.pair_codes(CAPITAL, "Новая Река", NUMBER, "007", 2))
    assert one.width in (21, 22, 23, 27)
    assert Joint(Book("007 вчера. Новая Река.")).unpack(one.value) == "Новая Река / 007"


def test_ambiguous_pairs_are_erased():
    assert unique_pair({1: "a"}, {0: "b"}, 1) == ("a", "b")
    assert unique_pair({1: None}, {0: "b"}, 1) is None
    assert unique_pair({1: "a"}, {0: None}, 1) is None
    assert unique_pair({1: "a", 3: "c"}, {0: "b", 2: "d"}, 1) is None


@pytest.mark.parametrize("m,n,cells", [(1, 1, 1), (2, 2, 2), (2, 3, 4), (3, 3, 4)])
def test_random_partition_formula_by_complete_enumeration(m, n, cells):
    def owners(values):
        rows = {}
        for j, v in enumerate(values):
            rows[v] = None if v in rows else j
        return rows

    successes = 0
    for word in product(range(cells), repeat=m + n):
        a, b = word[:m], word[m:]
        slot = a[0] ^ b[0]
        exact = [(i, j) for i in range(m) for j in range(n) if (a[i] ^ b[j]) == slot]
        got = unique_pair(owners(a), owners(b), slot)
        assert got == ((0, 0) if len(exact) == 1 else None)
        successes += got is not None
    assert independent_model(m, n, cells) == pytest.approx(successes / cells ** (m + n))
