from itertools import product
from random import Random
import string

import pytest

from wassermark import meaning_frame as frame
from wassermark.meaning_frame import MAX_BYTES, MAX_WIDTH, serialize, deserialize


RU = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
LOWER = string.ascii_lowercase + RU
LETTERS = LOWER + LOWER.upper()
ALNUM = LETTERS + string.digits


def _width(text):
    if not text:
        return 10
    if len(text) == 1:
        return 6 if text.isdigit() else 8 if text.islower() else 9
    if text.isdigit():
        return 12
    if text.isalpha() and text[0].isascii() == text[1].isascii():
        return 14 if text.islower() else 15
    return 16


def test_all_letters_digits_and_pairs_are_prefix_free_and_have_expected_lengths():
    strings = [""] + list(ALNUM) + ["".join(s) for s in product(ALNUM, repeat=2)]
    assert len(ALNUM) == len(set(ALNUM)) == 128
    seen = set()
    for text in strings:
        value, width = serialize(text)
        assert _width(text) == width
        assert deserialize(value, width) == text
        assert deserialize(value & ((1 << (width - 1)) - 1), width - 1) is None
        assert deserialize(value | (0xDA7A << width), width + 16) == text
        for word in range(value, 1 << 16, 1 << width):
            assert word not in seen
            seen.add(word)
    assert len(seen) == 61_434


def test_complete_prefix_table_is_disjoint_and_has_reserved_holes():
    stop = 0
    for start, spec in frame._RECORDS:
        step = 1 << (frame._DEPTH - spec.width)
        assert start % step == 0 and start >= stop
        stop = start + step * spec.count
    assert (1 << frame._DEPTH) - stop == 6 << (frame._DEPTH - 16)
    assert deserialize(65535, 16) is None


def test_scalar_rank_matches_utf8_order_and_counts():
    assert frame._COUNTS[:3] == (1, 128, 18304)
    for i in range(128):
        assert frame._utf8_rank(chr(i), 1) == i
        assert frame._utf8_unrank(i, 1) == chr(i)
    for i in range(18304):
        text = (chr(i // 128) + chr(i % 128) if i < 128 * 128
                else chr(128 + i - 128 * 128))
        assert frame._utf8_rank(text, 2) == i
        assert frame._utf8_unrank(i, 2) == text
    rng = Random(9214)
    for size in range(1, MAX_BYTES + 1):
        count = frame._COUNTS[size]
        for j in (0, count - 1, count // 2, rng.randrange(count)):
            text = frame._utf8_unrank(j, size)
            assert len(text.encode()) == size
            assert frame._utf8_rank(text, size) == j
            assert deserialize(*serialize(text)) == text


@pytest.mark.parametrize("text,expected", [
    ("", (265, 10)), ("7", (52, 6)), ("a", (28, 8)), ("я", (142, 8)),
    ("Ё", (9, 9)), ("Я", (497, 9)), ("аа", (2437, 14)), ("aа", (18823, 16)),
    ("123", (99072, 17)), ("тест", (479763472, 30)),
    ("Привет", (2091171029200, 44)), ("В мире!", (35231775885477840, 55)),
    ("0000123456789ABC", (1096380010815630254512, 72)),
])
def test_stable_code_vectors(text, expected):
    assert serialize(text) == expected
    assert deserialize(*expected) == text


def test_arbitrary_unicode_is_exact_including_all_boundary_scalars():
    boundaries = (0, 1, 0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xe000, 0xffff, 0x10000, 0x10ffff)
    texts = [
        "\0\0A\0", "\n\r\t ", "\u00e9", "e\u0301", "Ж\u0301", "Ёж", "Е\u0308ж",
        "😀👨\u200d👩\u200d👧\u200d👦🍎", "中文文本\nข\u0e49อความ",
        "A B\u00a0C\u2009D", "Й\u200bё", "Заглавные и English! 0101", "0" * 96,
    ] + [chr(c) * (96 // len(chr(c).encode())) for c in boundaries]
    assert serialize(texts[2]) != serialize(texts[3])
    for text in texts:
        word, width = serialize(text)
        assert width <= MAX_WIDTH
        assert deserialize(word, width) == text
        assert deserialize(word | (1 << (width + 900)), width + 901) == text
        for take in (0, 1, 4, width // 2, width - 1):
            assert deserialize(word & ((1 << take) - 1), take) is None
    assert serialize("\U0010ffff" * 24)[1] == MAX_WIDTH == 712
    assert serialize("0123456789abcdef")[1] == 72
    assert serialize("0123456789ABCDEF")[1] == 72
    assert serialize("0123456789ABCdef")[1] == 81
    assert serialize("0000000000000000")[1] < 72


def test_noncanonical_representations_and_reserved_scalars_are_rejected():
    # The universal branch also enumerates strings with a shorter code.
    for text in ("a", "123", "Я", "привет", "A mixed-case ID"):
        n = len(text.encode())
        start, spec = frame._BY_BYTES[n]
        longer = frame._pack(start, spec, frame._utf8_rank(text, n))
        assert longer != serialize(text)
        assert deserialize(*longer) is None
    start, spec = next((p, a) for p, a in frame._RECORDS if a.kind == "scalar")
    assert deserialize(*frame._pack(start, spec, 0xD800)) is None
    # Some alphabet classes contain strings over the byte limit.
    start, spec = next((p, a) for p, a in frame._BY_CHARS[49]
                       if a.kind == "letters" and "я" in a.first and "я" in a.tail)
    word = frame._pack(start, spec, spec.rank("я" * 49))
    assert deserialize(*word) is None


def test_random_accepted_bits_are_exact_canonical_prefixes():
    rng = Random(92012)
    for _ in range(2000):
        width = rng.randrange(1025)
        value = rng.getrandbits(width)
        text = deserialize(value, width)
        if text is not None:
            v, w = serialize(text)
            assert w <= width and v == value & ((1 << w) - 1)


def test_invalid_arguments_and_limits():
    with pytest.raises(TypeError):
        serialize(b"a")
    for s in ("\ud800", "\udfff", "a" * 97, "ё" * 49, "😃" * 25, "я" * 48 + " "):
        with pytest.raises(ValueError):
            serialize(s)
    for value, width in ((-1, 2), (1, -2), (1, 0), (0., 1), (2, 1), (0, True)):
        with pytest.raises(ValueError):
            deserialize(value, width)
    assert deserialize(0, 0) is None
