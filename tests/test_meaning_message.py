"""Wire compatibility tests, including nonempty high bits from unrelated words."""

import itertools
from random import Random

from wassermark.meaning_message import pack, unpack


def test_text_and_fixed_ones():
    rng = Random(197085)
    for message in [
        "0",
        "00",
        "да",
        "test",
        "сos",
        "🙂",
        "я тебя люблю",
        "кот",
        "ok",
        "sos",
        "00ff00fe",
        "0000000000",
        "abcdeffedcba",
        "DEADBEEF",
        "0102030405060708",
        "Я здесь.",
        "два",
        "2",
        "нет",
        "привет",
        "Да",
        "Привет!",
        "да!",
        " 123",
        "a\nb",
    ]:
        number, bits = pack(message)
        assert 0 <= number < 1 << bits
        for high in (0, 1, (1 << 128) - 1, rng.getrandbits(256)):
            assert unpack(number | high << bits) == message


def test_full_byte_ranges_and_prefixes():
    rng = Random(197)
    known = {}
    for n in range(1, 11):
        for i in range(128):
            message = rng.randbytes(n).hex()
            v, b = pack(message)
            assert b <= n * 8 + 9
            assert unpack(v | rng.getrandbits(256) << b) == message
            if n == 4:
                assert b <= 33
            if n == 5:
                assert b <= 45
            assert known.setdefault((v, b), message) == message
    for v, b in known:
        assert all((v & ((1 << k) - 1), k) not in known for k in range(b))


def test_short_messages_and_rejection():
    assert pack("") is None
    assert pack("\t") is None
    assert pack("a" * 98) is None
    for size in (1, 2, 3):
        for chars in itertools.product("яёВA03", repeat=size):
            msg = "".join(chars)
            number, bits = pack(msg)
            assert unpack(number | (1 << bits)) == msg
    for value in (None, False, -1, "bad"):
        assert unpack(value) is None
