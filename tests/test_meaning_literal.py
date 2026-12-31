from random import Random
import pytest

from wassermark.meaning_literal import extract, literal, required, _HEX, _MIXED, _UPPER, _TEXT
from wassermark.meaning_text import width_for, valid_message


def test_disjoint_low_bits():
    headers = [_HEX, _MIXED, _UPPER, _TEXT]
    assert len({tag & 127 for tag, _ in headers} | {0, 1}) == len(headers) + 2
    assert all(0 <= tag < (1 << n) for tag, n in headers)


def test_raw_data_uses_all_four_bytes():
    rng = Random(765)
    for raw in [
        bytes(4),
        bytes([255]) * 4,
        bytes.fromhex("000012ff"),
        *[rng.randbytes(4) for _ in range(3000)],
    ]:
        for message in (raw.hex(), raw.hex().upper(), raw.hex()[:3].upper() + raw.hex()[3:]):
            value, width = literal(message)
            assert width <= 51 and width == required(message)
            assert extract(value | (rng.getrandbits(145) << width)) == message
            assert bytes.fromhex(extract(value)) == raw
            if message == message.lower():
                assert width == 45


@pytest.mark.parametrize(
    "message",
    [
        "test",
        "ма",
        "Aле",
        "QJ$!",
        "3й_",
        "🌞",
        "💙",
        "abЖ",
        "пЯ",
        "Яf!",
        "€!",
        "0000",
        "test test",
        "у",
    ],
)
def test_exact_case_and_shorter_general_frame(message):
    form = literal(message)
    if len(message.encode()) != 4 or width_for(message) <= 42:
        assert form is None and required(message) == width_for(message)
    else:
        assert form[1] == required(message) == 42
        assert extract(form[0]) == message


def test_bad_tags_and_noncanonical_text():
    assert extract(0) is None
    assert extract(1) is None
    for raw in [b"\xff" * 4, bytes(4), b"test", "да".encode()]:
        assert extract((int.from_bytes(raw, "big") << _TEXT[1]) | _TEXT[0]) is None
    assert extract(_UPPER[0]) is None
    assert extract(_MIXED[0] | (22**8 << _MIXED[1])) is None


@pytest.mark.parametrize("message", ["00000000", "ABCDEF01", "Cafe05eC", "dQ4!"])
def test_protected_literal_single_group_repair_and_disjoint_check(message):
    from wassermark.meaning_text import _Profile, _pieces, SEED, MASK
    from wassermark.meaning_literal import protected_extract, protected_frame

    for n in (11, 17, 32, 63, 64, 65, 82, 129):
        profile = _Profile(_pieces("Проверяем пример. " * n), True, SEED)
        value, width = protected_frame(profile, literal(message))
        assert width == literal(message)[1] + (n * MASK).bit_length()
        assert 0 < (value & ((1 << profile.check) - 1))
        profile.value = lambda: value
        assert profile.read() is None
        assert protected_extract(profile) == (message, False)
        for i in range(n):
            for d in (1, 7, 42, MASK):
                difference = profile._symbol(i, d)
                profile.value = lambda: value ^ difference
                assert profile.read() is None
                assert protected_extract(profile) == (message, True)


def test_quote_scope_after_broken_closing_quote():
    from wassermark.meaning_mentions import _protected

    for content in (
        'Здесь заканчивается речь".',
        "«Настоящая\nцитата».",
        '«Настоящая "вложенная" цитата».',
    ):
        text = content + "\n\nНовая глава. Вот следующий абзац."
        mask, _ = _protected(text)
        assert all(mask[: len(content) - 1])
        assert not any(mask[len(content) :])
    mask, _ = _protected("Реальная «незакрытая\nцитата.")
    assert all(mask[10:])


def test_free_bits_never_cut_off_payload():
    from wassermark.meaning_literal import flexible_read, squeeze, local_required

    rng = Random(166)
    for k in (0, 1, 2**32 - 1, *[rng.getrandbits(32) for i in range(500)]):
        msg = f"{k:08x}"
        assert local_required(msg) == 43
        a, _ = literal(msg)
        for sk in (False, True):
            forms = [(a ^ (reserved << 11)) << int(sk) for reserved in range(4)]
            for f in forms:
                assert (
                    flexible_read(f | (rng.getrandbits(32) << (45 + int(sk))), skeleton=sk) == msg
                )
                assert flexible_read(f ^ 1, skeleton=sk) is None
            assert len({squeeze(f, skeleton=sk) for f in forms}) == 1
    for msg in ("DA012345", "ABCd0123", "test", "да", "000000000"):
        assert local_required(msg) == required(msg)
