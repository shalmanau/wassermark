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
    for raw in [bytes(4), bytes([255]) * 4, bytes.fromhex('000012ff'),
                *[rng.randbytes(4) for _ in range(3000)]]:
        for message in (raw.hex(), raw.hex().upper(), raw.hex()[:3].upper() + raw.hex()[3:]):
            value, width = literal(message)
            assert width <= 51 and width == required(message)
            assert extract(value | (rng.getrandbits(145) << width)) == message
            assert bytes.fromhex(extract(value)) == raw
            if message == message.lower():
                assert width == 45


@pytest.mark.parametrize('message', ['test', 'ма', 'Aле', 'QJ$!', '3й_', '🌞', '💙',
                                     'abЖ', 'пЯ', 'Яf!', '€!', '0000', 'test test', 'у'])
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
    for raw in [b'\xff'*4, bytes(4), b'test', 'да'.encode()]:
        assert extract((int.from_bytes(raw, 'big') << _TEXT[1]) | _TEXT[0]) is None
    assert extract(_UPPER[0]) is None
    assert extract(_MIXED[0] | (22**8 << _MIXED[1])) is None
