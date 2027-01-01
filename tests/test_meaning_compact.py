"""Prefix, resource and interoperability tests for the CC0 short-message codec."""
from hashlib import sha256
from importlib.resources import files
from itertools import product
import random

import pytest

from wassermark import meaning_compact as codec


def test_released_cc0_table():
    data = files('wassermark').joinpath('meaning_compact.json').read_bytes()
    assert len(data) < 3_000_000
    assert sha256(data).hexdigest() == '1fcb8f3596224a755620b7264ac8b6baf75192c02b3130e8de052ddd3f352577'


@pytest.mark.parametrize('message, code, width', [
    ('0', 0x1F, 11),
    ('00', 0xA45F, 16),
    ('001', 0xECDF, 19),
    ('да', 0x550, 12),
    ('Ё', 0x186964, 23),
    ('ё', 0x106964, 21),
    ('Код 007', 0xE27DC24A362, 44),
    ('ТеСт', 0x3237D184, 30),
    ('я здесь', 0x253AA, 18),
    ('Как дела?', 0x160DEE, 22),
    ('по-прежнему', 0x3B5DB2, 24),
    ('встретимся завтра', 0x2F9E42, 22),
    ('Я тебя люблю!', 0xAF7E991, 30),
])
def test_low_bit_vectors(message, code, width):
    assert codec.pack(message) == (code, width)
    for extra in (0, 1, (1 << 4097) - 1, 0xABC50F << 2048):
        assert codec.unpack(code | (extra << width)) == message


def verify(messages):
    rng = random.Random(197)
    intervals = []
    for value in messages:
        packet = codec.pack(value)
        if packet is None:
            continue
        v, b = packet
        assert 1 <= b <= 80 and 0 <= v < (1 << b)
        for extra in (rng.getrandbits(256), (1 << 80) - 1):
            assert codec.unpack(v | (extra << b)) == value
        left = codec._reverse(v, b) << (80 - b)
        intervals.append((left, left + (1 << (80 - b))))
    intervals.sort()
    assert all(prev[1] <= curr[0] for prev, curr in zip(intervals, intervals[1:]))
    return len(intervals)


def test_exhaustive_small_alphabet_prefixes():
    samples = (''.join(t) for n in range(1, 5) for t in product('аЁе01- ', repeat=n))
    assert verify(samples) > 400


def test_unseen_forms_and_malformed_inputs():
    assert verify(['Фырчуль', 'мёд', 'мед', 'привет, мир!', 'ЕлКа', '000 001']) == 6
    for message in (None, '', b'012', '\ud800', '\u200b', '●', '123\n', '0' * 24,
                    'я' * 49, 'А ' * 17, 'Английский text'):
        assert codec.pack(message) is None
    for value in (-1, 5.5, True, None, '12'):
        assert codec.unpack(value) is None


def test_arbitrary_input_canonicality():
    rng = random.Random(197)
    hits = 0
    for _ in range(2000):
        raw = rng.getrandbits(192)
        message = codec.unpack(raw)
        if message is not None:
            hits += 1
            v, b = codec.pack(message)
            assert v == raw & ((1 << b) - 1)
    assert 0 < hits < 2000


def test_integer_partition_and_maximum_dyadic_cell():
    # A finite interval may have fewer points than symbols. Empty branches
    # are skipped by the decoder and rejected by the encoder.
    weights = codec._cdf((1, 5, 23, 1, 1, 2))
    for n in range(1, 45):
        for x in range(n):
            reader = codec._Interval()
            reader.lo, reader.hi, reader.point = 10, 10 + n, 10 + x
            k = reader.symbol(weights)
            assert reader.lo <= 10 + x < reader.hi
            writer = codec._Interval()
            writer.lo, writer.hi = 10, 10 + n
            writer.symbol(weights, k)
            assert (reader.lo, reader.hi) == (writer.lo, writer.hi)
            v, b = writer.code()
            step = 1 << (80 - b)
            start = codec._reverse(v, b) * step
            assert writer.lo <= start < start + step <= writer.hi
            assert ((writer.lo + 2 * step - 1) // (2 * step) + 1) * (2 * step) > writer.hi
