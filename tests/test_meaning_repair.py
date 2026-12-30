"""S95 algebra. Synthetic edits here exercise only the channel."""
from fractions import Fraction
from random import Random
from string import ascii_lowercase

import pytest

from wassermark import meaning_text as old
from wassermark.meaning_repair import (
    Decoded, LEVELS, _Sketch, decode, encode, guards,
)


def lattice():
    rng = Random(501)
    text = 'Лодка на реке. Лодка на реке.'
    edits = []
    for _ in range(20):
        w = [''.join(rng.choices(ascii_lowercase, k=7)) for _ in range(7)]
        base = len(text)+1
        text += ' ' + ' '.join(w[:5]) + '.'
        edits += [old.Edit(base, base+7, w[5]), old.Edit(base+16, base+23, w[6])]
    return text, edits


def test_joint_budget_exact():
    assert guards(20) == (13, 15, 17, 18)
    for n in (1, 2, 4, 5, 15, 16, 20, 32, 33, 99, 123, 4096, 30000):
        a = Fraction(1+old.MASK*n, 1 << old.check_width(n, True))
        b = Fraction(1, 1 << old.CHECK)
        c = sum(Fraction(mass, 1 << g) for mass, g in zip((1, 1, 2, 4), guards(n)))
        assert a+b+c <= Fraction(1, 1000)
    with pytest.raises(ValueError):
        guards(0)


@pytest.mark.parametrize('kind', ['min1', 'min2', 'set'])
def test_symmetric_features_and_doubled_words(kind):
    readings = [
        'Вертолёт над крышей. Last crossing.',
        'Вертолеет нда крышей крышей! Last corssing.',
        'Вертолет над над крышей. LAST CRROSSING.',
    ]
    assert len({_Sketch(old._pieces(t), kind=kind).value() for t in readings}) == 1
    assert len({_Sketch(old._pieces(t), kind='raw').value() for t in readings}) == 3


def test_compatible_sentence_boundaries_and_variable_spans():
    text = 'First sentence. Second line here.'
    edits = (old.Edit(6, 14, 'complete sentence'), old.Edit(16, 22, 'Another'))
    p = old._pieces(text)
    sketch = _Sketch(p)
    a, b = [sketch.delta(edit) for edit in edits]
    assert a[1] == b[0]
    assert sketch.value() ^ a[2] ^ b[2] == _Sketch(old._pieces(old.apply(text, edits))).value()
    assert sketch.delta(old.Edit(6, 22, 'changed')) is None
    assert sketch.delta(old.Edit(6, 14, 'changed.')) is None


@pytest.mark.parametrize('original, damaged', [
    ('Лодка на реке. Лодка на реке.', 'Лодка на реке. Лодка реке.'),
    ('Вокзал далеко. Вокзал далеко.', 'Вокзал далеко. Вокзал очень далеко.'),
    ('Здесь стоят старые дома. Здесь стоят старые дома.',
     'Здесь стоят старые дома. Здесь стоят новые дома.'),
    ('They painted buildings near the river. They painted buildings near the forest.',
     'They painted buildings near the river. They painted bildings near the forest.'),
])
def test_limited_local_reconstruction(original, damaged):
    a = _Sketch(old._pieces(original), kind='raw')
    b = _Sketch(old._pieces(damaged), kind='raw')
    diff = a.value() ^ b.value()
    assert diff and diff in tuple(b.corrections())


def test_ranked_suffixes_follow_variable_frame():
    for message in ('5', 'h', 'Я', 'hu', '📚' * 24):
        v, size = old.serialize(message)
        profile = _Sketch(old._pieces('Test. ' * 20))
        frame = v << profile.check
        for rank in range(8):
            bits = profile.guards[rank.bit_length()]
            assert profile._message(frame ^ 1, rank) is None
            assert profile._message(frame | (1 << (size+bits)), rank).message == message
            if rank:
                assert profile._message(frame | (1 << (size+bits-1)), rank) is None


@pytest.mark.parametrize('level', LEVELS)
def test_independent_writer_and_reader(level):
    text, edits = lattice()
    sent = encode(text, 'Ж', edits, level=level)
    assert sent is not None and sent.level == level
    assert sent.width == 9 + guards(22)[LEVELS.index(level)]
    assert old.apply(text, sent.edits) == sent.text
    assert decode(sent.text) == Decoded('Ж', 'sketch')
    assert decode(sent.text.replace('Лодка', 'Лдока', 1)) == Decoded('Ж', 'sketch')
    if level:
        broken = sent.text.replace('Лодка на реке', 'Лодка реке', 1)
        assert decode(broken) == Decoded('Ж', 'sketch', True, 1)


@pytest.mark.parametrize('safe', [True, False])
def test_legacy_precedence(safe):
    text, edits = lattice()
    sent = old.encode(text, '4', edits, protect=safe)
    assert sent
    assert decode(sent.text) == Decoded('4', 'sentence' if safe else 'exact')
    if safe:
        broken = sent.text.replace('Лодка на реке', 'Заменено целиком', 1)
        assert decode(broken).message == '4'


def test_ranked_ambiguity_fails_closed():
    profile = _Sketch(old._pieces('Text. ' * 20))
    profile.value = lambda: 1
    profile.corrections = lambda: (1 ^ (old.serialize(m)[0] << profile.check)
                                   for m in ['1', '2'])
    assert profile.read() is None


def test_no_source_or_output_shortcuts():
    assert decode('') is None
    assert encode('', 'x', []) is None
    assert encode('Too short.', 'x', []) is None
    assert encode('Text.', '\x00', []) is None
    assert encode('Text.', 'a'*97, []) is None
    with pytest.raises(ValueError):
        encode('Text.', 'x', [], level=2)
    with pytest.raises(ValueError):
        _Sketch(old._pieces('Text.'), kind='other')
