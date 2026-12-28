from math import comb

import pytest

from wassermark.syndrome_words import SyndromeWords, WIDTHS
from wassermark.word_payload import Pair, _indices
from wassermark.wordcode import words


def letters(n):
    return "".join(chr(97+n//m%26) for m in (1, 26, 676))


@pytest.mark.parametrize("profile", WIDTHS)
def test_sizes_and_decoding(profile):
    mode, alpha = profile
    codec = SyndromeWords(bytes(range(38)), protection=mode, alpha=alpha)
    assert codec.false_alarm <= alpha
    volume = sum(comb(63, k) for k in range(codec.t+1))
    assert len(codec.code.repair) == volume
    assert codec.false_alarm == volume * (257 / 2**codec.short + 65536 / 2**codec.long)
    for bits, val in [(0,None), (8,0), (8,255), (16,0), (16,65535)]:
        target, width = codec.center(val, bits)
        for mask in [0, 1, 2**63-1 ^ (2**(63-codec.t)-1), 0x81]:
            x = target | (((1<<codec.long)-(1<<width)))
            for j in _indices(mask):
                x ^= codec.colors[j]
            result = codec.read_vector(x)
            assert result.detected
            assert (result.bits, result.value, result.distance) == (bits, val, mask.bit_count())


@pytest.mark.parametrize("mode", ["one", "two"])
def test_word_channel(mode):
    # Artificial words test the mechanics, not the quality of editor choices.
    codec = SyndromeWords(b"e"*38, protection=mode)
    parts = [Pair("a"+letters(i), "b"+letters(i)) for i in range(240)]
    prepared = codec.prepare(parts)
    assert prepared.rank(16) == codec.long
    for bits, val in [(0,None), (8,0), (8,255), (16,0), (16,65535)]:
        marked = prepared.encode(val, bits=bits)
        text = words(marked.text)
        for i in range(0,len(text),31):
            edit = text.copy()
            k = codec.t//2
            for alt in (["тест", "другая"][:k], [], edit[i:i+k]+["sample"]*k):
                cur = edit[:i]+alt+edit[i+k:]
                result = codec.decode(" ; ".join(reversed(cur)).upper())
                assert result.detected and (result.bits, result.value) == (bits,val)


def test_one_color_per_word_and_neutral():
    codec = SyndromeWords(b"t"*38)
    assert len(set(codec.colors)) == 63 and 0 not in codec.colors
    assert {codec.vector(letters(j)) for j in range(4096)} == set(codec.colors) | {0}
    assert codec.vector("Ночь ночь") == 0
    assert codec.vector("w1") == codec.vector("W92")
    assert not codec.decode("very short").detected
    p = codec.prepare([Pair("one","two"),Pair("a","b")])
    for val in (None,32,456):
        goal, width = codec.center(val)
        expected = any(codec.vector(p.render(i)) % (1<<width) == goal for i in range(4))
        assert (p.solve(val) is not None) == expected
        assert p.encode(val) is None


def test_reject_invalid():
    with pytest.raises(ValueError):
        SyndromeWords(b"t"*37)
    with pytest.raises(ValueError):
        SyndromeWords(b"t"*38, alpha=.1)
    with pytest.raises(ValueError):
        SyndromeWords(b"t"*38, protection="guard")
    c = SyndromeWords(b"t"*38)
    for value, bits in [(None, 8), (256, 8), (65536, 16), (-1, 8), (2,1)]:
        with pytest.raises(ValueError):
            c.center(value, bits)
    for x in (-1, 1<<c.long):
        with pytest.raises(ValueError):
            c.read_vector(x)
    for label in (514, 131073):
        assert not c.read_vector(c._offset ^ (label<<c.header)).detected
    missing = next(j for j in range(1<<c.header) if j not in c.code.repair)
    assert not c.read_vector(c._offset ^ missing).detected
