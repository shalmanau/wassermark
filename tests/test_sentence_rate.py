import numpy as np
import pytest

from wassermark.sentence_rate import ALPHABETS, COUNTS, RateSentenceBytes, _word_index, _word_at
from wassermark.sentence_bytes import _bytes
from test_sentence_bytes import _parts, _perturb


def test_word_indices():
    assert COUNTS[-2:] == (1222980,217180147158)
    rng = np.random.default_rng(99881)
    for tag,(a,n) in ALPHABETS.items():
        edges = [0,COUNTS[tag]-1]
        for j in range(1,n):
            count = sum(len(a)**i for i in range(1,j+1))
            edges.extend((count-1,count))
        indices = edges + rng.integers(0,COUNTS[tag],size=2048).tolist()
        for i in indices:
            word = _word_at(i,tag)
            assert _word_index(word,tag)==i
        assert _word_at(0,tag)==a[0]
        assert _word_at(COUNTS[tag]-1,tag)==a[-1]*n
        with pytest.raises(ValueError):
            _word_at(COUNTS[tag],tag)


@pytest.mark.parametrize("value,bits,tag", [
    ("ёж",None,9), ("парк",None,9), ("Ёж",None,4), ("Ё",None,2),
    ("sky",None,10), ("a",None,10), ("research",None,10), ("EN",None,2),
    ("10",None,2), (b"\x00",None,1), (b"\x00\x01\x00",None,3),
    (0,32,4), (0,64,8), (2**64-1,64,8), (None,None,0),
    ("парк".encode(),None,8), ("😀😀",None,8), ("ёеёе",None,9),
])
def test_rate_payload(value,bits,tag):
    r = RateSentenceBytes(bytes(44))
    p = r.prepare(_parts(22,9))
    out = p.encode(value,bits=bits)
    assert out and out.rank == r.widths[tag]
    h = r.decode(out.text)
    assert h.family==tag and h.data==_bytes(value,bits)
    assert h.bits == 8*len(h.data)
    if tag in ALPHABETS:
        assert h.value is None and h.utf8 == value and h.max_information_bits < h.index_bits
    elif tag:
        assert h.value == int.from_bytes(h.data,"big")
    for pos in (0,5,21):
        u = list(r.symbols(out.text))
        u[pos] ^= 214
        assert r.read(u)==h


def test_unused_tags_denied_and_all_groups_available():
    r = RateSentenceBytes(bytes(44))
    assert 0 < r.false_alarm < .001
    for tag in range(11,16):
        assert r._label(tag << r.header,r.long) == -1
    p = r.prepare(_parts(22,9))
    for j in range(11):
        assert p.available_family(j)==COUNTS[j]
    q = r.prepare(_parts(12,3))
    assert q.available(1)==sum(q.solve(x,bits=8) is not None for x in range(256))
    for x in (-1,11,False):
        with pytest.raises(ValueError):
            p.available_family(x)
    with pytest.raises(ValueError):
        p.encode("наука")


def test_sync_symbolic_and_direct():
    r = RateSentenceBytes(bytes(44),sync=True)
    assert 0 < r.false_alarm < .0005
    p = r.prepare(_parts(12,7))
    out = p.encode("ёж")
    assert out and out.certified
    expected = r.decode(out.text)
    assert expected.utf8=="ёж" and expected.index_bits==21
    for q in _perturb(r.symbols(out.text),r.q):
        h = r.read(q)
        assert h.detected and h.family == expected.family and h.data==expected.data
