from string import ascii_lowercase

import numpy as np
import pytest

from wassermark.sentence_bytes import (
    CAP, COUNT, SentenceBytes, _bytes, _field, _interval, _low_rank, _pack, _unpack,
)
from wassermark.word_payload import BinaryBasis, Pair


def test_all_family_lengths_and_invalid_values():
    assert sum(COUNT) == sum(256**i for i in range(9))
    for n in range(9):
        for byte in (0, 1, 255):
            data = bytes([byte])*n
            assert _unpack(_pack(data)) == data
    assert _pack(b"") != _pack(b"\x00") != _pack(b"\x00\x00")
    assert _bytes(0,64) == bytes(8)
    for value, bits in [
        ("наука",None), ("",None), (b"",None), (b"twelve-words",None),
        (-1,8), (256,8), (1 << 64,64), (0,24), ("a",8), (None,64),
        (True,8), (0,False), (None,0.), (None,-1), ([],None),
    ]:
        with pytest.raises(ValueError):
            _bytes(value,bits)


def test_dyadic_intervals():
    for start in range(40):
        for count in range(1,38):
            items = []
            for lo,k in _interval(start,count):
                assert lo % (1 << k) == 0
                items.extend(range(lo,lo+(1 << k)))
            assert items == list(range(start,start+count))


@pytest.mark.parametrize("s", [5,8])
def test_field_and_family_charge(s):
    mul,div = _field(s)
    q = 1 << s
    for i in range(1,q):
        assert all(mul[i][z] == mul[z][i] and div[i][mul[i][z]] == z for z in range(q))
    for sync in (False,True):
        for a in (.001,.01):
            r = SentenceBytes(bytes(44),sync=sync,alpha=a,symbol_bits=s)
            assert all(0 < r.fee(m) <= r.false_alarm <= a for m in range(1,80))
            for i in range(CAP):
                for v in range(q):
                    assert r.column(i,v) ^ r.column(i,11) == r.column(i,v^11)
            assert r.rank_limit(1) == 0
            assert not r.decode("One long sentence has more than eight different words inside.").detected


def test_binary_rank_limit():
    rng = np.random.default_rng(43310)
    for n in range(90):
        rows = [int(x) for x in rng.integers(1<<32,size=n)]
        k = _low_rank(rows)
        for d in range(1,33):
            b = BinaryBasis()
            for j,x in enumerate(rows):
                b.add(x % (1 << d),j)
            assert (b.rank == d) == (d <= k)


def _parts(n,k):
    def name(i):
        return "".join(ascii_lowercase[i // (26**j) % 26] for j in range(4))

    return [[Pair("alpha"+name(i*k+j),"beta"+name(i*k+j)) for j in range(k)]
            + ["example."] for i in range(n)]


def test_lexical_rank_count_against_brute_force():
    r = SentenceBytes(bytes(44))
    p = r.prepare(_parts(12,3))
    assert 0 < p.available(1) < 256 and 0 < p.available(2) < 65536
    for size in (1,2):
        got = sum(p.solve(j,bits=8*size) is not None for j in range(256**size))
        assert p.available(size) == got
    for x in (9,-1,1.0,True):
        with pytest.raises(ValueError):
            p.available(x)


def test_full_capacity_and_roundtrip():
    r = SentenceBytes(bytes(44))
    p = r.prepare(_parts(22,9))
    for n in range(9):
        assert p.available(n) == 256**n
    for value,bits in [
        (None,None), (0,8), (0,16), (0,32), (0,64), ((1<<64)-1,64),
        ("НПК",None), ("a",None), ("🔬",None), ("рус!",None), (b"\x00ab\x00",None),
        (b"\x00\x00abcd\x00\x00",None), (b"\x00\xc3",None),
    ]:
        data = _bytes(value,bits)
        out = p.encode(value,bits=bits)
        assert out is not None
        h = r.decode(out.text)
        assert h.detected and h.data == data and h.bits == len(data)*8
        if bits is not None:
            assert h.value == value
        if isinstance(value,str):
            assert h.utf8 == value
        if data == b"\x00\xc3" or not data:
            assert h.utf8 is None
        seq = r.symbols(out.text)
        for pos in range(len(seq)):
            for change in (1,127,255):
                assert r.read(seq[:pos]+(seq[pos]^change,)+seq[pos+1:]) == h


def _perturb(seq,q):
    for j in range(len(seq)+1):
        a,b = seq[:j],seq[j:]
        for z in range(q):
            yield a+(z,)+b
        if b:
            yield a+b[1:]
            for z in range(q):
                yield a+(z,)+b[1:]


def _brute(r,seq):
    """Literal alignments, independent of prefix/suffix identities of reader."""
    labels = set()
    for i in range(len(seq)):
        v = seq[:i]+seq[i+1:]
        labels.add(r._correct(r.observation(v)^r._offset,len(v),extra=True))
    for i in range(len(seq)+1):
        v = seq[:i]+(0,)+seq[i:]
        labels.add(r._correct(r.observation(v)^r._offset,len(v),hole=min(i,CAP-1)))
    labels.add(r._correct(r.observation(seq)^r._offset,len(seq)))
    labels.discard(-1)
    return _unpack(labels.pop()) if len(labels)==1 else None


def _centered(n,s,alpha,seed):
    rng = np.random.default_rng(seed)
    key = rng.bytes(44)
    r = SentenceBytes(key,symbol_bits=s,sync=True,alpha=alpha)
    seq = tuple(map(int,rng.integers(1 << s,size=n)))
    data = b"\x00"
    v = r.observation(seq) ^ (_pack(data) << r.header)
    key = key[:32] + v.to_bytes(12,"little")
    return SentenceBytes(key,symbol_bits=s,sync=True,alpha=alpha),seq,data


@pytest.mark.parametrize("s,n,alpha,seed", [
    (8,10,.001,537), (8,10,.01,539), (5,15,.001,544), (5,32,.01,553),
])
def test_certificate_vs_all_actual_edits(s,n,alpha,seed):
    r,seq,data = _centered(n,s,alpha,seed)
    assert r.rank_limit(n) >= r.widths[0]
    assert not r.certify(seq,_pack(b"\x01"))
    actual = [r.read(v).data for v in _perturb(seq,r.q)]
    assert r.certify(seq,_pack(data)) == all(x == data for x in actual) == (alpha == .001)
    assert set(actual) <= {data,None}
    wrong = (seq[0]^1,) + seq[1:]
    assert not r.certify(wrong,_pack(data))


@pytest.mark.parametrize("n", [10,31,32,33,64,65])
def test_prefix_suffix_optimizations(n):
    r,seq,data = _centered(n,8,.001,238)
    for i in range(n):
        for v in (seq,seq[:i]+seq[i+1:],seq[:i]+(88,)+seq[i:]):
            assert _brute(r,v) == r.read(v).data
    assert r.read(seq).data in (None,data)


def test_invalid_profile_and_input():
    with pytest.raises(ValueError):
        SentenceBytes(bytes(43))
    for kw in (dict(alpha=.1),dict(sync=0),dict(symbol_bits=6)):
        with pytest.raises(ValueError):
            SentenceBytes(bytes(44),**kw)
    r = SentenceBytes(bytes(44),sync=True)
    with pytest.raises(ValueError):
        r.prepare(_parts(33,2))
    p = r.prepare(_parts(11,7))
    with pytest.raises(ValueError):
        p.encode(1,limit=0)
    with pytest.raises(ValueError):
        r.read([255,88,256])
