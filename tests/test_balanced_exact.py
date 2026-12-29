"""Check public S31-F4+ table, risks and the reproduction example."""
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from struct import pack

from research.geo_fuzzy import exact
from research.geo_fuzzy.compare import samples


def test_all_critical_numbers():
    memo=exact.proof()
    for bits,low in ((8,Fraction(248,721579)),(16,Fraction(21698,33599783))):
        data=memo[bits]["stat"]
        assert data["peak_shape"]=="1,3"
        peak=data["same_mode"]
        assert Fraction(peak["numerator"],peak["denominator"])==low
        assert data["global_gap"]["p"]==0 and data["worst"]["p"]<.001


def test_16_bit_construction_digest_and_eight_bit_inverse():
    rows,_=exact.code(2)
    digest=sha256(b"".join(pack("<4H",*row) for row in rows)).hexdigest()
    assert digest=="40617916e0d25167a898a086aa8bc16ffa92ae91b8f4fa0b87b47290539702b9"
    for m in range(256):
        pos=exact.eight(m)
        for x,y in combinations(pos,2):
            assert exact.inverse_pair(1,y,x)==m


def test_original_and_partial_readings():
    for bits,value in ((0,None),(8,137),(16,2026)):
        for lang in ("en","ru","de"):
            batch=list(samples(bits,value,lang))
            assert [row[0] for row in batch]==["S29","F4","F4+"]
            assert len({row[-2].p for row in batch})==1
            if bits:
                assert batch[2][-1]<=batch[1][-1]<batch[0][-1]
