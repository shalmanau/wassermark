"""S26b checks against an independent implementation of the interval certificate."""
from fractions import Fraction
import math
import pytest
from wassermark.event_code import EventKey,EventCode,full_plan,intervals
from wassermark.event_text import EventText
from research.event_insert.verify import verify,blocks


def test_independent_proof():
    for n in range(2,9):
        cert=blocks('b',n)
        assert [frozenset(range(a,b)) for a,b in intervals(n,'insert')]==[
            cell for row in cert for cell in row]
    table=verify('b')
    assert table['max_subsets']==45
    for case in table['profiles']:
        a,b,f=case['shape']
        options,extra,cost=full_plan(a+b+f,a+2*b+3*f,f)
        assert dict(options)==case['n'] and list(extra)==case['extra']
        assert cost==math.nextafter(float(Fraction(case['price'])),math.inf)<.001
    assert full_plan(50,150,50)==((),(),0.)
    assert full_plan(10**9,10**9+4,2)[1]==(2,)
    with pytest.raises(ValueError):
        full_plan(3,8,1)


@pytest.mark.parametrize('n',range(2,9))
def test_complete_insertions(n):
    reader=EventCode(EventKey.demo(211,q=187),version='insert')
    for data in (None,bytes(n),b'\xff'*n):
        rows=reader.encode(data,n=n)
        x=rows[0]
        partial=[(x[0],x[1],None)]*11
        for extra in ([],[x],[(45,66,100)]):
            hit=reader.read(extra+partial+list(reversed(rows)))
            assert hit.detected and hit.size==n and hit.data==data
            assert not reader.read(extra+partial+list(reversed(rows)),alpha=hit.p/2).detected
        assert reader.read(tuple(reversed(rows))).data==data
        two_changes=[(None,None,x[2]),*rows[1:]]
        assert reader.read(two_changes).detected
        fixed=EventCode(reader.key,version='insert',fixed=n)
        assert fixed.read(partial+list(rows)).detected
        assert fixed.read(partial+list(rows)).p<=reader.read(partial+list(rows)).p


def test_text_single_word():
    r=EventText(EventKey.demo(191,q=187),version='insert')
    for data in (None,b'\0',b'\0\0','парк'.encode()):
        original=r.write(data,lang="ru")
        for changed in ("Лиам. "+original,original+" Лиам в Баку.",original.replace("отдел","Джеймс")):
            hit=r.detect(changed)
            assert hit.detected and hit.data==data
    with pytest.raises(ValueError):
        EventText(EventKey.demo(191),version='insert')


def test_exact_and_exhaustive_agree():
    from itertools import combinations
    import numpy as np
    rng=np.random.default_rng(349097)
    for n in range(2,9):
        r=EventCode(EventKey.demo(n,q=187),version='insert')
        for k in range(12):
            rows=list(r.encode(rng.bytes(n)))
            other=list(r.encode(rng.bytes(n)))
            for j in range(1+(n>=6)):
                index=(k+j)%n
                rows.append([rows[index],other[index],tuple(rng.integers(187,size=3))][k%3])
            if k%4==0:
                rows[0]=other[0]
            rng.shuffle(rows)
            for m in range(2,9):
                if not 0<=len(rows)-m<=(1 if m<6 else 2):
                    continue
                exhaustive=set(num for group in combinations(rows,m) for num,d in r._read(group,m,3*m,0))
                assert exhaustive==set(r._exact(rows,m))
