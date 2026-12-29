import itertools
from types import SimpleNamespace
import numpy as np
import pytest
from wassermark import event_polynomial as poly
from wassermark.event_code import (EventKey,EventCode,extract_bytes,number,intervals,plan,radius,Q)


def test_all_slots_for_one_byte_and_boundaries_for_all():
    assert extract_bytes(number(None)) is None
    for v in range(256):
        s=v.to_bytes(1,"big")
        assert extract_bytes(number(s))==s
    for n in range(1,9):
        for slot,target in ((poly.SIZES[n-1],bytes(n)),(poly.SIZES[n]-1,b'\xff'*n)):
            assert extract_bytes(slot)==target and number(target)==slot
    for obj in [True,b"","abc",b"x"*9]:
        with pytest.raises(ValueError):
            number(obj)


@pytest.mark.parametrize("version",["b","c"])
def test_all_profiles_against_independent_interval_construction(version):
    from research.aligned_entities import blocks_verify as check
    assert max(plan(r,s,version)[1] for r in range(1,9) for s in range(r,3*r+1)) < .001
    for n in range(2,9):
        assert poly.SIZES[n]==check.size(n)
        assert tuple(frozenset(range(*p)) for p in intervals(n,version))==tuple(
            v for row in check.intervals(n,check.INITIAL if version=="b" else check.BLOCKS) for v in row)
        for t in (0,1,poly.SIZES[n]//2,poly.SIZES[n]-1):
            values=poly.encode(n,t)
            assert poly.recover(n,values)==[(t,values)]
    assert plan(2,5,version)[0]==((2,0),(3,0))


@pytest.mark.parametrize("version",["a","b","c"])
def test_swapped_and_incomplete_rows(version):
    reader=EventCode(EventKey.demo(32),version=version)
    rows=reader.encode(b"AB")
    (a,c,x),(b,d,y)=rows
    for perm in itertools.permutations(rows):
        assert reader.read(perm).data==b"AB"
    for j,k in itertools.combinations(range(6),2):
        bad=[None if i in (j,k) else val for i,val in enumerate(sum(rows,()))]
        assert reader.read([bad[:3],bad[3:]]).data==b"AB"
    for z in [((b,c,x),(a,d,y)),((a,d,x),(b,c,y)),((a,c,y),(b,d,x))]:
        assert not reader.read(z).detected
    if version!="b":
        assert reader.read([(b,c,x),(b,d,y)]).data==b"AB"
    hit=reader.read([(None,c,x),(b,c,y)])
    assert hit.detected==(version=="a")


def test_eight_event_extension_high_coefficient_error_and_missing_votes():
    reader=EventCode(EventKey.demo(232))
    data="парк".encode()
    full=reader.encode(data)
    for position in range(24):
        t=list(sum(full,()))
        t[position]=(t[position]+1)%Q
        # The infinity point can be wrong or can be the only parity still present.
        for j in (20,21,22):
            if j!=position:
                t[j]=None
        rows=[t[i:i+3] for i in range(0,24,3)]
        assert reader.read(rows).data==data
    for lose in (range(15,23),range(16,24)):
        t=[x if i not in lose else None for i,x in enumerate(sum(full,()))]
        assert reader.read([t[i:i+3] for i in range(0,24,3)]).data==data
    # Finite errors with a correct but necessary infinite point.
    w=list(poly.encode(8,number(data)))
    for j in (0,1,6,9):
        w[j]=(w[j]+1)%23
    assert poly.recover(8,w)[0][0]==number(data)
    w=list(poly.encode(8,number(data)))
    for j in (0,4,8,23):
        w[j]=(w[j]+1)%23
    assert poly.recover(8,w)[0][0]==number(data)


def test_random_mixed_losses_errors_and_link_conflicts():
    gen=np.random.default_rng(632854)
    reader=EventCode(EventKey.demo(632855))
    for n in range(2,9):
        for count in range(max(4,poly.DIM[n]),3*n+1):
            for _ in range(6):
                payload=gen.bytes(n)
                values=list(sum(reader.encode(payload),()))
                loc=gen.permutation(3*n)
                for j in loc[count:]:
                    values[j]=None
                for j in loc[:radius(n,count,'c')]:
                    values[j]=(values[j]+int(gen.integers(1,Q)))%Q
                rows=[values[i:i+3] for i in range(0,len(values),3)]
                gen.shuffle(rows)
                got=reader.read(rows)
                assert got.detected and got.data==payload and got.size==n
                assert got.mismatches<=radius(n,count,'c')


def test_malformed_and_empty():
    key=EventKey.fresh()
    with pytest.raises(ValueError):
        EventKey((tuple(range(160)),)*3)
    with pytest.raises(ValueError):
        EventCode(key,version="z")
    r=EventCode(key)
    assert not r.read([]).detected and not r.read([[None]*3]*2).detected
    with pytest.raises(ValueError):
        r.read([(True,1,None)])
    with pytest.raises(ValueError):
        r.read([(Q,1,None)])
    with pytest.raises(ValueError):
        r.read([(1,2)])
    with pytest.raises(ValueError):
        r.encode(b'ABC',n=2)
    assert "permutations" not in repr(key)
    assert EventCode(key).read(r.encode(None)).reason=="presence"


def test_extended_dictionary_closes_five_cell_gap():
    from research.aligned_entities.sharp import cells
    q=187
    extended=EventCode(EventKey.demo(137,q=q),version="plus")
    for n in range(2,9):
        assert tuple(frozenset(range(*p)) for p in intervals(n,'plus'))==tuple(
            v for row in cells(187,n) for v in row)
        assert extended.read(extended.encode(bytes(n),n=n)).data==bytes(n)
    assert max(plan(r,s,'plus')[1] for r in range(1,9) for s in range(r,r*3+1))<.001
    assert plan(2,5,'plus')[0]==((2,1),(3,0))
    assert plan(2,5,'plus')[1]<.000990544
    (a,c,x),(b,d,y)=extended.encode(b'AB')
    for data in (((a,c,x),(None,c,y)), ((b,c,None),(b,d,y))):
        assert extended.read(data).data==b'AB'
    with pytest.raises(ValueError):
        EventCode(extended.key)
    with pytest.raises(ValueError):
        EventCode(EventKey.fresh(),version="plus")
