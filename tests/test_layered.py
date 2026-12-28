from itertools import product
import numpy as np
import pytest
from research.local_reliability.score import FIXED,theory
from research.layered.core import (evaluate,identifier,labels,translate,grouped_scores,
                                   conditional_law,conditional_counts)
from research.layered.information import partitions


def test_identifiers_are_injective():
    labels_={identifier(0,None)}
    for w in (8,16):
        labels_.update(identifier(w,v) for v in range(1<<w))
    assert len(labels_)==65793 and max(labels_)==131071
    with pytest.raises(ValueError):
        identifier(0,0)


@pytest.mark.parametrize('k',[0,1,2])
def test_one_transform_all_channels(k):
    rng=np.random.default_rng(411)
    z=rng.integers(32,size=43,dtype=np.uint16)
    kind=rng.integers(2,size=len(z),dtype=np.uint8)
    m=labels([i.to_bytes(4,'little') for i in range(len(z))],3613,3211)
    m[:,5-k:]=0
    tables=(FIXED,theory())
    full=grouped_scores(z,m,kind,tables)
    for width,val in ((0,None),(8,0),(8,42),(8,255),(16,0),(16,2026),(16,65535)):
        msg=identifier(width,val)
        syms=translate(z,m,msg)
        assert np.array_equal(translate(syms,m,msg),z)
        assert np.array_equal(syms>>(5-k),z>>(5-k))
        assert np.asarray(tables)[kind,syms].sum()==full[width][val or 0]
    r=evaluate(z,m,kind,k,tables)
    assert 0<r.presence_p<=1 and 0<r.payload_p<=1


@pytest.mark.parametrize('k',[1,2])
def test_conditional_tail_exhaustive(k):
    tables=(FIXED,theory())
    z=np.array([1,18,31],dtype=np.uint16)
    g=np.array([0,1,0])
    counts=conditional_counts(z,g,k)
    vals=conditional_law(tables,counts,k)
    mask=32>>k
    pool=[t[x//mask*mask:x//mask*mask+mask] for x,t in zip(z,[tables[i] for i in g],strict=True)]
    actual=np.array([sum(c) for c in product(*pool)])
    for score in range(int(actual.max())+1):
        ref=(actual>=score).mean()
        assert ref<=vals[score]+1.e-15 and vals[score]<=ref+1.1e-9


def test_decomposition():
    values=[partitions(k)['fraction'] for k in range(6)]
    assert values[0]==0 and values[-1]==pytest.approx(1) and values==sorted(values)


def test_mixed_conditional_law():
    from research.layered.sparse import counts,conditional,evaluate as sparse
    z=np.array([3,14,29],dtype=np.uint16)
    g=np.array([0,1,1],dtype=np.uint8)
    mask=np.array([False,True,True])
    tables=(FIXED,theory())
    count=counts(z,g,mask)
    assert count==(1,0,0,0,1,1)
    shift,sf=conditional(tables,count)
    values=np.array([sum(v) for v in product(FIXED,tables[1][:16],tables[1][16:])])
    for s in range(int(values.min()),int(values.max())+1):
        assert sf[s-shift]==pytest.approx((values>=s).mean(),abs=1.1e-9)
    m=np.zeros((len(z),5),dtype=np.uint32)
    assert sparse(z,m,g,mask,tables).presence_p==pytest.approx(1)
