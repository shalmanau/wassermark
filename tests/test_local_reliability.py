from itertools import product
from math import fsum

import numpy as np
import pytest

from research.local_reliability.score import (B,FIXED,NO_SIGNAL,Q,addresses,all_scores,learned,
    pava,tail,theory,truth)
from wassermark.walsh_clock import scores


def test_pava():
    assert np.allclose(pava([4,3,2,1,7,5]),[2.5]*4+[6,6])
    assert np.allclose(pava([1,4,0,1]),[1,5/3,5/3,5/3])
    assert learned(np.zeros(Q))==NO_SIGNAL
    assert min(theory())==0 and max(theory())>0


@pytest.mark.parametrize('bits',[8,16])
def test_scores_direct_and_legacy(bits):
    rng=np.random.default_rng(413)
    symbols=rng.integers(Q,size=37,dtype=np.uint16)
    labels=rng.integers(1<<bits,size=(37,B),dtype=np.uint16)
    groups=np.arange(len(symbols))%2
    a=addresses(labels)
    assert np.array_equal(scores(symbols,labels,bits),all_scores(bits,a,symbols,groups,(FIXED,FIXED)))
    profiles=(FIXED,theory())
    result=all_scores(bits,a,symbols,groups,profiles)
    for v in range(256) if bits==8 else (0,1,32769,65535):
        target=truth(symbols,labels,v)
        assert result[v]==sum(profiles[k][t] for k,t in zip(groups,target,strict=True))


@pytest.mark.parametrize('groups',[(0,0),(0,1),(1,0),(2,1),(1,2)])
def test_tail(groups):
    n,m=groups
    for t,u in ((FIXED,theory()),(theory(),theory()),(theory(),NO_SIGNAL),(NO_SIGNAL,FIXED)):
        values=np.bincount([sum(x) for x in product(*([t]*n+[u]*m))])
        for i in range(len(values)+2):
            ref=fsum(values[i:])/(Q**(n+m))
            got=tail((t,u),groups,i)
            assert got>=ref-1.e-16
            assert got==pytest.approx(ref,abs=1.e-11)
