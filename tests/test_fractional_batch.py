import numpy as np
import pytest
from scipy.special import ndtr

from research.assignment.analysis import null_p, summary_blocks
from research.assignment.batch import SKIP
from research.assignment.design import attacks
from research.fractional.batch import SPECS, evaluate_batch
from research.fractional.heldout import evaluate,confirm
from wassermark.assignment import slot_key
from wassermark.fractional import place_rows, read_rows, represent


@pytest.mark.parametrize('n',[8,12,16])
def test_fractional_batch(n):
    rng=np.random.default_rng(1347+n)
    key=slot_key(2027,6,24)
    x=rng.normal(size=(8,n,24))
    y=x+.5*rng.normal(size=x.shape)
    x[1,2]=x[1,0]
    x[2,2]=x[2,3]+2.e-5*x[2,2]
    x[3]=0.
    y[4]=1.
    y[5,2]=y[5,1]+1.e-11*y[5,2]
    plans=attacks('eng',n,len(x))
    got=dict(evaluate_batch(x,y,2027,plans))
    assert len(got)==7
    base=np.broadcast_to(np.arange(n),(len(x),n))
    for name,(geo,shape,k,center) in SPECS.items():
        perm=base.copy()
        ok=np.zeros(len(x),dtype=bool)
        for i,source in enumerate(x):
            rows=represent(source,geo)
            if rows is not None:
                order=place_rows(rows,key[:k],shape)
                if read_rows(rows[order],key[:k],shape,center=center) is not None:
                    perm[i]=order
                    ok[i]=True
        for cond,methods in got.items():
            items=x if cond.startswith('en') else y
            attack=plans[cond.split('_',1)[1] if '_' in cond else 'none']
            for j,order in enumerate((base,perm)):
                for i,ids in enumerate(attack.apply(order)):
                    u=represent(items[i,ids],geo)
                    expected=None if (u is None or j and not ok[i]) else read_rows(u,key[:k],shape,center=center)
                    v=methods[name][i,j]
                    if expected is None:
                        assert v==SKIP
                    else:
                        assert v==pytest.approx(expected,abs=1.e-8)
            mode,p=null_p(name,methods[name],n,n)
            assert mode=='gaussian'
            np.testing.assert_array_equal(p,ndtr(-methods[name]))


def test_replicability_of_fractional_splits():
    rng=np.random.default_rng(12717)
    x=rng.normal(size=(12*204,2,17))
    x[:,1]+=.8*x[:,0]
    a=evaluate(x,'eng',12,2027,batch=64)
    b=evaluate(x,'eng',12,2027,batch=111)
    for scenario,result in a.items():
        for m,p in result.items():
            np.testing.assert_allclose(p,b[scenario][m],atol=1.e-9)
    assert len(list(summary_blocks(a,'eng',12,2027)))==7*6*2*2
    result=confirm(a,draws=25)
    assert len(result['comparisons'])==2
