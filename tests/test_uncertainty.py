import numpy as np
import pytest
from wassermark.evaluation import empirical_threshold
from research.assignment.uncertainty import paired_bootstrap,rank_law

@pytest.mark.parametrize('alpha',[.01,.04,.2])
def test_identical_replicates_with_ties(alpha):
    r=np.random.default_rng(1347)
    cal=r.integers(10,size=(141,4))
    test=r.integers(10,size=(92,4,2))
    obs,frozen,fitted=paired_bootstrap(cal,test,alpha=alpha,draws=15,batch=7,seed=31)
    r1,r2=map(np.random.default_rng,np.random.SeedSequence(31).spawn(2))
    old=np.array([empirical_threshold(c,alpha) for c in cal.T])
    np.testing.assert_array_equal(obs,test>old[:,None])
    for i in range(15):
        null=cal[r1.integers(141,size=141)]
        actual=test[r2.integers(92,size=92)]
        fresh=np.array([empirical_threshold(c,alpha) for c in null.T])
        np.testing.assert_allclose(frozen[i],(actual>old[:,None]).mean(axis=0))
        np.testing.assert_allclose(fitted[i],(actual>fresh[:,None]).mean(axis=0),atol=1.e-14)

def test_rank_law():
    assert rank_law(1333,.01)['k']==13
    assert rank_law(1333,.001)['k']==1
    with pytest.raises(ValueError):
        rank_law(100,.001)
