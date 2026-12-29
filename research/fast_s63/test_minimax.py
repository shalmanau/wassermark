import itertools
import math

import pytest

from research.fast_s63.guard import Policy, evaluate, optimize, Slot
from research.fast_s63.minimax import certificate, ratio, thresholds, worst


def test_roots_and_exact_tight_examples():
    for R in range(1,8):
        rho=ratio(R)
        assert sum(max(1,i/rho) for i in range(1,R+1))==pytest.approx(rho*R)
        for safe in [True,False]:
            for price in ([.001,.01,.1] if safe else [.001,.01]):
                slots,policy=worst(R+1,price,safe=safe)
                actual=evaluate(slots,price,policy)['loss']
                ideal=optimize(slots,price,prefix=True)[1]
                assert actual==pytest.approx((rho if safe else (R+1)/2)*ideal)
    assert ratio(7)==pytest.approx((2+math.sqrt(704))/14)
    with pytest.raises(ValueError):
        worst(8,.1,safe=False)


@pytest.mark.parametrize('lam',[.001,.01,.1,.25,.5,.75,1.8])
def test_small_chains(lam):
    # Dyadic input probabilities mean the exact checker tests the very same laws.
    for n in range(2,5):
        for masses in itertools.product((.0,.25,.75,1.),repeat=n):
            slots=[Slot(i,{"x":a,"z":1.-a},None,max(a,1.-a),True,None)
                   for i,a in enumerate(masses)]
            diag,opt,old=certificate(slots,lam)
            _,dp=optimize(slots,lam,prefix=True)
            assert dp==pytest.approx(opt)
            assert diag['different_decisions']<=diag['static_test_inconclusive']
            assert old>=opt
            if not diag["different_decisions"]:
                assert old==opt
            pi=Policy(limits=thresholds(n,lam,n-1),prefix=True)
            weight=evaluate(slots,lam,pi)["loss"]
            assert opt-1e-12<=weight<=ratio(n-1)*opt+1e-12


def test_readout_frozen_horizon():
    with pytest.raises(ValueError):
        thresholds(9,.01,7)
    assert thresholds(8,.01,7)[-1]==.01
