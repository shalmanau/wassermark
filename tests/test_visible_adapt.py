import itertools
import math

import numpy as np
from scipy.special import gammainccinv

from research.visible_race.adapt import CAPS, COSTS, DOMAINS, dual_at_step, fisher, lead


def test_separated_domain_assignments():
    active = np.array([[8.,4.,5.],[5.,7.,6.]])
    null = np.array([[[1.,2.,3.],[9.,1.,1.]],[[7.,2.,3.],[3.,1.,1.]]])
    # At t=0 no history, so arm 0. First sample then takes arm 1, second stays.
    schedule = [(0,[0]),(1,[1]),(2,[2])]
    field = lead(active,schedule,null,2)
    assert np.array_equal(field[0],[[8.,2.,3.],[9.,4.,5.]])
    assert np.array_equal(field[1],[[5.,7.,6.],[3.,1.,1.]])
    assert np.array_equal(lead(active,schedule,null,1)[:,0],active)


def test_dual_envelope_against_full_choices():
    rng = np.random.default_rng(882)
    k,n,draws = 4,3,200
    budget = .58
    integrand = np.zeros((len(CAPS),len(COSTS),draws))
    costs,gains = [],[]
    for _ in range(n):
        q = rng.dirichlet(np.ones(k))
        minimum = rng.exponential(size=draws)
        times = rng.exponential(size=(k,draws))
        chosen = int(rng.choice(k,p=q))
        times[chosen] = 0.
        values = fisher(times+q[:,None]*minimum)
        integrand += dual_at_step(q,chosen,values)
        costs.append(np.log(q[chosen])-np.log(q))
        gains.append(values-values[chosen])
    upper = np.min(integrand+budget*COSTS[None,:,None],axis=1)
    for i,cap in enumerate(CAPS):
        actual = np.zeros(draws)
        for option in itertools.product(range(k),repeat=n):
            pay = [c[j] for c,j in zip(costs,option,strict=True)]
            if min(pay)<0. or max(pay)>math.log(cap) or sum(pay)>budget:
                continue
            achieved = sum(g[j] for g,j in zip(gains,option,strict=True))
            np.maximum(actual,achieved,out=actual)
        assert np.all(upper[i]>=actual-1.e-10)
    assert np.max(upper)<=budget+1.e-10


def test_predictable_selection_null():
    # The active field is also null. A predictable switch cannot skew its marginal.
    rng = np.random.default_rng(8901)
    samples,n = 16000,7
    active = rng.exponential(size=(samples,n))
    null = rng.exponential(size=(samples,max(DOMAINS),n))
    for d in DOMAINS:
        fields = lead(active,[(i,[i]) for i in range(n)],null,d)
        scores = fields.sum(axis=-1)
        assert abs(float(scores.mean())-n)<.1
        limit = gammainccinv(n,.05/d)
        assert np.mean(scores.max(axis=1)>=limit)<.058
