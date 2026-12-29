import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize

from research.clock_steering.transport import (
    Active, CAP, K, Memory, divergence, gradient, proposal, score, strategy,
)


def test_separated_exponential_integral():
    # Conditional on the winning ID, independent waiting times in the previous
    # visits and the present one. Integrate the actual power score on each.
    p = np.array([.025,.11,.73])
    past = ([.7,.012], [], [.03])
    history = np.ones((len(p),len(K)))
    expected = 0.
    for i, group in enumerate(past):
        for v in group:
            history[i] /= (1.+K*v)
        for k in range(1,33):
            integral = lambda v: quad(lambda t: np.exp(-t)*np.exp(-k*t*v),0,np.inf,epsabs=1e-12)[0]
            expected += p[i]*np.prod([integral(x) for x in [*group,p[i]]])/k
    assert abs(expected-score(p,history)) < 2e-10


def test_slsqp_and_kl_bounds():
    rng = np.random.default_rng(540009)
    for _ in range(32):
        n = int(rng.integers(2,8))
        p = rng.dirichlet([1.5]*n)*rng.uniform(.1,.99)
        r = 1./(1.+rng.random((n,1))*K*(rng.random((n,1))>.5))
        g = gradient(p,r)
        budget = p.sum()*float(rng.choice([.00003,.004,.02]))
        q = proposal(p,g,budget)
        def utility(v):
            return g@(v-p)-4*divergence(p,v)
        ref = minimize(lambda v:-utility(v),p,
            jac=lambda v:4*np.log(v/p)-g,method='SLSQP',
            constraints=[dict(type='eq',fun=lambda v:v.sum()-p.sum(),jac=lambda v:np.ones_like(v)),
                         dict(type='ineq',fun=lambda v:budget-divergence(p,v),jac=lambda v:-np.log(v/p))],
            bounds=[(.5*x,2*x) for x in p],options=dict(ftol=5.e-13,maxiter=300))
        assert ref.success or np.max(abs(ref.x-q))<2.e-6
        assert abs(utility(q)-utility(ref.x))<3.e-8
        gain = score(q,r)-score(p,r)
        cost = divergence(p,q)
        assert cost <= budget+2e-12
        assert gain >= 3*cost-1e-10
        assert g@(q-p)-cost-1e-10 <= gain <= g@(q-p)+1e-10


def test_tail_probabilities_and_zero_cost():
    p = np.array([1.e-280,1.e-80,1.e-8,.05,.80])
    r = np.ones((len(p),len(K)))
    row = Active((),p,r,(),np.zeros(len(p),dtype=bool))
    for variant in ('steer','fresh','temp','matched'):
        q = strategy(row,1.,variant)
        assert np.isfinite(row.evaluate(q)).all()
        assert np.all(q>=p*(.5-1e-10)) and np.all(q<=2.00001*p)
        assert np.isclose(q.sum(),p.sum(),rtol=0.,atol=2.e-12)
        assert np.array_equal(strategy(row,0.,variant),p)


def test_retention_and_collisions():
    mem = Memory()
    a,b,c = ('ток',(42,)),('ряд',(15,)),('ряд',(15,7))
    events = [a,a,b,c,None]
    p = np.asarray([.06,.12,.3,.04,.48])
    first = mem.active(events,p)
    assert first.features==(a,b)
    assert np.allclose(first.p,[.18,.3])
    q = strategy(first,1.,"steer")
    out = first.change(q,p)
    assert out[-2:].tolist()==p[-2:].tolist()
    assert out[1]==2*out[0]
    assert abs(out.sum()-1.)<1e-12
    assert abs(divergence(p,out)-divergence(first.p,q))<1e-12
    mem.visit(first,a,q)
    nextrow=mem.active(events,p)
    assert nextrow.features==(b,)
    assert np.allclose(nextrow.history[0],1./(1.+K*q[1]))
    assert np.array_equal(strategy(nextrow,CAP,"steer"),nextrow.p)
    mem.visit(nextrow,b,nextrow.p)
    assert mem.active(events,p).p.size==0


def test_realized_marginals():
    # Compare an independent direct waiting-time simulation at three proposals.
    rng=np.random.default_rng([54,2026])
    p=np.asarray([.03,.12,.48,.37])
    past=np.array([.7,.0,.2,.08])
    r=1./(1.+past[:,None]*K)
    q=proposal(p,gradient(p,r),.02)
    assert np.max(abs(q-p))>.001
    n=160000
    for v in (p,q,p*.75+.25*q):
        # Laplace transform of an independent previous winner + residual clock.
        x=rng.exponential(size=(n,len(p)))
        spent=past*rng.exponential(size=(n,1))
        winners=np.argmin(x/v,axis=1)
        assert np.max(abs(np.bincount(winners)/n-v))<.006
        observed=0.
        u=np.exp(-(spent+x)[np.arange(n),winners])
        term=np.ones_like(u)
        for k in range(1,33):
            term*=u
            observed+=term.mean()/k
        assert abs(observed-score(v,r))<.012
