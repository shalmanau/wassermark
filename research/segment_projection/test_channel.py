"""Small checks that enumerate entire writers and readers, not just centres."""
from fractions import Fraction as F
from itertools import product

import numpy as np
from pytest import approx, raises
from scipy.optimize import linprog

from .channel import Channel


def exhaustive(rows,m,alpha,p,law=None):
    """Treat a key as an unrestricted deterministic reader/writer pair.

    No reductions by active sets, no relaxation, no dual prices. The optional
    marginal law is imposed separately for each message with its original label.
    """
    k=len(rows)
    n=max(k,1+max(j for row in rows for j in row if j is not None))
    nstates=k**m*(m+1)**n
    assert nstates<=10000
    events=[]
    for issued in product(range(k),repeat=m):
        marginal=[int(x==i) for x in issued for i in range(k)] if law else []
        for decision in product(range(-1,m),repeat=n):
            active=[(label,i) for label,i in enumerate(issued) if decision[i]==label]
            q=sum(float(w) for label,i in active for j,w in rows[i].items()
                  if j is not None and decision[j]==label)/m
            events.append([-q,*[int(c!=-1) for c in decision],1,len(active)/m,*marginal])
    A=np.array(events).T
    # scipy/HiGHS defaults to many threads without this setting.
    import warnings
    from scipy.optimize import OptimizeWarning
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,
                                message='Unrecognized options detected.*')
        sol=linprog(A[0],A_ub=A[1:n+1],b_ub=[float(alpha)]*n,
                    A_eq=A[n+1:],b_eq=[1.,float(p),*(list(map(float,law or []))*m)],
                    method='highs-ds',options={'threads':1})
    assert sol.success
    return -sol.fun


def test_unrestricted_exhaustion():
    # 3 true inputs, stochastic self-loops, a many-to-one external edit,
    # an unobservable failure, unequal transitions and nonuniform marginals.
    rows=[{0:F(1,3),1:F(2,3)},
          {0:F(3,10),2:F(1,5),3:F(1,2)},
          {None:F(1,6),2:F(1,3),3:F(1,2)}]
    for m in (1,2,3):
        for a in (F(1,10),F(4,5)):
            for law in (None,[F(1,50),F(8,25),F(33,50)]):
                ch=Channel(rows,m,a,law)
                for p in (ch.pmax/2,ch.pmax):
                    direct=exhaustive(rows,m,a,p,law)
                    assert ch.subsets(p)==approx(direct,abs=1.e-9)


def test_tiny_random_channels():
    rng=np.random.default_rng(59100)
    for k in range(2,6):
        for m in (1,2,3,4):
            for a in (F(1,10),F(7,10),F(9,10)):
                # Nonuniform conditional laws with possible external collisions.
                nums=rng.integers(0,6,size=(k,k+2))
                nums[:,0]+=1
                rows=[{j:F(int(v),int(row.sum())) for j,v in enumerate(row)} for row in nums]
                pi=rng.integers(0,5,size=k)
                pi[-1]+=1
                for law in (None,[F(int(n),int(pi.sum())) for n in pi]):
                    ch=Channel(rows,m,a,law)
                    for fixed in (True,False):
                        opt=ch.optimize(fixed)
                        check=ch.verify(opt['certificate'],fixed)
                        assert check==opt['summary']
                        assert check['gap']<=1.e-10
                        p=F(check['p'])
                        truth=ch.subsets(p)
                        assert truth<=check['upper_float']+1.e-9
                        diagonal=sum(w*F(x) for w,x in zip(ch.diagonal,opt['certificate']['x']))/m
                        assert truth>=float((1-a)*F(check['lower'])+a*diagonal)-1.e-9
                        if check['LP_attainable']:
                            assert truth==approx(check['lower_float'],abs=1.e-9)


def cycle(k,h=F(0)):
    return [{i:h,(i+1)%k:(1-h)/2,(i-1)%k:(1-h)/2} for i in range(k)]


def test_transitive_cycles_exact_and_gap():
    # A_r=min(K,3r) **at integer r**. Between the last two integer points
    # around K/3 use a linear segment, not the continuous min(K,3r).
    for k in range(3,8):
        for m in (1,2,3):
            for h in (F(0),F(1,4)):
                for a in (F(1,10),F(9,10)):
                    ch=Channel(cycle(k,h),m,a,[F(1,k)]*k)
                    for p in (F(0),ch.pmax*F(3,5),ch.pmax):
                        r=m*p
                        n=int(r)
                        cover=min(k,3*n)*(1+n-r)+min(k,3*(n+1))*(r-n)
                        expected=h*p+(1-h)*(min(k*a,cover)-r)/(2*m)
                        assert ch.subsets(p)==approx(float(expected),abs=1.e-9)
    ch=Channel(cycle(4),2,F(9,10))
    assert ch.subsets(F(3,5))==approx(.5)
    assert ch.optimize()['summary']['lower']=='3/5'


def test_counterexample_with_required_law():
    n=6
    m=5
    a=F(2,3)
    eps=((n+2)*a-m)/(n-1)
    rows=[{n+1:1} for _ in range(n)]+[{j:F(1,n) for j in range(n)},{n+2:1},{n+1:1}]
    masses=[a-eps]*n+[eps,a,a]
    ch=Channel(rows,m,a,[x/m for x in masses])
    relaxed=ch.optimize(True)['summary']
    assert F(relaxed['upper'])==F(relaxed['lower'])==eps/m
    ratio=ch.subsets(F(1))/float(eps/m)
    assert 1-float(a)-1.e-9<=ratio<=1-(m-3)/n+1.e-9


def test_invalid_and_endpoint():
    with raises(ValueError):
        Channel([{0:F(1,2)}],2,F(1,2))
    with raises(ValueError):
        Channel([{0:1}],2,F(1,2),[F(2)])
    for a in (F(0),F(1),F(1,1000)):
        ch=Channel([{0:1},{3:1},{None:1}],2**64,a)
        for fixed in (False,True):
            solved=ch.optimize(fixed)
            assert F(solved['summary']['lower'])==F(2*a,2**64)
            if fixed:
                assert F(solved['summary']['p'])==F(3*a,2**64)
        with raises(ValueError):
            ch.verify(dict(x=[2,2,2],u=[0]*4,t=0))
        with raises(ValueError):
            ch.dual_value([F(-1)]*4,F(0),False)
    with raises(ValueError):
        Channel(cycle(100),2**64,F(1,1000)).subsets(F(0))
