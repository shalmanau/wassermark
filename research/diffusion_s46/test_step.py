import math

import numpy as np
from scipy.integrate import quad

from research.diffusion_s46.step import acceptance, proposals, promote, switch


def integral(p,i,j,b):
    if i==j:
        return 0.
    L=-math.log(b)
    def f(t):
        if i<j and p[i]*t<=L:
            return 0.
        g=np.maximum(0.,L-p*t)
        return p[i]*math.exp(-t-g[:j].sum())*(-math.expm1(-g[j]))
    return quad(f,0.,min(45.,L/p[j]),points=[v for v in L/p if v<45],epsabs=1e-14)[0]


def test_numerical_matrix():
    for q in ([.8,.2],[.4,.4,.2],[.27,.13,.06,.02],[.95,.0499,.0001],[.2]):
        p=np.array(q)
        levels=np.array([.001,.25,.5,.75,.99,.9999999999])
        for b,v in zip(levels,proposals(p,levels),strict=True):
            exact=np.array([[integral(p,i,j,b) for j in range(len(p))]for i in range(len(p))])
            np.testing.assert_allclose(v,exact,rtol=1.e-10,atol=2.e-14)
            m=v*acceptance(v)
            np.testing.assert_allclose(m,m.T,atol=1.e-16)
            assert np.all(v.sum(axis=1)<=p+1.e-14)


def test_failed_winner_gain():
    q=np.array([.4,.25,.1,.05])
    for b in [.15,.74,.98]:
        m=proposals(q,[b])[0]
        gains=m*acceptance(m)
        for i in range(len(q)):
            L=-math.log(b)
            integral_gain=quad(lambda t: float(promote(q,i,[b],[t])[0])*math.exp(-t),0.,L/q[-1],
                               points=L/q)[0]
            np.testing.assert_allclose(integral_gain,gains[i,i+1:].sum()/q[i],atol=2.e-11)


def test_transitions():
    p=np.array([.8,.2])
    E=np.array([1.,.4])
    assert np.argmin(E/p)==0
    assert switch(p,E,.5,0.)==1
    assert switch(p,E,1.,0.)==0
    assert switch(p,E,0.,0.)==0
    assert switch(p,E,.5,.9999)==0
    # Lowering the clock of the second head sufficiently reverses the move.
    assert switch(p,[.5,.1],.5,0.)==0


def test_cap_enough():
    for k in range(1,9):
        for a in range(k+4):
            for m in range(a+1):
                d=max(k-a,m) if a<k else max(0,k+m-a)
                for z in range(k+2):
                    for l in range(z+1):
                        for s in (d,d+1,d+k):
                            f=lambda v:(a+z+v>=k,a+z+v-max(v,m,l)>=k)
                            assert f(s)==f(d)


def test_sequence_law_against_branch_enumeration():
    from research.diffusion_s46.step_replay import conditional
    from research.diffusion_s46.step_replay import N

    class Transition:
        @staticmethod
        def gain(d,old,u,final):
            return np.where((d>old)&(d<=269),.15+.01*(d%13)+.1*final,0.)

    def exact(z,k,mode,a=0,m=0):
        j=N-len(z)
        if not z:
            return np.array([a>=k,a-m>=k],float)
        s=z[0]
        if len(z)==1:
            d=k-a if a<k else k+m-a
        elif mode=="J-H" or mode.endswith("5") and j<N-5:
            d=0
        elif mode.startswith("K-C"):
            d=k-a
        else:
            d=max(k-a,m) if a<k else k+m-a
        p=float(Transition.gain(d,s,0,len(z)==1))
        v=exact(z[1:],k,mode,a+s,max(m,s))
        if p:
            v=(1-p)*v+p*exact(z[1:],k,mode,a+d,max(m,d))
        return v

    rng=np.random.default_rng(46539)
    for k in (18,29,81):
        z=rng.integers(0,12,size=(8,9))
        rest=N-len(z)
        vals=np.vstack((np.zeros((rest,9),int),z))
        rates=conditional(k,vals,np.zeros_like(vals),[None]*rest+[Transition()]*len(z))
        for mode,rate in rates.items():
            if mode=="EXP":
                continue
            truth=np.mean([exact(list(trial),k,mode) for trial in z.T],axis=0)
            np.testing.assert_allclose(truth[:len(rate)],rate,atol=2e-14)
