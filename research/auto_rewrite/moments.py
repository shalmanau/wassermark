"""S24. Exact moment formulas under uniform sampling of slot labels."""
from __future__ import annotations

from fractions import Fraction as F
from math import comb,prod


def extension(n,q,r,D):
    size = q**n
    if n<=r or not q**r<=1<<D<=size:
        raise ValueError("infeasible binary extension")
    return F((size>>D)-1,q**(n-r)-1)


def weights(t,q,r):
    return F(sum((-1)**(t-j)*comb(t,j)*q**max(j-r,0)
                 for j in range(t+1)),(q-1)**t)


def moments(a,D,*,q=32,r=2):
    if q<2 or q&(q-1) or not r>0 or not len(a)<=q or not all(1<=x<=q for x in a):
        raise ValueError("invalid alphabet, parity count or multiplicities")
    m = prod(a)
    mu = F(m,1<<D)
    rho = extension(len(a),q,r,D)
    # P[min(T,r)=l], with the final cell accumulating all remaining mass.
    f = [F(1)]+[F(0)]*r
    for v in a:
        p = F(q*(v-1),(q-1)*v)
        f[r] += f[r-1]*p
        for k in range(r-1,0,-1):
            f[k] += p*(f[k-1]-f[k])
        f[0] *= 1-p
    g = sum(x/q**t for t,x in enumerate(f))
    second = mu*(1+rho*(m*g-1))
    lower = mu**2/second
    basic = F(m,m+(1<<D)-1)
    upper = min(F(1),mu)
    if not basic<=lower<=upper:
        raise ArithmeticError("candidate probability bounds disagree")
    return dict(mean=mu,second=second,basic=basic,lower=lower,upper=upper)


def restricted(hist,D,*,q,r):
    """hist[t] is the number of ordered pairs at Hamming distance t."""
    rho = extension(len(hist)-1,q,r,D)
    m = hist[0]
    if m<1 or sum(hist)!=m*m:
        raise ValueError("inconsistent ordered pair counts")
    mu = F(m,1<<D)
    second = mu+rho*sum(hist[t]*weights(t,q,r) for t in range(1,len(hist)))/(1<<D)
    basic = F(m)/((1<<D)+(m-1)*F(q,q-1)**r)
    return dict(mean=mu,second=second,basic=basic,
                lower=mu**2/second,upper=min(F(1),mu))
