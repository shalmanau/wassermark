"""Finite conditional wrong-payload lower bound, no user text or keys."""
from collections import Counter
from fractions import Fraction
import math

from wassermark.walsh_clock import WEIGHTS


def polynomial(weights,n):
    counts = Counter({0:1})
    for _ in range(n):
        tmp = Counter()
        for x,mass in counts.items():
            for v in weights:
                tmp[x+v] += mass
        counts = tmp
    assert sum(counts.values())==len(weights)**n
    return counts


def sharpen(counts,without,denom,m,t,*,conditional):
    """Cauchy lower bound on a high score, less a low-jitter winning error."""
    p=Fraction(sum(c for u,c in counts.items() if u>t),denom)
    any_high=m*p/(1+(m-1)*p)
    loss=Fraction(0)
    for u,c in without.items():
        if u<=t:
            continue
        pu=Fraction(sum(d for s,d in counts.items() if s>u),denom)
        k=(m-1)//2
        q=(1-pu)/(1+(k-1)*pu) if conditional else 1
        loss+=m*Fraction(c,denom)*q
    return any_high-loss


def lower_bound():
    # Order-preserving old table. No symbol below 31 contributes over 48 units.
    weights = list(map(int,WEIGHTS))
    n = 8
    cut = n*max(weights[:-1])
    counts=polynomial(weights,n)
    without=polynomial(weights[:-1],n)
    p = Fraction(sum(mass for x,mass in counts.items() if x>cut),32**n)
    m = 65535
    any_high = m*p-math.comb(m,2)*p*p
    # The worst (smallest) true observation uses 53 ln 2. Bound its gamma survival
    # via exp(-53 ln 2) = 2^-53 and ln 2 < 693148/10^6, with rational arithmetic.
    x = Fraction(53*693148,10**6)
    single = sum(x**j/math.factorial(j) for j in range(n))/2**53
    joint = 3*(1<<16)*single
    # Exclude every other selected branch at this threshold. For the ordinary
    # 52-bit grid add n*2^-53 to each candidate tail (1 marker, 256 bytes).
    penalty = 2*joint/3 + Fraction(n*257,2**53)
    direct=sharpen(counts,without,32**n,m,307,conditional=False)
    conditional=sharpen(counts,without,32**n,m,288,conditional=True)
    return dict(cut=cut,p=p,any_high=any_high,joint=joint,wrong=any_high-penalty,
                direct=direct,conditional=conditional,penalty=penalty,
                wrong_direct=direct-penalty,wrong_conditional=conditional-penalty)


if __name__=="__main__":
    r = lower_bound()
    assert r["cut"]==384 and r["p"]==Fraction(1295705,32**8)
    assert r["joint"]<Fraction(48,100000) and r["wrong"]>Fraction(739,10000)
    assert r["wrong_direct"]>Fraction(9113,10000)
    assert r["wrong_conditional"]>Fraction(9598,10000)
    print({k:float(v) for k,v in r.items()})
