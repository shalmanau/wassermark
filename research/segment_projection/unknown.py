"""Small exact unknown-placement formulas and a pair-channel certificate."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal as D, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction as F
from itertools import combinations
import json
from math import comb
from pathlib import Path


def falling(n,k):
    v=1
    for j in range(k):
        v*=n-j
    return v


def finite_group(n,N,r,L):
    """Probability of accepting a whole group. For small integer checks."""
    if not 0<=n<=N or not 1<=r or not 1<=L or r*L>N:
        raise ValueError('Impossible group sizes')
    return sum(((-1)**(j+1)*comb(L,j)*F(falling(n,r*j),falling(N,r*j))
                for j in range(1,L+1)),F())


def finite_score(n,N,T,rows):
    """Pointwise score under a uniform placement, including external outputs."""
    k=len(rows)
    if not 0<=n<=N or not 1<=k<=T<=N or T>12:
        raise ValueError('Small legal sizes only')
    g=F(1)-F(comb(N-n,k),comb(N,k))
    q=F()
    for size in range(T+1):
        for chosen in combinations(range(T),size):
            chance=F(comb(N-T,n-size),comb(N,n)) if n>=size else F()
            best=max((sum(F(rows[i].get(j,0)) for j in chosen)
                      for i in chosen if i<k),default=F())
            q+=chance*best
    return g,q


N=2**64
M=2**16
L=M*1000
K=2*L
ALPHA=D('0.001')
PREC=86
MARGIN=D('1e-32')
HALF=D('0.5')
ZERO=D(0)
ONE=D(1)


def values(p):
    u=1-p*p
    v=1-p
    return (1-u**L, K*p*u**(L-1), K*u**(L-2)*(1-(K-1)*p*p),
            1-v**K, K*v**(K-1), -K*(K-1)*v**(K-2))


def root_ratio():
    lo,hi=ONE/D(K-1).sqrt(),ONE
    for _ in range(170):
        p=(lo+hi)/2
        f,df,*_=values(p)
        if p*df>f:
            lo=p
        else:
            hi=p
    return (lo+hi)/2


def solve(matrix):
    """Pivoted elimination for the four stationary equations."""
    n=len(matrix)
    for i in range(n):
        best=max(range(i,n),key=lambda j:abs(matrix[j][i]))
        matrix[i],matrix[best]=matrix[best],matrix[i]
        p=matrix[i][i]
        matrix[i]=[x/p for x in matrix[i]]
        for k in range(n):
            if k!=i:
                matrix[k]=[x-matrix[k][i]*y for x,y in zip(matrix[k],matrix[i])]
    return [row[-1] for row in matrix]


def proposal():
    """Untrusted high-precision heuristic. All claimed bounds checked below."""
    a=ALPHA/M
    star=root_ratio()
    x=ONE-HALF**(ONE/K)
    y=star
    s=values(y)[0]/y
    t=s/values(x)[4]
    for _ in range(7):
        f,df,ddf,g,dg,ddg=values(x)
        h,dh,ddh,j,dj,ddj=values(y)
        equations=[
            [ddf+t*ddg,ZERO,dg,-ONE,s-df-t*dg],
            [ZERO,ddh+t*ddj,dj,-ONE,s-dh-t*dj],
            [s-df-t*dg,dh+t*dj-s,j-g,x-y,s*(y-x)-h+f-t*(j-g)],
            [(y-a)*dg-j+HALF,g+(a-x)*dj-HALF,ZERO,ZERO,
             HALF*(y-x)-(y-a)*g-(a-x)*j]]
        dx,dy,dt,ds=solve(equations)
        x,y,t,s=x+dx,y+dy,t+dt,s+ds
    return dict(star=str(star),x=str(x),y=str(y),t=str(t),s=str(s))


def power(p,n):
    """Directed rounding is inherited from the active decimal context.

    Python's general non-integral power is never used in verification.
    """
    assert p>=0 and n>=0
    v=ONE
    while n:
        if n&1:
            v*=p
        p*=p
        n>>=1
    return v


@dataclass(frozen=True)
class Interval:
    lo:D
    hi:D

    def __init__(self,a,b=None):
        object.__setattr__(self,'lo',D(a))
        object.__setattr__(self,'hi',D(b if b is not None else a))
        if self.lo>self.hi:
            raise ValueError('Inverted bounds')

    @staticmethod
    def band(z):
        return z if isinstance(z,Interval) else Interval(z)

    @staticmethod
    def directed(operation):
        with localcontext() as ctx:
            ctx.rounding=ROUND_FLOOR
            low=min(operation())
            ctx.rounding=ROUND_CEILING
            high=max(operation())
        return Interval(low,high)

    def paired(self,other,op):
        other=self.band(other)
        return Interval.directed(lambda:[op(x,y) for x in (self.lo,self.hi)
                                         for y in (other.lo,other.hi)])

    def __add__(self,other):
        return self.paired(other,lambda x,y:x+y)
    __radd__=__add__

    def __sub__(self,other):
        return self.paired(other,lambda x,y:x-y)

    def __rsub__(self,other):
        return self.band(other)-self

    def __mul__(self,other):
        return self.paired(other,lambda x,y:x*y)
    __rmul__=__mul__

    def __truediv__(self,other):
        if self.band(other).lo<=0:
            raise ArithmeticError('Positive denominator required')
        return self.paired(other,lambda x,y:x/y)

    def __pow__(self,n):
        return Interval.directed(lambda:[power(self.lo,n),power(self.hi,n)])

    def report(self):
        return [str(self.lo),str(self.hi)]


def enclosing(z):
    return Interval(z)+Interval(-MARGIN,MARGIN)


def verify(witness):
    """Pure decimal interval and exact integer tests, independent of Newton."""
    a=Interval(ALPHA)/M
    p,x,y,t,s=(D(witness[name]) for name in ('star','x','y','t','s'))
    R=enclosing(p)
    assert 0<a.lo<=a.hi<R.lo<R.hi<1-ALPHA
    for z,positive in [(R.lo,True),(R.hi,False)]:
        f,df,*_=values(Interval(z))
        score=Interval(z)*df-f
        assert (score.lo>0 if positive else score.hi<0)
    f,_,_,g,_,_=values(R)
    best=a*f/R
    best_clean=a*g/R
    fair,_,_,pmax,_,_=values(a)
    total=Interval(ALPHA)/R
    j=int(total.lo)
    assert j<int(M) and j>=1 and int(total.hi)==j
    options={}
    for count in (j,j+1):
        fp=values(Interval(ALPHA)/count)[0]
        options[count]=count*fp/M
    winner=max(options,key=lambda k:options[k].lo)
    assert options[winner].lo>max(v.hi for k,v in options.items() if k!=winner)

    # Q at P>=1/2. For the upper bound, locate both local maxima of
    # H(z)=f(z)+t*g(z)-s*z using endpoint signs. Sec. 5 proves there can
    # be no other local maximum. Evaluate two full interval images.
    X,Y=enclosing(x),enclosing(y)
    assert 0<X.lo<X.hi<a.lo<=a.hi<Y.lo<Y.hi<R.lo
    assert t>0 and s>0
    intercepts=[]
    for z in (X,Y):
        for point,positive in ((z.lo,True),(z.hi,False)):
            _,df,_,_,dg,_=values(Interval(point))
            dh=df+t*dg-s
            assert (dh.lo>0 if positive else dh.hi<0)
        f,_,_,g,_,_=values(z)
        intercepts.append((f+t*g-s*z).hi)
    upper=max(intercepts)+s*a-t*Interval(HALF)
    # Raise x a tiny amount to verify clean feasibility unambiguously.
    low=Interval(X.hi)
    high=Interval(y)
    weight=(a-low)/(high-low)
    fx,_,_,gx,_,_=values(low)
    fy,_,_,gy,_,_=values(high)
    clean=(1-weight)*gx+weight*gy
    lower=(1-weight)*fx+weight*fy
    assert clean.lo>=HALF and 0<lower.lo<=upper.hi
    assert upper.hi-lower.lo<D('1e-25')
    # Upper bound on the Stam-Pinsker term without decimal square roots.
    eps=D('3.553e-12')
    assert F(eps)**2>=F(K*(K-1),4*(N-1)*(N-K+1))
    # floor/ceiling interpolation for fixed budgets and at finite maximal P
    err=Interval(eps)+Interval(K)/N
    out=dict(known=1,star=R.report(),share=total.report(),
             any_Q=best.report(),any_P=best_clean.report(),
             balanced_Q=fair.report(),balanced_P=pmax.report(),
             fixed_total_j=winner,fixed_total_Q=options[winner].report(),
             half_Q=[str(lower.lo),str(upper.hi)],half_P=clean.report(),
             half_high_fraction=weight.report(),epsilon_upper=str(eps),
             finite_half_upper=str((upper+(1+Interval(t))*eps).hi),
             finite_fixed_error=str(err.hi))
    return out


def evaluate(witness=None):
    with localcontext() as ctx:
        ctx.prec=PREC
        cert=proposal() if witness is None else witness
        return dict(universe=N,groups=L,group_size=2,messages=M,
                    alpha=str(ALPHA),certificate=cert,results=verify(cert))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).with_name('unknown.json'))
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if args.verify:
        data=json.loads(args.out.read_text())
        if evaluate(data['certificate'])!=data:
            raise ArithmeticError('Inconsistent saved certificate')
    else:
        data=evaluate()
        args.out.write_text(json.dumps(data,indent=2)+'\n')
    for key,val in data['results'].items():
        print(key,tuple(float(v) for v in val) if isinstance(val,list) else val)


if __name__=='__main__':
    main()
