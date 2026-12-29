"""S15 finite inequality certificate. Only the standard Python library is needed.

Decimal.exp and Decimal.ln use correct nearest rounding. Pad by one unit in
the last place. All other interval endpoints use outward rounding. Floating
point only proposes the point of a tangent, whose validity holds everywhere.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal as D, Context, ROUND_CEILING, ROUND_FLOOR
import json
from math import expm1, factorial, log

LO = Context(prec=32,rounding=ROUND_FLOOR)
HI = Context(prec=32,rounding=ROUND_CEILING)


@dataclass(frozen=True)
class B:
    lo: D
    hi: D

    def __init__(self,x,y=None):
        if isinstance(x,B):
            assert y is None
            left,right = x.lo,x.hi
        else:
            assert not isinstance(x,float) and not isinstance(y,float)
            left,right = D(x),D(y if y is not None else x)
        assert left <= right
        object.__setattr__(self,"lo",left)
        object.__setattr__(self,"hi",right)

    def __neg__(self):
        return B(self.hi.copy_negate(),self.lo.copy_negate())

    def __add__(self,x):
        x = B(x)
        return B(LO.add(self.lo,x.lo),HI.add(self.hi,x.hi))

    __radd__ = __add__

    def __sub__(self,x):
        return self + (-B(x))

    def __rsub__(self,x):
        return -self + B(x)

    def __mul__(self,x):
        x = B(x)
        if self.lo>=0 and x.lo>=0:
            return B(LO.multiply(self.lo,x.lo),HI.multiply(self.hi,x.hi))
        pairs = [(u,v) for u in (self.lo,self.hi) for v in (x.lo,x.hi)]
        return B(min(LO.multiply(*p) for p in pairs),max(HI.multiply(*p) for p in pairs))

    __rmul__ = __mul__

    def inverse(self):
        assert self.lo>0
        return B(LO.divide(D(1),self.hi),HI.divide(D(1),self.lo))

    def __truediv__(self,x):
        return self * B(x).inverse()

    def __rtruediv__(self,x):
        return self.inverse() * B(x)

    def exp(self):
        return B(LO.next_minus(LO.exp(self.lo)),HI.next_plus(HI.exp(self.hi)))

    def ln(self):
        assert self.lo>0
        return B(LO.next_minus(LO.ln(self.lo)),HI.next_plus(HI.ln(self.hi)))

    def bounds(self):
        return [str(self.lo),str(self.hi)]


def max_phi(z,m):
    """Upper bound on max_{m<=r<=1} 1+r(exp(z)-1)-exp(r*z), fixed z."""
    if z==0:
        return D(0)
    # This point may be replaced by any real number in [0,1].
    v = float(z)
    proposal = .5 if abs(v)<1e-6 else log(expm1(v)/v)/v
    r = B(max(m.lo,min(D(1),D(str(proposal)))))
    z = B(z)
    slope = z.exp()-1
    base = (r*z).exp()
    return max((1+t*slope-base*(1+(t-r)*z)).hi for t in (m,B(1)))


def small_endpoint(m,A,step=500):
    """Uniform bound when m <= max q_i <= A. Split at the common crossing u=2."""
    m,A = B(m),B(A)
    assert 0<=m.lo<A.lo<1 and step%100==0
    delta = B("0.01")
    stop = B(10)
    total = delta*delta/16 + (-stop).exp()/stop
    c = (1-(-2*A).exp())/2
    for j in range(step//100,10*step):
        left,right = B(j)/step,B(j+1)/step
        if j<2*step:
            # z(u) >= 0. Overestimate the linear and logarithmic terms separately.
            z = (right + (1-c*left).ln()/A).hi
            assert z>=0
            phi = max_phi(z,m)
        else:
            # z(u) <= 0. Past the cut use the exact supremum 1-m.
            rest = 1-c*right
            if rest.lo <= 0:
                phi = (1-m).hi
            else:
                z = (left + rest.ln()/A).lo
                assert z<=0
                phi = max_phi(z,m)
        total += (-left).exp()*phi/left/step
    return total.hi


def large_anchor(n=4096):
    """Interval evaluation at one point of the strictly concave large-mass curve."""
    a = B("0.65020330857")
    b = 1-a
    x = B("0.93295518364","0.93295518367")
    for x0,direction in ((x.lo,1),(x.hi,-1)):
        residual = 1-(-B(x0)).exp()-a*x0
        assert (direction*residual).lo>0

    # Binet's expansion with the first omitted negative term as a lower bound.
    def digamma_large(t):
        return t.ln()-1/(2*t)-B(0,1)/(12*t*t)

    gamma = sum(1/B(i) for i in range(1,n)) - digamma_large(B(n))
    w = 1+1/a
    y = w+n
    steps = [1/(w+j) for j in range(n)]
    psi = digamma_large(y)-sum(steps)
    # Monotone integral bounds for the trigamma tail.
    psi1 = sum(v*v for v in steps) + 1/y + B(0,1)/(y*y)
    # E1(x) = -gamma - ln x + alternating series, here 0<x<1.
    series = B(0)
    v = B(1)
    for k in range(1,21):
        v *= x
        series += (-1)**(k+1)*v/(k*factorial(k))
    series += B(0,1)*v*x/(21*factorial(21))
    val = a - gamma - b*x.ln() + series - a*psi + b*b.ln()
    derivative = (x/b).ln()-1-psi+psi1/a
    upper = val+derivative*(B("0.53",1)-a)
    return dict(a=str(a.lo),x=x.bounds(),value=val.bounds(),slope=derivative.bounds(),
                tangent_upper=str(upper.hi))


def main():
    intervals = [("0",".3"),(".3",".4"),(".4",".5"),(".5",".53")]
    certificate = {f"{m}..{A}":str(small_endpoint(m,A)) for m,A in intervals}
    largest = max(map(D,certificate.values()))
    large = large_anchor()
    print(json.dumps(dict(small=certificate,large=large),indent=2))
    assert largest<D("0.0142")<D("0.01425774")<D(large["value"][0])
    assert D(large["tangent_upper"])<D("0.01425777")


if __name__ == "__main__":
    main()
