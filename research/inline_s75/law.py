"""Finite-volume calculations for a family of permitted interventions."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from math import comb, expm1, lgamma, log, log1p, sqrt


def costs(groups, budget):
    """Truncated generating polynomial. No probabilistic approximation."""
    counts = Counter({0:1})
    for row in groups:
        nxt = Counter()
        for delta, mult in Counter(row).items():
            if delta < 0:
                raise ValueError("nonnegative edits required")
            for base, n in counts.items():
                if base+delta <= budget:
                    nxt[base+delta] += mult*n
        counts = nxt
    return counts


def degrees(side, other, budget):
    hist = Counter()
    for d, n in side.items():
        degree = sum(m for w,m in other.items() if w+d<=budget)
        if degree:
            hist[degree] += n
    return hist


def split(groups,budget):
    """Choose one cut without inspecting any random table."""
    if len(groups) < 2:
        raise ValueError("at least two sentences")
    best = None
    for cut in range(1,len(groups)):
        prefix, suffix = costs(groups[:cut],budget), costs(groups[cut:],budget)
        left = degrees(prefix,suffix,budget)
        right = degrees(suffix,prefix,budget)
        n = sum(k*v for k,v in left.items())
        if not n:
            raise ValueError("empty grid")
        assert n==sum(k*v for k,v in right.items())
        c = sum(v*comb(k,2) for hist in (left,right) for k,v in hist.items())
        a,b = sum(left.values()),sum(right.values())
        priority = (a+b,c,cut)
        if best is None or priority < best[0]:
            best = priority,dict(cut=cut,a=a,b=b,n=n,c=c)
    return best[1]


def bounds(p,a,b,n,c,cut=None):
    if min(a,b,n)<1 or p<2 or not 0<=c<=comb(n,2):
        raise ValueError("invalid graph counts")
    d = a+b-2
    delta = c/p + (comb(n,2)-c)/(p*p)
    lam = (log(p)-lgamma(p)/(p-1))/p
    lower0 = n/(n+p-1)
    lower = max(lower0,-expm1(-lam*n)*max(0.,1-delta/n))
    upper = min(1.,n/p)
    if 4*d<=p:
        x = 2/(p+sqrt(p*p-4*d*p))
        upper = min(upper,-expm1(n*log1p(-x)))
    return dict(lower=lower,upper=upper,basic=lower0,ideal_independent=-expm1(n*log1p(-1/p)))


def kernel(p,r,k):
    """Exact conditional law via k sequential hypergeometric updates."""
    if not (p>=1 and 0<=r<=p and k>=0):
        raise ValueError("invalid hypergeometric parameters")
    ways = Counter({0:1})
    for _ in range(k):
        nxt = Counter()
        for u,w in ways.items():
            for v in range(max(0,r-u),min(p-u,r)+1):
                nxt[u+v] += w*comb(p-u,v)*comb(u,r-v)
        ways = nxt
    den = comb(p,r)**k
    assert sum(ways.values())==den
    return {s:Fraction(w,den) for s,w in ways.items()}


def rectangle(p,widths):
    sizes = {1:Fraction(1)}
    for k in widths:
        nxt = Counter()
        for r,v in sizes.items():
            for s,q in kernel(p,r,k).items():
                nxt[s] += v*q
        sizes = dict(nxt)
    return sizes


def census(p,widths):
    graph = split([[0]*k for k in widths],0)
    return dict(widths=widths,**graph,**bounds(p,**graph))


def mass_floor(p,widths,scale):
    """Pointwise lower integer masses. Truncation only loses probability."""
    sizes = Counter({1:scale})
    for k in widths:
        if k<1 or k*max(sizes)>p:
            raise ValueError("use a smaller half rectangle")
        nxt = Counter()
        for r,v in sizes.items():
            den = comb(p,r)
            union = Counter({r:v})
            for _ in range(k-1):
                layer = Counter()
                for u,w in union.items():
                    ways = comb(p-u,r)
                    for overlap in range(min(r,u)+1):
                        z = w*ways//den
                        if z:
                            layer[u+r-overlap] += z
                        num = (u-overlap)*(r-overlap)
                        div = (overlap+1)*(p-u-r+overlap+1)
                        if not z and num <= div:
                            # This and every successive floored term vanish.
                            break
                        ways = ways*num//div
                union = layer
            nxt.update(union)
        sizes = nxt
    return sizes


def certificate(p,left,right,scale=10**22):
    """Rigorous enclosure in integer units of 1/scale for the ideal table law."""
    if not left or not right or scale<1:
        raise ValueError("nonempty sides and positive scale required")
    x = mass_floor(p,left,scale)
    backwards = tuple(reversed(right))
    y = x if tuple(left)==backwards else mass_floor(p,backwards,scale)
    hits = misses = 0
    for b,wb in y.items():
        z = scale
        for a in range(1,max(x,default=0)+1):
            z = z*max(0,p-a+1-b)//(p-a+1)
            if a in x:
                hits += x[a]*wb*max(0,scale-z-a)
                misses += x[a]*wb*z
    return dict(numerator_low=hits//(scale*scale),
                numerator_high=scale-misses//(scale*scale),denominator=scale)
