"""Finite conditional risk for every admitted observation, S29 and S31-F4."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations,product
import json
from math import comb
from pathlib import Path
import sys

from wassermark import cities as c, balanced_cities as b

from .active import display


SHAPES=((1,2),(2,1),(1,3),(3,1),(2,2),(2,3),(3,2))


def schedules(mode):
    n,sz,m,_=c.TABLES[mode]
    a,s=n//2,sz//2
    h=(m+s-1)//s
    D=b.PARAMS[mode][0]
    for u,v in combinations(range(1,D),2):
        try:
            b._schedule(a,s,h,D,u,v)
        except ValueError:
            continue
        yield D,u,v


def hyper(n,s,a,z,p,q,k):
    """Probability of at least k visible names in draws of p and q."""
    top=sum(comb(a,i)*comb(n-a,p-i)*comb(z,j)*comb(s-z,q-j)
            for i,j in product(range(p+1),range(q+1)) if i+j>=k)
    return Fraction(top,comb(n,p)*comb(s,q))


def coefficients(n,s,m,a,z,visible):
    """Affine expression: constant + dot(excess degrees, coefficients)."""
    i,j=sum(visible[:2]),sum(visible[2:])
    if i>a or j>z or a-i>n-2 or z-j>s-2:
        return None
    k=max(3,a+z-1)
    if i+j>=k:
        return Fraction(0),(Fraction(0),)*4
    args=n-2,s-2,a-i,z-j
    base=hyper(*args,2,2,k)
    delta=tuple(hyper(*args,2-(pos<2),2-(pos>=2),k-int(seen))-base
                for pos,seen in enumerate(visible))
    return (m-1)*base,delta


def evaluate(coeff,excess):
    base,delta=coeff
    return base+sum(k*d for k,d in zip(excess,delta,strict=True))


def lower(n,s,m):
    """Three cases on the maximum excess degrees. All use shape (1,3)."""
    nn=(2*m-1)//n
    ss=(2*m-1)//s
    q,r=n-2,s-2
    P=Fraction(4,q*r*(r-1))
    # If some north degree exceeds its minimum possible maximum, keep it.
    more_n=Fraction(3*(nn+1),comb(r,2))
    # If north is minimal but south is not, keep a maximum south position.
    more_s=P*((m-1)+(ss+1)*(r-3)-nn)
    # Otherwise use four previously unseen names.
    balanced=3*P*((m-1)-nn-2*ss)
    return dict(high_north=more_n,high_south=more_s,low_both=balanced)


def table(profile,mode):
    n,s,m,_=c.TABLES[mode]
    start=c.OFFSETS[mode]
    all_positions=[profile.positions(mode,i) for i in range(m)]
    degree=Counter(x for q in all_positions for x in q)
    # Group equal degree tuples. Swapping the two elements within one role
    # permutes the masks, so remembering the original order is sufficient.
    first={}
    for slot,q in enumerate(all_positions):
        ex=tuple(degree[x]-1 for x in q)
        first.setdefault(ex,slot)
    shapes={}
    for a,z in SHAPES:
        key=f"{a},{z}"
        k=max(3,a+z-1)
        ordinary=m*hyper(n,s,a,z,2,2,k)
        assert float(ordinary)<=c.price(mode,a,z)<.001
        best=None
        checked=0
        for visible in product((0,1),repeat=4):
            cf=coefficients(n,s,m,a,z,visible)
            if cf is None:
                continue
            checked+=1
            # Integer arithmetic after multiplying by the common denominator
            # is unnecessary: both tables have few distinct degree vectors.
            score,ex=max((evaluate(cf,ex),ex) for ex in first)
            if best is None or score>best[0]:
                best=score,dict(mask=visible,slot=first[ex],excess=ex,risk=display(score))
        shapes[key]=dict(ordinary=display(ordinary),checked=checked,worst=best[1])
    top=max(shapes,key=lambda key:shapes[key]["worst"]["risk"]["p"])
    peak=shapes[top]["worst"]["risk"]
    same=Fraction(peak["numerator"],peak["denominator"])
    alternate=max(m_ * hyper(n_,s_,a,z,2,2,max(3,a+z-1))
                  for j,(n_,s_,m_,_) in enumerate(c.TABLES) if mode!=j for a,z in SHAPES)
    result=dict(north=dict(Counter(degree[x] for x in range(start,start+n))),
                south=dict(Counter(degree[x] for x in range(start+n,start+n+s))),
                distinct=len(first),shapes=shapes,peak_shape=top,same_mode=peak,
                other_mode=display(alternate),worst=display(max(same,alternate)))
    if mode:
        low=lower(n,s,m)
        l=min(low.values())
        assert 0<l<=same
        result.update(cases={k:display(v) for k,v in low.items()},same_lower=display(l),
                      relative_gap=display(same/l-1),
                      global_lower=display(max(l,alternate)),
                      global_gap=display(max(same,alternate)/max(l,alternate)-1))
    return result


def proof():
    result={}
    for mode in (0,1,2):
        params=next(schedules(mode)) if mode else None
        assert params==b.PARAMS[mode]
        initial=table(c,mode)
        new=table(b,mode)
        result[8*mode]=dict(s29=initial,balanced=new,params=params)
        print(mode,params,initial["same_mode"],new["same_mode"],new["worst"],new.get("relative_gap"))
    return result


if __name__=="__main__":
    Path(sys.argv[1]).write_text(json.dumps(proof(),indent=2,allow_nan=False)+"\n")
