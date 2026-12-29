"""Exhaustive S30e checks over small sets and exact minimax risks for S30c."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from fractions import Fraction
from itertools import combinations,combinations_with_replacement,product
import math

from . import balance as b
from .pilot import HERE,fixed_file


def proposals(groups,r):
    return [s for s in combinations(range(len(groups)),r)
            if len({groups[x] for x in s})==r]


def hall(mask,h):
    s=mask
    k=mask.bit_count()
    while s:
        if k*h[s]<s.bit_count()*h[mask]:
            return False
        s=(s-1)&mask
    return True


@lru_cache(maxsize=16384)
def check_flow(profile,r):
    d,v=zip(*profile)
    out=b.flow(d,v,r)
    return out is not None


def verify_small():
    report=Counter()
    for g in range(2,5):
        for sizes in product(range(1,4),repeat=g):
            n=sum(sizes)
            if n>9:
                continue
            groups=tuple(i for i,z in enumerate(sizes) for _ in range(z))
            ok=max(sizes)-min(sizes)<=1
            for r in range(2,g+1):
                report["spaces"]+=1
                offers=proposals(groups,r)
                bits=[sum(1<<x for x in offer) for offer in offers]
                assert len(offers)==b.elementary(sizes,r)
                h=[sum(bool(t&s) for s in bits) for t in range(1<<n)]
                universal=True
                for mask in range(1,1<<n):
                    report["filters"]+=1
                    valid=tuple(bool(mask&(1<<i)) for i in range(n))
                    d,v=b.group_sizes(groups,valid)
                    assert d==sizes
                    assert h[mask]==sum(w for _,w in b.buckets(d,v,r))
                    possible=hall(mask,h)
                    assert possible==check_flow(tuple(sorted(zip(d,v))),r)
                    if not possible:
                        universal=False
                        report["infeasible"]+=1
                    if not ok:
                        continue
                    assert possible
                    report["verified_exact"]+=1
                    plan=b.Selector(groups,valid)
                    totals=[0]*n
                    denominator=math.lcm(*(j*(j-1) for j in range(2,r+1)))*sum(v)
                    for offer,bit in zip(offers,bits,strict=True):
                        weights=plan.weights(offer)
                        report["offers_checked"]+=1
                        assert bool(mask&bit)==bool(weights)
                        if not weights:
                            continue
                        mass=sum(w for _,w in weights)
                        assert mass>0 and denominator%mass==0
                        for x,w in weights:
                            assert valid[x] and x in offer and w>=0
                            totals[x]+=w*(denominator//mass)
                    assert totals==[(h[mask]*denominator//sum(v) if u else 0) for u in valid]
                assert universal==ok
                report["universal"]+=int(universal)
    report["nonisomorphic_flows"]=check_flow.cache_info().currsize
    return dict(report)


def exact_risks(v,d):
    """TV and relative excess collisions via integer masses in units of 1/6."""
    k=sum(v)
    g=len(v)
    if not 0<k<=g*d or max(v)>d or min(v)<0 or g<3:
        raise ValueError("Need a nonempty profile")
    sq=sum(a*a for a in v)
    total=math.comb(g-1,2)*d*d
    weights=[]
    for z in v:
        y=k-z
        twice_pairs=y*y-(sq-z*z)
        weights.append(6*total-3*(g-2)*d*y+twice_pairs)
    a=sum(z*w for z,w in zip(v,weights,strict=True))
    # Verify the success mass separately through group complement counts.
    assert a==6*(math.comb(g,3)*d**3-b.elementary((d-z for z in v),3))
    tv=Fraction(sum(z*abs(k*w-a) for z,w in zip(v,weights,strict=True)),2*k*a)
    rel=Fraction(k*sum(z*w*w for z,w in zip(v,weights,strict=True)),a*a)-1
    return tv,rel


def worst(g,d):
    largest=[Fraction(-1),Fraction(-1)]
    params=[None,None]
    count=0
    for v in combinations_with_replacement(range(d+1),g):
        if not sum(v):
            continue
        count+=1
        for j,risk in enumerate(exact_risks(v,d)):
            if risk>largest[j]:
                largest[j]=risk
                params[j]=tuple(reversed(v))
    assert count==math.comb(g+d,d)-1
    result=dict(groups=g,size=d,profiles=count)
    for name,value,witness in zip(("tv","relative_excess"),largest,params,strict=True):
        result[name]=dict(exact=str(value),value=float(value),profile=witness)
    return result


if __name__=="__main__":
    report=dict(small=verify_small(),risks=[worst(13,d) for d in (3,5)])
    print(report)
    fixed_file(HERE/"balance_check.json",report)
