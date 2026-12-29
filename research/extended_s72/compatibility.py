"""Integer audit for public fact restrictions and post-issuance bounds."""

from fractions import Fraction
from functools import lru_cache
import json
from math import comb
from pathlib import Path
import sys

import numpy as np

from .channel import LEVELS, M, N
from .index import P,free_index,shell_counts
from .topics import totals,max_price


def price_percent(prob):
    # Round upwards to 8 places in percent units.
    v=-(-10_000_000_000*prob.numerator//prob.denominator)
    return f"{v//100_000_000}.{v%100_000_000:08d}"


def no_pairs(k,f):
    return sum((-1)**i*comb(f,i)*comb(N-2*i,k-2*i)
               for i in range(min(f,k//2)+1))


@lru_cache(maxsize=1)
def max_excluded():
    """All pairs of field labels reduce to (1,b), b=2..40."""
    worst={k:0 for k in LEVELS}
    for b in range(2,N+1):
        a=np.zeros((14,P,P),dtype=np.int64)
        a[0,0,0]=1
        for i in range(2,N+1):
            if i!=b:
                a[1:]+=np.roll(a[:-1],(i,i*i%P),(-2,-1))
        for k in LEVELS:
            assert int(a[k-2].sum())==comb(N-2,k-2)
            worst[k]=max(worst[k],int(a[k-2].max()))
    return worst


def deleted_bounds(k,r):
    """Coefficient bounds for removing r specific labels from the catalog."""
    dp=free_index(k).dp[0]
    v=k-r
    out=[]
    for upper in (False,True):
        bound=0
        for s in range(v+1):
            row=dp[v-s]
            count=int(row.max() if upper!=(s%2==1) else row.min())
            bound+=(-1)**s*comb(r+s-1,s)*count
        out.append(max(bound,0))
    assert out[0]*P**2<=comb(N-r,v)<=out[1]*P**2
    return tuple(out)


def H_hits(r,k,rho):
    h=1+k*(N-k)
    down=r*r
    up=(k-r)*(N-k-r)
    return down*rho[r-1]+(h-down-up)*rho[r]+up*(rho[r+1] if r<k else 0)


def summary(k):
    t,d=shell_counts(k)
    cells=free_index(k).counts
    v=comb(N,k)
    h=1+k*(N-k)
    l=LEVELS[k]*v//M
    rho=[Fraction((M-1)*comb(N-2*u,k-u)*d[u],
                  t[k]*comb(k,u)*comb(N-k,u)) for u in range(k+1)]
    assert sum(rho[u]*comb(k,u)*comb(N-k,u) for u in range(k+1))==M-1
    core=max(H_hits(r,k,rho) for r in range(k+1))
    survival=(LEVELS[k]-core)//max(rho)
    field=dict(minimum=int(cells.min()),maximum=int(cells.max()),
               peak_distance=rho.index(max(rho)),conditional_core=price_percent(core),
               conditional_max=price_percent(core+(l-h)*max(rho)),
               sufficient_extra=survival)
    chi=[Fraction(d[u],comb(N,u)*comb(N-u,u)) for u in range(k+1)]
    pair=[]
    for f in (1,2,3,4,20):
        legal=no_pairs(k,f)
        limit=LEVELS[k]*legal//M
        floor=int(cells.min())-f*max_excluded()[k]
        if 2<=f<=3:
            floor+=comb(f,2)*deleted_bounds(k,4)[0]
            if f==3:
                floor-=deleted_bounds(k,6)[1]
        data=dict(forbidden=f,legal=legal,limit=limit,
                  core_bound=price_percent(Fraction(M*h,legal)))
        if limit>=h and floor>=M:
            caps=[Fraction((M-1),floor-1)*w for w in chi]
            core_bound=max(H_hits(r,k,caps) for r in range(k+1))
            data.update(color_floor=floor,conditional_bound=price_percent(core_bound),
                        sufficient_extra=min(limit-h,(LEVELS[k]-core_bound)//max(caps)))
        pair.append(data)
    valid=sum(totals(k))
    assert valid==sum((-1)**j*comb(4,j)*comb(N-10*j,k) for j in range(5))
    # Fixing a common k-2 part leaves at most one pair per color.
    topic_floor=int(cells.min())-4*(comb(30,k-2)//comb(k,2))
    themes=dict(size=valid,limit=LEVELS[k]*valid//M,
                uniform=price_percent(Fraction(M*h,valid)),
                weighted=price_percent(max_price(k)),color_floor=topic_floor)
    return dict(field=field,pair_max=max_excluded()[k],excluded=pair,themes=themes)


def report():
    table=[dict(k=k,V=comb(N,k),H=1+k*(N-k),
                price=price_percent(Fraction(M*(1+k*(N-k)),comb(N,k))))
           for k in range(1,21)]
    return dict(table=table,levels={str(k):summary(k) for k in LEVELS})


if __name__=="__main__":
    result=report()
    out=Path(__file__).with_name("compatibility.json")
    if sys.argv[1:]==["--write"]:
        out.write_text(json.dumps(result,indent=2)+"\n")
    else:
        assert json.loads(out.read_text())==result
    print(result["levels"])

