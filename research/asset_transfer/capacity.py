"""Count paths by the first check symbols; no actual selection is done here."""
from __future__ import annotations

import argparse
from fractions import Fraction
from functools import lru_cache
from math import ceil, log2, prod
import json
from pathlib import Path
import numpy as np

from research.word_payload.pilot import SEEDS
from wassermark.sentence_payload import AlignedSentencePayload
from .data import material, fingerprint, DIGEST

LENGTHS=(12,16,20,24)
METHODS=("all","strict","pair")


def make_reader(seed):
    key=np.random.default_rng([72819,seed]).bytes(39)
    return AlignedSentencePayload(key[:38], protection="one",alpha=.001)


def choices(group,reader,name):
    out=[]
    for item in group:
        row={}
        for s in item[name]:
            row.setdefault(reader.symbol(s),s)
        out.append(row)
    return out


def masses(reader,candidates):
    if len(candidates)>32 or reader.t!=1:
        raise ValueError("distinct positions and one correction required")
    total=prod(map(len,candidates))
    # Python arbitrary-precision integers if the combinatorial count might overflow.
    typ=np.int64 if total<1<<63 else object
    a=np.zeros(1<<reader.header,dtype=typ)
    a[0]=1
    x=np.arange(len(a))
    for j,row in enumerate(candidates):
        nxt=np.zeros_like(a)
        for z in row:
            nxt+=a[x^(reader.column(j,z)&reader.tag)]
        a=nxt
    assert int(a.sum())==total
    return a


def legacy_bounds(n,d,f,M):
    """Reproduce the two historical forecasts, including their short-rank mismatch."""
    q=1<<(d-f)
    # First f linear functionals are independent for at least 2 positions.
    if n<2 or 5*n<d:
        return 0.,0.
    # Stable one minus product, including very small rank failure probabilities.
    bad=0.
    for j in range(f,d):
        bad+=(1.-bad)*2.**(j-5*n)
    return max(0.,M/(M+q-1)-bad),min(1.,M/q)


@lru_cache(maxsize=256)
def full_rank(s,rows):
    """Probability that independent binary rows span all requested checks."""
    if rows > s:
        return Fraction(0)
    return prod((1-Fraction(1,1 << (s-j)) for j in range(rows)),start=Fraction(1))


@lru_cache(maxsize=256)
def affine_image(s,b,k):
    """E[2**(rank-b)] for a fixed k-space and a uniform full-rank b by s map."""
    if not (0 <= k <= s and 0 <= b <= s):
        raise ValueError("invalid subspace dimensions")
    mass = {0: Fraction(1)}
    for j in range(k):
        nxt = {}
        for r,p in mass.items():
            stay = Fraction((1 << (s-b+r))-(1 << j),(1 << s)-(1 << j))
            if stay:
                nxt[r] = nxt.get(r,0) + p*stay
            if stay != 1:
                nxt[r+1] = nxt.get(r+1,0) + p*(1-stay)
        mass = nxt
    return sum(p*Fraction(1,1 << (b-r)) for r,p in mass.items())


def conditional_bounds(s,b,M,*,affine=False):
    """Exact rational bounds conditional on a full-rank binary projection."""
    if not 0 <= b <= s or not 0 <= M <= (1 << s):
        raise ValueError("inconsistent projected set")
    if not M:
        return Fraction(0),Fraction(0)
    if affine:
        if M & (M-1):
            raise ValueError("a nonempty binary affine set has power-of-two size")
        prob = affine_image(s,b,M.bit_length()-1)
        return prob,prob
    mu = Fraction(M,1 << b)
    if M == 1:
        return mu,mu
    # Size-biased first and second factorial moments of the other matches.
    u = Fraction((M-1)*((1 << (s-b))-1),(1 << s)-1)
    v = (Fraction((M-2)*((1 << (s-b))-2),(1 << s)-2)
         if M > 2 and b < s else Fraction(0))
    k = int(1+u)
    low = mu*(2*k-u)/(k*(k+1))
    j = 1+ceil(v)
    high = mu*(1-u*(2*j-1-v)/(j*(j+1)))
    return low,min(Fraction(1),high)


def bounds(n,d,f,M,*,required=37,affine=False):
    """Reviewed S10 bounds. Even the short output must pass rank D."""
    if not 0 <= f <= d <= required or n < 0 or M < 0:
        raise ValueError("invalid length, count, or check widths")
    if n < 2 or 5*n < required:
        return 0.,0.
    rank = full_rank(5*n-f,required-f)
    lo,hi = conditional_bounds(5*n-f,d-f,int(M),affine=affine)
    return float(rank*lo),float(rank*hi)


def run(root,out,split,legacy=False):
    items=material(root,split)
    result=dict(source=DIGEST[split],ids=fingerprint(items),eligible=len(items),results=[])
    if not legacy:
        result["forecast_version"] = "conditioned-v2"
    print(split,len(items),result["ids"],flush=True)
    for n in LENGTHS:
        blocks=[items[i:i+n] for i in range(0,len(items)-n+1,n)]
        for method in METHODS:
            rows=[]
            for seed in SEEDS:
                r=make_reader(seed)
                for j,block in enumerate(blocks):
                    opts=choices(block,r,method)
                    count=prod(map(len,opts))
                    w=masses(r,opts)
                    M=int(w[r._offset&r.tag])
                    def forecast(width):
                        if legacy:
                            return legacy_bounds(n,width,r.header,M)
                        return bounds(n,width,r.header,M,required=r.long,affine=method=="pair")
                    rows.append(dict(seed=seed,block=j,log2=log2(count),M=M,
                          mean_unique=float(np.mean(list(map(len,opts)))),
                          byte=forecast(r.short),pair=forecast(r.long),
                          full_rank=r.supports(n)))
            data=dict(n=n,method=method,blocks=len(blocks),tail=len(items)-n*len(blocks),
                mean_unique=float(np.mean([z["mean_unique"] for z in rows])),
                log2=float(np.mean([z["log2"] for z in rows])),
                byte=np.mean([z["byte"] for z in rows],axis=0).tolist(),
                pair=np.mean([z["pair"] for z in rows],axis=0).tolist(),
                full=sum(z["full_rank"] for z in rows),rows=rows)
            result["results"].append(data)
            print(n,method,len(blocks),*[round(v,5) for v in (data["mean_unique"],data["log2"],
                *data["byte"],*data["pair"])],flush=True)
    sel={z["method"]:z for z in result["results"] if z["n"]==20}
    result["gate"]=sel["all"]["pair"][0]>=.5 and sel["pair"]["pair"][1]<=.10
    print("gate",result["gate"])
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--split",choices=tuple(DIGEST),default="validation")
    p.add_argument("--legacy",action="store_true",help="replay the historical forecasts only")
    run(**vars(p.parse_args()))
