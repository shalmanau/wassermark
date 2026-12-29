"""S63-C2 finite prefix guard and exact checks for the binary64 labels."""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
from fractions import Fraction as F
import json
import math
from pathlib import Path

from .archive import load_tokenizer
from .guard import HERE, PRICES, Slot, Policy, adjacent, evaluate, groups, optimize


def ratio(rmax):
    if type(rmax) is not int or rmax<1:
        raise ValueError("invalid maximum number of optional slots")
    for k in range(1,rmax+1):
        gap=rmax*(rmax+1)-k*(k+1)
        value=(k+math.sqrt(k*k+2*rmax*gap))/(2*rmax)
        if k<=value<=k+1:
            return value
    raise ArithmeticError("no root")


def thresholds(n,price,rmax=7):
    if not 1<=n<=rmax+1 or price<=0:
        raise ValueError("invalid group or price")
    rho=ratio(rmax)
    return [math.inf]+[price*max(1.,i/rho) for i in range(n-1,0,-1)]


def worst(n,price,*,safe=True):
    """Extremal laws: every realized left label gives the same hazard."""
    rmax=n-1
    t=thresholds(n,price,rmax) if safe else [math.inf]+[price*i for i in range(n-1,0,-1)]
    laws=[Slot(0,{"w0":1.},"w0",1.,True,"w0")]
    for j in range(1,n):
        if j*t[j]>1+1e-12:
            raise ValueError("not enough mass")
        q={f"w{i}":t[j] for i in range(j)}
        if j*t[j]<1.:
            q[f"w{j}"]=1.-j*t[j]
        laws.append(Slot(j,q,None,max(q.values()),True,"w0"))
    return laws,Policy(limits=t,prefix=True)


def rational_labels(slots):
    # Interpret every aggregated binary64 label mass as a dyadic number.
    # A possible tiny excess of the total mass above 1 is normalized explicitly.
    laws=[]
    n_scaled=0
    for s in slots:
        exact={w:F.from_float(v) for w,v in s.mass.items()}
        z=sum(exact.values(),F(0))
        if z>1:
            if z-1>F(1,10**12):
                raise ValueError("invalid input mass")
            exact={w:p/z for w,p in exact.items()}
            n_scaled+=1
        else:
            exact[None]=1-z
        laws.append(exact)
    return laws,n_scaled


def certificate(slots,price):
    """All reachable and potentially reachable left categories, by exact DP."""
    laws,n_scaled=rational_labels(slots)
    lam=F(str(price))
    n=len(slots)
    pairs=[F(0)]
    for j in range(1,n):
        pairs.append(sum((p*laws[j].get(w,0) for w,p in laws[j-1].items()
                          if w is not None and adjacent(slots,j)),F(0)))
    # cost-to-go for an optimal algorithm and for the simple h<=lambda*r rule
    opt={None:F(0)}
    simple={None:F(0)}
    zero=F(0)
    count=Counter(groups=1,optional=n-1,rescaled_slots=n_scaled)
    for j in range(n-1,-1,-1):
        r=n-j
        b=sum((p*opt.get(w,opt[None]) for w,p in laws[j].items()),zero)
        b0=sum((p*simple.get(w,simple[None]) for w,p in laws[j].items()),zero)
        if j==0:
            if b0<b or b0>b*(n)/2:
                raise ArithmeticError("invalid optimum or ratio")
            count['suboptimal_groups']=int(b0>b)
            count['exact_action_mismatch_groups']=int(count['different_decisions']>0)
            count['static_test_inconclusive_groups']=int(count['static_test_inconclusive']>0)
            return count,float(b),float(b0)
        upper=min(lam*k+sum(pairs[j+1:n-k],zero) for k in range(r))
        if not 0<=b<=upper<=lam*(r-1):
            raise ArithmeticError("invalid upper bracket")
        d=lam*r
        opt,simple={},{}
        for w in set(laws[j-1])|{None}:
            h=laws[j].get(w,zero) if w is not None and adjacent(slots,j) else zero
            opt[w]=min(d,b+h)
            simple[w]=b0+h if h<=d else d
            if laws[j-1].get(w,0)==0:
                continue
            count['states']+=1
            count['different_decisions']+=int(d-b < h <= d)
            count['static_test_inconclusive']+=int(d-upper < h <= d)
            count['near_boundary']+=int(min(abs(h-d),abs(h-d+b),abs(h-d+upper))<=F(1,10**12))
    raise AssertionError("unreachable")


def compare(root,model):
    tok=load_tokenizer(model)
    result={}
    for name,item,collection,doubles in groups(tok,root):
        group=result.setdefault(name,{})
        for price in PRICES:
            metrics=group.setdefault(str(price),dict(minimax=Counter(),certificate=Counter(),
                                                   optimal_loss=0.,simple_loss=0.))
            for slots in collection:
                c,optimal,simple=certificate(slots,price)
                metrics["certificate"].update(c)
                policy=Policy(limits=thresholds(len(slots),price),prefix=True)
                scores=evaluate(slots,price,policy,doubles)
                if scores["loss"]>ratio(7)*optimal+1.e-11 or scores["loss"]<optimal-1.e-11:
                    raise AssertionError("minimax loss bound")
                if abs(optimize(slots,price,prefix=True)[1]-optimal)>1.e-11:
                    raise AssertionError("rational vs floating-point optimum")
                metrics["minimax"].update(scores)
                metrics['optimal_loss']+=optimal
                metrics['simple_loss']+=simple
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('s49',type=Path)
    cli.add_argument('model',type=Path)
    cli.add_argument('--out',type=Path,default=HERE/'minimax.json')
    args=cli.parse_args()
    data=compare(args.s49,args.model)
    args.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    for key,group in data.items():
        for price,summary in group.items():
            print(key,price,json.dumps(summary))
