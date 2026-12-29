"""Independent audit of mixed F6 and F5 using incidences of unordered sets."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations,product
import json
from math import comb
from pathlib import Path
from struct import pack
import sys

from research.geo_fuzzy_opt import mixed
from .balanced import SHAPES


def part(n,shown,retained,shared):
    """Count pairs by number in the observation and number in the disclosure.

    Partition one hemisphere into four cells by membership in the original
    and in the observation. Draw an unordered pair, not a rival first.
    """
    cells=(retained,2-retained,shown-retained,n-2-shown+retained)
    counts=Counter()
    for i,j in combinations(range(4),2):
        multiplicity=cells[i]*cells[j]
        if (i<2)+(j<2)==shared:
            counts[(i%2==0)+(j%2==0)]+=multiplicity
    for i,v in enumerate(cells):
        if 2*(i<2)==shared:
            counts[2*(i%2==0)]+=comb(v,2)
    return counts


def incidence(n,s,a,z,i,j):
    """Accepted sets with 0, N or S shared points in one observation."""
    out=[]
    k=max(3,a+z-1)
    for u,v in ((0,0),(1,0),(0,1)):
        left=part(n,a,i,u)
        right=part(s,z,j,v)
        out.append(sum(c*d for x,c in left.items() for y,d in right.items() if x+y>=k))
    return tuple(out)


def card(q,r):
    return comb(q,2)*comb(r,2),2*q*comb(r,2),2*r*comb(q,2)


def normalized(scores,counts):
    return tuple(Fraction(t,n) for t,n in zip(scores,counts,strict=True))


def lower(n,s,m):
    """Double count the relation between the three edit orbits and rivals.

    For a uniformly random observation of a fixed orbit, the fraction of
    accepted rival sets also equals the chance of hitting any fixed rival
    in the corresponding orbit, by symmetry within the four cells.
    """
    q,r=n-2,s-2
    d=(q+2)*(r-1)+4*q
    weights=q*(r-3),2*(r-1),6*q
    assert sum(weights)==d
    cases=[incidence(n,s,1,3,i,j) for i,j in ((0,0),(1,0),(0,1))]
    hit=normalized([sum(w*row[k] for w,row in zip(weights,cases,strict=True))
                    for k in range(3)],card(q,r))
    assert len(set(hit))==1 and hit[0]==Fraction(12,r)
    return hit[0]*(m-1)/d


def degrees(bits,colors,vertices,reference):
    p=mixed.PARAMS[bits]
    rows,_=mixed.component(bits,colors,vertices)
    assert len(rows)==p.messages
    north,south=Counter(),Counter()
    seen=set()
    h=sha256()
    for row in rows:
        a,b,x,y=row
        assert 0<=a<b<p.north and 0<=x<p.south and 0<=y<p.south and x!=y
        h.update(pack("<4H",*row))
        coords=(a,b,x+p.north,y+p.north)
        for i,j in combinations(sorted(coords),2):
            index=(p.north+p.south)*i+j
            assert index not in seen
            seen.add(index)
        north.update(row[:2])
        south.update(row[2:])
    assert h.hexdigest()==reference[f"{colors},{vertices}"]["sha256"]
    # Ordered slots, then an independent fair flip in each group.
    x=Fraction(sum(north[i]+north[j]-2 for i,j,_,_ in rows),2*p.messages)
    y=Fraction(sum(south[i]+south[j]-2 for _,_,i,j in rows),2*p.messages)
    return x,y


def exposures(n,s,m,x,y):
    # Three aggregate competitor counts, not a separate charge per role.
    return normalized((m-1-2*x-2*y,2*x,2*y),card(n-2,s-2))


def verify(bits,reference):
    p=mixed.PARAMS[bits]
    n,s,m=p.north,p.south,p.messages
    q,r=n-2,s-2
    omega=comb(n,2)*comb(s,2)
    legal=sum(card(q,r))
    regular=Fraction(m,omega)
    goal=lower(n,s,m)
    assert goal==Fraction(reference["minimax"]["exact"])
    soft_goal=Fraction(m-1,legal)
    assert soft_goal==Fraction(reference["soft"]["per_set"]["exact"])
    joint={(i,j):degrees(bits,colors,vertices,reference["components"])
           for i,colors in enumerate(p.colors) for j,vertices in enumerate(p.vertices)}
    out=dict(legal=legal,all=omega,combined_ratio=str(soft_goal/regular))
    for soft in (False,True):
        a,b=mixed.weights(bits,soft=soft)
        assert 0<=a<=1 and 0<=b<=1
        x=y=Fraction()
        for (i,j),(u,v) in joint.items():
            w=(a,1-a)[i]*(b,1-b)[j]
            x+=w*u
            y+=w*v
        source=reference["soft"] if soft else reference
        assert x==Fraction(source["X"]["exact"]) and y==Fraction(source["Y"]["exact"])
        rate=exposures(n,s,m,x,y)
        worst={}
        for A,B in SHAPES:
            samples=[]
            for i,j in product(range(min(A,2)+1),range(min(B,2)+1)):
                freq=incidence(n,s,A,B,i,j)
                risk=sum(u*v for u,v in zip(freq,rate,strict=True))
                samples.append(risk)
                if i+j>=max(3,A+B-1):
                    assert risk==0
            name=f"{A},{B}"
            worst[name]=max(samples)
            if not soft:
                assert worst[name]==Fraction(source["profiles"][name]["risk"]["exact"])
        if soft:
            assert rate==(soft_goal,)*3 and max(rate)<regular
        else:
            assert max(worst.values())==goal
        out["F5mix" if soft else "F6"]=dict(X=str(x),Y=str(y),rate=list(map(str,rate)),
                  ratio=str(max(rate)/regular),peaks={k:str(v) for k,v in worst.items()},
                  max=str(max(worst.values())))
    return out


if __name__=="__main__":
    root=Path(__file__).parents[1]
    ref=json.loads((root/"geo_fuzzy_opt/general.json").read_bytes())
    summary={bits:verify(bits,ref[str(bits)]) for bits in (8,16)}
    Path(sys.argv[1]).write_text(json.dumps(summary,indent=2)+"\n")
    for bits,record in summary.items():
        print(bits,record["F6"]["max"],record["F5mix"]["max"],
              record["F5mix"]["rate"],record["combined_ratio"])
