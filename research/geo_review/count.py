"""S29 finite checks. No city list or project encoder imported."""
from collections import Counter
from fractions import Fraction
from itertools import chain, combinations, product
import json
from math import comb, isqrt
from pathlib import Path

TABLES = ((48,24,1),(460,140,256),(2800,660,65536))
ORDER = ((2,2),(1,2),(2,1),(1,3),(3,1),(2,3),(3,2))


def prime(n):
    return n >= 2 and all(n%d for d in range(2,isqrt(n)+1))


def code(north, south, messages):
    s = next(a for a in range(2,south+1) if comb(a,2)>=messages)
    p = next(a for a in range(s+1,north+1) if prime(a) and 2*a-1<=north)
    # North banks [0,p), [p,2p-1), south cities start at 'north'.
    def word(u,v):
        return frozenset(((u+v)%p, p+(u*v)%p-1, north+u-1, north+v-1))
    words = [word(u,v) for u,v in combinations(range(1,s+1),2)][:messages]
    seen = set()
    for w in words:
        assert len(w)==4 and max(w)<north+south and min(w)>=0
        assert sum(i<north for i in w)==2
        for a,b in combinations(sorted(w),2):
            token = a*(north+south)+b
            assert token not in seen
            seen.add(token)
    assert len(seen)==6*messages
    return words,s,p


def charges(n,s):
    a,b = comb(n,2),comb(s,2)
    return {
        (2,2):Fraction(1+2*(n-2)+2*(s-2),a*b),
        (1,2):Fraction(2,n*b),
        (2,1):Fraction(2,s*a),
        (1,3):Fraction(6,n*b),
        (3,1):Fraction(6,s*a),
        (2,3):Fraction(3,a*b),
        (3,2):Fraction(3,a*b),
    }


def pairs(k):
    """Round-robin factorization into matchings, including odd k."""
    odd = k-1 if k%2==0 else k
    for j in range(odd):
        rows = [((j+i)%odd,(j-i)%odd) for i in range(1,(odd+1)//2)]
        if odd!=k:
            rows.append((odd,j))
        assert len(set(chain.from_iterable(rows)))==2*(k//2)
        yield rows


def erasure_code(n,s):
    assert n>=s
    a,b=list(pairs(n)),list(pairs(s))
    assert len(a)>=len(b)
    result = []
    for i,small in enumerate(b):
        for x,y in product(a[i],small):
            result.append(frozenset((*x,*(n+z for z in y))))
    assert len(result)==comb(s,2)*(n//2)
    return result


def perturb(x,universe,full):
    out={x}
    for v in x:
        y=x-{v}
        out.add(y)
        if full:
            out.update(y|{u} for u in universe)
    if full:
        out.update(x|{u} for u in universe)
    return out


def exhaustive(n,s,full):
    words=code(n,s,comb(s,2))[0] if full else erasure_code(n,s)
    seen=set()
    counts=Counter()
    for base in words:
        for y in perturb(base,range(n+s),full):
            assert y not in seen
            seen.add(y)
            a=sum(v<n for v in y)
            counts[a,len(y)-a]+=1
    price=charges(n,s)
    if not full:
        price={(2,2):Fraction(1,comb(n,2)*comb(s,2)),
               (1,2):price[1,2],(2,1):price[2,1]}
    assert set(counts)=={(a,b) for a,b in price if a<=n and b<=s}
    for (a,b), c in counts.items():
        assert Fraction(c,comb(n,a)*comb(s,b))==len(words)*price[a,b]
    return dict(north=n,south=s,words=len(words),tested=len(seen))


def check(n,s,m):
    _,used,p=code(n,s,m)
    costs=charges(n,s)
    assert set(costs)==set(ORDER)
    threshold=Fraction(1,1000)
    assert max(costs.values())*m <= threshold
    complete=comb(n,2)*comb(s,2)
    caps=dict(exact=complete, erase=comb(s,2)*(n//2), replace=comb(s,2))
    per=dict(exact=Fraction(1,complete), erase=max(costs[x] for x in ((1,2),(2,1))),
             replace=max(costs.values()))
    limits={k:min(caps[k],threshold//per[k]) for k in caps}
    _,maximum_s,maximum_p=code(n,s,limits["replace"])
    # Best [4,2] construction restricted to a single prime field and two fixed
    # non-overlapping intervals of that width in each hemisphere.
    field=max((p for p in range(3,s//2+1) if prime(p)),default=0)
    return dict(N=n,S=s,M=m,used_south=used,prime=p,distinct_pairs=6*m,capacity=caps,
                charged_limits=limits, maximum_s=maximum_s, maximum_p=maximum_p,
                prime_field_intervals=field**2,
                prices={str(a)+str(b):dict(exact=str(m*costs[a,b]),value=float(m*costs[a,b]))
                        for a,b in ORDER})


if __name__=="__main__":
    result=dict(single=[exhaustive(n,s,True) for n,s in ((5,2),(9,3),(9,4),(13,5),(13,6))],
                erasure=[exhaustive(n,s,False) for s in range(3,8) for n in range(s,s+3)],
                tables=[check(*row) for row in TABLES])
    Path(__file__).with_name("counts.json").write_text(json.dumps(result,indent=2)+"\n")
    for item in result["tables"]:
        print(item["M"],item["capacity"],item["charged_limits"],item["prime_field_intervals"])
    for kind in ("single","erasure"):
        print(kind,sum(t["tested"] for t in result[kind]))
