"""S19c. Exact finite checks on a small alphabet, actual volumes and a copula."""
from __future__ import annotations

from collections import Counter
from itertools import permutations,product
import json
from math import factorial
from pathlib import Path

from wassermark.relation_payload import (
    _Matching,_numbering,_volumes,count,rank,strict_choices,unrank,
)

HERE = Path(__file__).parent


def digits(n,d,size):
    b,total,step,_ = _numbering(n,d)
    position = total//17
    for _ in range(size):
        x,row = position,[]
        for j in range(d):
            x,t = divmod(x,b)
            row.append(t)
        yield tuple(row)
        position = (position+step)%total


def toy(erased):
    n,d,labels = 4,2,5
    perms = list(permutations(range(n)))
    space = len(perms)**d
    width = factorial(n)//2
    key = ((1,0,2,3),(1,3,2,0))
    def map_labels(numbers):
        return tuple(tuple(s[x] for x in unrank(n,k)) for s,k in zip(key,numbers,strict=True))
    book = list(map(map_labels,digits(n,d,labels)))
    odd = [{p:rank(tuple(s.index(x) for x in p)) is None for p in perms} for s in key]
    def observation(p,j):
        return frozenset((i,y) for i,y in enumerate(p) if i>=erased[j])
    def penalty(y,x):
        return max(0,len(y.symmetric_difference(enumerate(x)))-2)
    costs = [{(a,b):penalty(observation(a,j),b) for a,b in product(perms,repeat=2)}
             for j in range(d)]
    def total(observed,candidate):
        return sum(costs[j][observed[j],candidate[j]] for j in range(d))
    def cumulative(hist):
        return {r:sum(v for k,v in hist.items() if k<=r) for r in sorted(hist)}
    volumes = cumulative(Counter(total((perms[0],)*d,x) for x in product(perms,repeat=d)))
    assert volumes==_volumes([_Matching(n,observation(perms[0],j)) for j in range(d)])
    survivors = Counter()
    signs = Counter()
    strict = Counter()
    any_hit,unique,expected = Counter(),Counter(),Counter()
    for x in product(perms,repeat=d):
        sign = tuple(odd[j][x[j]] for j in range(d))
        signs[sign] += 1
        strict_word = []
        for j in range(d):
            candidates = strict_choices(n,observation(x[j],j))
            allowed = [p for p in candidates if not odd[j][p]]
            assert len(allowed)==int(erased[j]==2 or not sign[j])
            strict_word.extend(allowed)
        if len(strict_word)==d:
            survivors[tuple(strict_word)] += 1
        ranked = [total(x,c) for c in book]
        assert ranked.count(0)<=1
        if 0 in ranked:
            label = ranked.index(0)
            assert tuple(strict_word)==book[label]
            strict[label] += 1
        for radius in volumes:
            expected[radius] += sum(t<=radius for t in ranked)
            if min(ranked)<=radius:
                any_hit[radius] += 1
                if ranked.count(min(ranked))==1:
                    unique[radius] += 1
    h = erased.count(2)
    assert len(signs)==2**d and set(signs.values())=={width**d}
    assert len(survivors)==width**d and set(survivors.values())=={2**h}
    assert len(strict)==labels and set(strict.values())=={2**h}
    for r,size in volumes.items():
        assert unique[r]<=any_hit[r]<=expected[r]==labels*size
    return dict(observations=space,signs=sorted(signs.values()),strict=sorted(strict.values()),
                volume=volumes,soft_any=dict(any_hit),soft_unique=dict(unique),sum_hits=dict(expected))


def soft(n,d,e):
    y = frozenset((i,i) for i in range(e,n))
    sizes = _volumes([_Matching(n,y)]*d)
    labels = count(n)
    space = factorial(n)**d
    result = {}
    for inverse in (1000,100):
        cap = space//(labels*inverse)
        top = max(r for r,v in sizes.items() if v<=cap)
        bigger = min(v for v in sizes.values() if v>cap)
        assert sizes[0]==(2**d if e==2 else 1)
        assert sizes[top]<=cap<bigger
        result[inverse] = dict(cap=cap,radius=top,volume=sizes[top],
                               upper=labels*sizes[top]/space,next_volume=bigger)
    return result


def marginal_example(n,d):
    b = factorial(n)//2
    need = b//(2**(d-1))
    assert need*2**(d-1)==b
    taken = [bytearray(b) for _ in range(d)]
    retained = 0
    for scanned,row in enumerate(digits(n,d,min(3*b,count(n))),start=1):
        if any(taken[j][v] for j,v in enumerate(row)):
            continue
        for j,v in enumerate(row):
            taken[j][v] = 1
        retained += 1
        if retained==need:
            break
    assert all(sum(x)==retained for x in taken)
    # Independent check: a repeated digit requires some gap in this small range.
    step = _numbering(n,d)[2]
    witnesses = []
    for j in range(d):
        scale = b**j
        modulus = b*scale
        near,k = min((min(step*k%modulus,(-step*k)%modulus),k) for k in range(1,need))
        witnesses.append(dict(digit=j,minimum=near,scale=scale,gap=k))
        if near>=scale:
            assert len({x[j] for x in digits(n,d,need)})==need
    return dict(needed=need,scanned=scanned,retained=retained,found=retained==need,
                residues=witnesses)


if __name__=="__main__":
    data = {"toy": {f"{a}{b}":toy((a,b)) for a,b in product(range(3),repeat=2)}}
    for n,d in ((8,3),(10,4)):
        x = dict(masks={e:soft(n,d,e) for e in range(3)},marginal=marginal_example(n,d))
        print(n,x,flush=True)
        data[n] = x
    (HERE/"fixed.json").write_text(json.dumps(data,indent=2)+"\n")
