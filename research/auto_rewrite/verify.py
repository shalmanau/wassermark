"""S24a. Exhaustive checks, no fitted coefficients and no Monte Carlo."""
from __future__ import annotations

from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import reduce
from itertools import combinations,permutations,product
from operator import xor

from .drafts import HERE,dump
from .moments import moments,restricted,weights


def add(counter,labels,level):
    # GF(4) = F2[x]/(x^2+x+1), the extra binary outputs partition z.
    images = []
    for x,y,z in labels:
        a = x^y^z
        b = y^(0,2,3,1)[z]
        if level==4:
            tails = [0]
        elif level==5:
            tails = [int(z not in (0,k)) for k in (1,2,3)]
        else:
            tails = [z]
        images.append([a|(b<<2)|(c<<4) for c in tails])
    for column in zip(*images,strict=True):
        counts = Counter(column)
        counter["n"] += 1<<level
        counter["p"] += len(counts)
        counter["mean"] += sum(counts.values())
        counter["second"] += sum(x*x for x in counts.values())


def check(counter,expected):
    n = counter["n"]
    p = F(counter["p"],n)
    for k in ("mean","second"):
        assert expected[k]==F(counter[k],n)
    assert expected["basic"]<=expected["lower"]<=p<=expected["upper"]
    return {k:str(v) for k,v in dict(**expected,p=p).items()}


def cartesian():
    sets = [x for i in range(1,5) for x in combinations(range(4),i)]
    counts = defaultdict(Counter)
    for trio in product(sets,repeat=3):
        a = tuple(map(len,trio))
        for d in (4,5,6):
            add(counts[a,d],product(*trio),d)
    result = {}
    for (a,d),tally in sorted(counts.items()):
        row = check(tally,moments(a,d,q=4,r=2))
        result["".join(map(str,a))+f"_{d}"] = row
    assert len(result)==192
    return result


def holes():
    options = list(permutations(range(4),2))
    records = {}
    for name,keep in (("antipodes",(0,3)),("cost_le_one",(0,1))):
        labels = [x for x in product(range(2),repeat=3) if sum(x) in keep]
        pairs = Counter(sum(a!=b for a,b in zip(x,y)) for x,y in product(labels,repeat=2))
        hist = [pairs[k] for k in range(4)]
        counts = defaultdict(Counter)
        for trio in product(options,repeat=3):
            values = [tuple(row[i] for i,row in zip(vector,trio)) for vector in labels]
            for d in (4,5,6):
                add(counts[d],values,d)
        records[name] = {d:check(tally,restricted(hist,d,q=4,r=2))
                         for d,tally in counts.items()}
    return records


def mul(x,y):
    # GF(8) = F2[x]/(x^3+x+1)
    z = 0
    while y:
        if y&1:
            z ^= x
        x <<= 1
        if x&8:
            x ^= 11
        y >>= 1
    return z


def supports():
    tables = []
    for x in range(6):
        table = []
        for v in range(1,8):
            value = 0
            for k in range(4):
                value |= v<<(3*k)
                v = mul(v,x)
            table.append(value)
        tables.append(table)
    results = {}
    for t in (4,5,6):
        count = sum(not reduce(xor,x) for x in product(*tables[:t]))
        assert weights(t,8,4)==F(count,7**t)
        results[t] = dict(count=count,all=7**t)
    return results


if __name__=="__main__":
    result = dict(full=cartesian(),restricted=holes(),weights=supports())
    print(len(result["full"]),result["restricted"],result["weights"])
    dump(HERE/"verified.json",result)
