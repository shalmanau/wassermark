"""Verify the shell-balance equations and produce integer lottery tickets."""

from fractions import Fraction
from functools import reduce
import json
from math import comb, gcd, lcm
from pathlib import Path

from .design import available, cyclic_counts, cyclic_labels, pair_count
from .index import N, M


HERE=Path(__file__).parent
BASIS={
    11: ((32749,(72906,)), (34549,(72903,72980)),
         (34829,(72906,72922,72935,72938,72941,72961))),
    15: ((32749,(72930,72945,72947,72948,72963,72987)),
         (65521,(72901,72912,72919,72925,72926,72927,72932))),
}


def solve(columns, right):
    """Solve an integer square system, over the rationals."""
    n=len(columns)
    assert n==len(right) and all(len(col)==n for col in columns)
    rows=[list(map(Fraction,row)) for row in zip(*columns,right)]
    for i in range(n):
        best=next(j for j in range(i,n) if rows[j][i])
        rows[i],rows[best]=rows[best],rows[i]
        rows[i]=[x/rows[i][i] for x in rows[i]]
        for j in range(n):
            if j!=i:
                rows[j]=[x-rows[j][i]*y for x,y in zip(rows[j],rows[i])]
    return [row[-1] for row in rows]


def witness(k):
    """Compute t_j>0 with sum_j t_j d_j(u) = B(u) for all 3<=u<=k."""
    catalog=[]
    columns=[]
    for mod,seeds in BASIS[k]:
        for seed in seeds:
            points=cyclic_labels(mod,seed)
            assert len(set(points))==N and len({
                (x-y)%mod for x in points for y in points if x!=y
            })==N*(N-1)
            d,mins=cyclic_counts(mod,points)
            assert mins[0 if k==11 else 1]>=M
            columns.append(d[3:k+1])
            catalog.append(dict(mod=mod,seed=seed,points=list(points),
                                minimum=mins[0 if k==11 else 1],
                                d=d[3:k+1],C=pair_count(d,k)))
    right=[comb(N,u)*comb(N-u,u) for u in range(3,k+1)]
    weights=solve(columns,right)
    assert min(weights)>0
    assert all(sum(x*y for x,y in zip(row,weights))==z
               for row,z in zip(zip(*columns),right))
    masses=[t*row["C"] for t,row in zip(weights,catalog)]
    assert sum(masses)==comb(N,k)*available(k)
    denom=lcm(*(x.denominator for x in masses))
    nums=[int(x*denom) for x in masses]
    g=reduce(gcd,nums)
    for num,row in zip(nums,catalog):
        row["tickets"]=num//g
    assert all(sum(Fraction(e["tickets"]*e["d"][u-3],e["C"])
                   for e in catalog)*comb(N,k)*available(k)
               ==right[u-3]*sum(e["tickets"] for e in catalog)
               for u in range(3,k+1))
    return catalog


if __name__=="__main__":
    import sys
    catalog={str(k):witness(k) for k in BASIS}
    if sys.argv[1:]==["--write"]:
        (HERE/"mix.json").write_text(json.dumps(catalog,indent=2)+"\n")
    else:
        assert json.loads((HERE/"mix.json").read_text())==catalog
    for k,data in catalog.items():
        total=sum(row["tickets"] for row in data)
        print(k,len(data),min(d["minimum"] for d in data),total.bit_length(),
              [round(d["tickets"]/total,6) for d in data])

