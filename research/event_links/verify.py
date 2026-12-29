"""Finite S28 checks. No generated model outputs or activated keys."""
from fractions import Fraction
from itertools import combinations, permutations, product
import json
from math import comb, factorial, perm, prod
from pathlib import Path

from wassermark.event_links import Evidence, count_assignments
from research.event_insert.verify import Q, K, original, additional, shapes, size


def coloring(n, counts):
    """For each labeled edge subset, directly count all coordinate injections."""
    nodes = [(a,i) for a,m in enumerate(counts) for i in range(m)]
    edges = [(u,v) for u,v in combinations(nodes,2) if u[0]!=v[0]]
    masks = []
    for assignment in product(*(permutations(range(n),m) for m in counts)):
        masks.append(sum(1<<j for j,((a,u),(b,v)) in enumerate(edges)
                         if assignment[a][u]==assignment[b][v]))
    good = 0
    for graph in range(1<<len(edges)):
        rows = []
        for j,(u,v) in enumerate(edges):
            if graph>>j & 1:
                eq = dict((u,v))
                rows.append(tuple(eq.get(a) for a in range(3)))
        brute = sum(x&graph==graph for x in masks)
        assert count_assignments(n,Evidence(tuple(rows),frozenset(nodes))) == brute
        good += brute>0
    return dict(n=n,counts=counts,graphs=1<<len(edges),nonzero=good)


def charges():
    """Conservative joint price, even allowing incompatible public shapes."""
    old = {}
    for ones,twos,full in shapes():
        r,s = ones+twos+full, ones+2*twos+3*full
        normal,cost = original(r,s)
        for k in additional("b",ones,twos,full):
            cost += Fraction(perm(full,k)*size(k),perm(Q,k)**3)
        old[r,s,full]=cost
    reduced = old.copy()
    reduced[2,5,1] = Fraction(2*factorial(2)*size(2),perm(Q,2)**2)
    assert max(old,key=old.get)==(2,5,1)
    report = []
    for n in range(2,9):
        upper = {}
        for m in product(range(n+1),repeat=3):
            missing = 3*n-sum(m)
            if max(m)!=n or missing>2:
                continue
            assert sum(m)>=K[n]
            way = prod(perm(n,j) for j in m)
            b = Fraction(size(n)*way,prod(perm(Q,j) for j in m))
            e = max((reduced if sum(m)==4 else old).values())
            assert (b+e)*1000 < 1
            if missing not in upper or b > upper[missing][0]:
                upper[missing] = b,e,m
        for missing,(b,e,m) in sorted(upper.items()):
            report.append(dict(n=n,missing=missing,worst_shape=m,additional=float(b),
                               base_bound=float(e),joint_bound=float(b+e),exact=str(b+e)))
    return report


def run():
    return dict(graphs=[coloring(n,m) for n,m in
                        ((2,(2,2,2)),(3,(3,1,1)),(3,(2,1,2)),(4,(2,2,1)))],
                prices=charges())


if __name__=="__main__":
    result=run()
    Path(__file__).with_name("bounds.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["graphs"])
    print(max(r["joint_bound"] for r in result["prices"]))
