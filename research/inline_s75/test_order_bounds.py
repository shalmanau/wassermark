from collections import Counter
from itertools import combinations, permutations,product

from .count_order import polynomial,multiply,describe


def brute(n,edges):
    counts = Counter()
    for perm in permutations(range(n)):
        if all(perm.index(i)<perm.index(j) for i,j in edges):
            counts[sum(i>j for i,j in combinations(perm,2))] += 1
    return counts


def test_all_partial_orders():
    n = 5
    pairs = tuple(combinations(range(n),2))
    for enabled in product((False,True),repeat=len(pairs)):
        edges = [p for p,flag in zip(pairs,enabled) if flag]
        gates = [sum(1<<a for a,b in edges if b==j) for j in range(n)]
        assert polynomial(gates)==brute(n,edges)


def test_product_and_threshold():
    counts = polynomial([0,0,0])
    assert counts=={0:1,1:2,2:2,3:1}
    d = describe(multiply(counts,counts))
    assert d['total']==36 and d['minimum']['1300'] is None
