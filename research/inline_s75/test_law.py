"""Independent tiny enumeration of all allowed subgraphs, not a Monte Carlo test."""
from collections import Counter
from fractions import Fraction
from itertools import product, permutations
from math import comb

from .law import kernel, rectangle, split, bounds


def direct(p,layers):
    """Two independent first labels and two independent last preimages.
    Return the distribution of equality masks for all paths at once.
    """
    hist = Counter()
    paths = tuple(product(range(2),repeat=layers))
    middle = [()] if layers==2 else list(product(permutations(range(p)),repeat=2))
    for a0,a1,b0,b1 in product(range(p),repeat=4):
        a,b = (a0,a1),(b0,b1)
        for perm in middle:
            mask = 0
            for i,path in enumerate(paths):
                z = a[path[0]]
                if layers==3:
                    z = perm[path[1]][z]
                if z == b[path[-1]]:
                    mask |= 1<<i
            hist[mask] += 1
    return paths,hist


def graph(edges):
    left = Counter(x for x,y in edges)
    right = Counter(y for x,y in edges)
    c = sum(comb(t,2) for side in (left,right) for t in side.values())
    return dict(n=len(edges),a=len(left),b=len(right),c=c)


def test_all_nonempty_sublanguages():
    for p,layers in [(2,3),(3,3),(8,2),(12,2)]:
        paths,hist = direct(p,layers)
        total = sum(hist.values())
        for mask in range(1,1<<len(paths)):
            ok = sum(n for q,n in hist.items() if q&mask)
            for cut in range(1,layers):
                edges = [(x[:cut],x[cut:]) for i,x in enumerate(paths) if mask>>i & 1]
                band = bounds(p,**graph(edges))
                assert band["lower"]-1e-12 <= ok/total <= band["upper"]+1e-12
        sizes = rectangle(p,[2]*layers)
        assert Fraction(total-hist[0],total)==sum(Fraction(k,p)*v for k,v in sizes.items())


def test_kernel_and_reversal():
    for p in (2,4,7):
        for r in range(p+1):
            for k in (1,2,4):
                law = kernel(p,r,k)
                for s in range(p+1):
                    ways = sum((-1)**j*comb(s,j)*comb(s-j,r)**k for j in range(s+1))
                    assert law.get(s,0)==Fraction(comb(p,s)*ways,comb(p,r)**k)
        for widths in [(2,3,4),(1,5,7,2),(3,2,1,1)]:
            laws = [rectangle(p,w) for w in (widths,widths[::-1])]
            assert sum(x*v for x,v in laws[0].items())==sum(x*v for x,v in laws[1].items())


def test_graph_with_budget():
    table = [[0,2,1],[0,2,0],[1,0],[0,5,3],[0,1,2]]
    for budget in range(8):
        result = split(table,budget)
        cut = result.pop("cut")
        costs = dict(enumerate(table))
        paths = product(*(range(len(row)) for row in table))
        edges = [(x[:cut],x[cut:]) for x in paths
                 if sum(costs[i][v] for i,v in enumerate(x))<=budget]
        assert result==graph(edges)


def test_integer_enclosures_are_conservative():
    from .law import certificate
    for p,w in [(7,(2,2,3)),(11,(2,3,2,3)),(20,(3,4,4,2))]:
        exact = sum(s*v for s,v in rectangle(p,w).items())/p
        for den in (10**2,10**6,10**14):
            z = certificate(p,w[:2],w[2:],den)
            assert z["numerator_low"]<=den*exact<=z["numerator_high"]
