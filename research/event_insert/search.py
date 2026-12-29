"""Reproduce the two sufficient interval schedules. See verify for independent checks."""
from itertools import combinations, permutations, product
import numpy as np
from scipy.optimize import linear_sum_assignment

from research.aligned_entities.sharp import BLOCKS, K, THRESHOLD, cells


def limit(n, m, version):
    """Sufficient cap for ordinary vs ordinary and ordinary vs a clean subset."""
    n,m = sorted((n,m))
    ordinary = (K[n]+K[m]-1)//2 if THRESHOLD[m] <= 3*n else 3*n
    # In mode a at most m-n singletons. In b at most m-F incomplete
    # extra rows and each such row has <=2 observed terms.
    largest = 2*n+m if version == "a" else 2*m+min(m,n+(3*n-K[n])//3)
    mixed = 3*n - (largest-K[m])//2 - 1 if largest >= K[m] else 3*n
    return min(ordinary, mixed)


def overlap(x, y):
    active = np.minimum(x[:,None,:,1], y[None,:,:,1]) > np.maximum(x[:,None,:,0], y[None,:,:,0])
    weights = active.sum(axis=2)
    return int(weights[linear_sum_assignment(weights, maximize=True)].sum())


def old():
    return {n:np.array([[(min(v), max(v)+1) for v in group] for group in cells(187,n)])
            for n in BLOCKS}


def uniform(n, ranks, p, shift=(0,0,0)):
    low = np.array((tuple(range(n)), *ranks)).T*p+np.array(shift)[None,:]
    return np.stack((low, low+p), axis=2)


def good(n, book, others, version):
    return all(overlap(book,z) <= limit(n,m,version) for m,z in others.items() if m != n)


def serialize(ranks):
    return tuple("".join(map(str,row)) for row in ranks)


def change_six(books):
    # First successful transposition of either role. Preserve lexicographic
    # ordering of the two rank strings.
    initial = tuple(tuple(map(int,x)) for x in BLOCKS[6])
    values = []
    for role in (0,1):
        for i,j in combinations(range(6),2):
            rows = list(map(list, initial))
            rows[role][i], rows[role][j] = rows[role][j], rows[role][i]
            values.append(rows)
    for it, ranks in enumerate(sorted(values), start=1):
        z = uniform(6, ranks, 23)
        if good(6, z, books, "a"):
            books[6] = z
            print("a, n=6", it, serialize(ranks))
            return ranks
    raise LookupError("No compatible single transposition")


def four_orders():
    return sorted(product(permutations(range(4)), repeat=2),
                  key=lambda p:sum(i != x for row in p for i,x in enumerate(row)))


def find_a():
    books = old()
    assert serialize(change_six(books)) == ("013452", "540132")
    shifts = (0,5,30,39,16,2,10,26,34)
    offsets = sorted(product(shifts,repeat=3), key=lambda x:(sum(bool(v) for v in x),sum(x)))
    count = 0
    for offset in offsets:
        for ranks in four_orders():
            count += 1
            z = uniform(4, ranks, 37, offset)
            if good(4, z, books, "a"):
                print("a, n=4", count, offset, serialize(ranks))
                assert offset == (16,26,16) and serialize(ranks) == ("2103","1203")
                books[4] = z
                return books
    raise LookupError("Search exhausted")


def find_b():
    books = old()
    books[2] = np.array([[[0,41]]*3, [[146,187]]*3])
    books[3] = uniform(3, ((1,2,0), (2,0,1)), 29)
    assert good(3, books[3], {m:v for m,v in books.items() if m != 4}, "b")
    count = 0
    for offset in (5,15,20,10,26,34,39,0):
        for ranks in four_orders():
            count += 1
            z = uniform(4, ranks, 37, (offset,)*3)
            if good(4, z, books, "b"):
                print("b, n=4", count, offset, serialize(ranks))
                assert offset == 26 and serialize(ranks) == ("2103","3012")
                books[4] = z
                return books
    raise LookupError("Search exhausted")


if __name__ == "__main__":
    for version, fn in (("a",find_a), ("b",find_b)):
        found = fn()
        assert all(good(n, v, found, version) for n,v in found.items())
