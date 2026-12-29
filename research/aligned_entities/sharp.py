"""S23 alphabet lower bounds and explicit interval witnesses at 160 and 187."""
from fractions import Fraction
from itertools import combinations, permutations
import json
from math import comb, factorial, perm
from pathlib import Path

from .blocks_verify import ALPHA, BLOCKS, K, THRESHOLD, intervals, size, weight


def lower_loss(q):
    # Three rows, exactly three bytes, profile 3,2,0.
    return Fraction(6*256**3, perm(q,3)*perm(q,2))


def lower_joint(q):
    # Two observations in columns 1,2 and one in column 3.
    return Fraction(2*size(2)*(5*q-8)+6*256**3, q*perm(q,2)**2)


def cells(q,n):
    book = intervals(n)
    if q == 160 and n == 7:
        for a in range(3):
            j = next(j for j in range(7) if 160 in book[j][a])
            assert 3*j+a in (18,4,2) and len(book[j][a]) == 23
            book[j][a] = book[j][a] - {160}
    if q == 187 and n == 2:
        book[1] = [frozenset(range(108,187)) for _ in range(3)]
    for a in range(3):
        lengths = [x[a] for x in book]
        assert all(min(v)>=0 and max(v)<q for v in lengths)
        assert sum(map(len,lengths)) == len(frozenset.union(*lengths))
    return book


def check(q):
    assert q in (160,187) and size(7) <= 22**13
    books = {n:cells(q,n) for n in BLOCKS}
    overlaps = {}
    for n,m in combinations(books,2):
        matrix = [[weight(x,y) for y in books[m]] for x in books[n]]
        overlaps[n,m] = max(sum(matrix[i][j] for i,j in enumerate(path))
                            for path in permutations(range(m),n))
    cases = []
    for r in range(2,9):
        for s in range(max(r,4),3*r+1):
            radii = {}
            bound = Fraction()
            for n in BLOCKS:
                if n < r or THRESHOLD[n] > s:
                    continue
                e = (s-K[n])//2
                if q==160 and n==2 and s==5:
                    e = 0
                t = s-e
                a,b = divmod(t,n)
                radii[n] = e
                bound += Fraction(factorial(n)*size(n)*comb(s,t),perm(q,n)**a*perm(q,b))
            assert all(overlaps[n,m] < s-radii[n]-radii[m] for n,m in combinations(radii,2))
            assert bound <= ALPHA
            if radii:
                cases.append((bound,r,s))
    assert len(cases)==47
    maximum,r,s = max(cases)
    return dict(bound=float(maximum),exact=str(maximum),r=r,s=s,
                pairs={f"{n}/{m}":v for (n,m),v in overlaps.items()})


def run():
    assert lower_loss(159)>ALPHA >= lower_loss(160)
    assert lower_joint(186)>ALPHA >= lower_joint(187)
    return dict(loss={q:float(lower_loss(q)) for q in (159,160)},
                joint={q:float(lower_joint(q)) for q in (161,186,187)},
                witnesses={q:check(q) for q in (160,187)})


if __name__ == "__main__":
    data = run()
    Path(__file__).with_name("sharp.json").write_text(json.dumps(data,indent=2)+"\n")
    print(data)
