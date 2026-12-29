"""Finite witness check for S26. Only the standard library, no detector or optimizer."""
from fractions import Fraction
from itertools import combinations, permutations
import json
from math import comb, factorial, perm, prod
from pathlib import Path


Q = 187
LENGTHS = range(2, 9)
K = (0, 0, 3, 5, 7, 9, 11, 13, 16)
P = (0, 0, 79, 53, 37, 31, 23, 23, 23)
BASE = ((), (), ("01", "01"), ("120", "201"), ("0123", "0123"), ("24013", "13240"),
        ("031452", "540132"), ("4615320", "6205314"), ("64752103", "34702156"))


def size(n):
    return sum(256**j for j in range(n+1))


def allowance(n):
    return (3*n - K[n]) // 3


def schedule(version, n):
    assert version in ("plus", "a", "b")
    p, ranks, offsets = P[n], BASE[n], (0, 0, 0)
    if version == "a":
        if n == 4:
            ranks, offsets = ("2103", "1203"), (16, 26, 16)
        elif n == 6:
            ranks = ("013452", "540132")
    if version == "b":
        if n in (2, 3):
            p = {2:41, 3:29}[n]
        if n == 4:
            ranks, offsets = ("2103", "3012"), (26,)*3
    return p, ranks, offsets


def blocks(version, n):
    """Sets of possible dictionary positions before the external permutations."""
    p, ranks, offsets = schedule(version, n)
    assert 3*n <= p + int(n == 8)
    assert size(n) <= (18 if n == 8 else p)**K[n]
    table = [[None]*3 for _ in range(n)]
    for a, code in enumerate((range(n), *ranks)):
        rank = tuple(map(int, code))
        assert sorted(rank) == list(range(n))
        pos = offsets[a]
        used = set()
        for u in range(n):
            j = rank.index(u)
            width = 18 if n == 8 and 3*j+a < K[8] else p
            if n == 2 and u == 1:
                pos = Q-p
            allowed = frozenset(range(pos, pos+width))
            assert allowed.isdisjoint(used) and min(allowed) >= 0 and max(allowed) < Q
            used.update(allowed)
            table[j][a] = allowed
            pos += width
    return table


def maximum_common(x, y):
    """All injections of the smaller set. No linear assignment solver here."""
    weights = [[sum(not a.isdisjoint(b) for a,b in zip(u,v,strict=True))
                for v in y] for u in x]
    return max(sum(weights[i][j] for i,j in enumerate(path))
               for path in permutations(range(len(y)), len(x)))


def original(r, s):
    if not 1 <= r <= 8 or not r <= s <= 3*r:
        return {}, Fraction()
    regular = {n:(s-K[n])//2 for n in LENGTHS if n >= r and s >= max(K[n],4)}
    # All choices of the correct positions. Each role has at most r observations.
    total = Fraction()
    for n, e in regular.items():
        u, v = divmod(s-e, r)
        total += Fraction(size(n)*perm(n,r)*comb(s,e), perm(Q,r)**u*perm(Q,v))
    return regular, total


def additional(version, singles, doubles, full):
    r = singles + doubles + full
    if version == "a":
        return [full] if full in LENGTHS and singles > 0 and doubles == 0 else []
    assert version == "b"
    return [n for n in LENGTHS if n < r and n <= full <= n + allowance(n)]


def shapes():
    # r <= 8: every positive row composition. r > 8: the old reader cannot
    # produce an answer. Only F and whether the S26a singleton test applies matter.
    for r in range(1,9):
        for f in range(r+1):
            for d in range(r-f+1):
                yield r-f-d, d, f
    for f in range(11):
        if f > 8:
            yield 0, 0, f
        yield 9, 0, f
        yield 0, 9, f
    # F >= 11 gives no acceptance in either extension.


def verify(version):
    books = {n:blocks(version, n) for n in LENGTHS}
    c = {(n,m):maximum_common(books[n], books[m]) for n,m in combinations(LENGTHS, 2)}
    cases = []
    margins = {"regular":[], "mixed":[], "two_subsets":[], "same_size":[]}
    def record(kind, threshold, upper):
        assert threshold > upper, (kind, threshold, upper)
        margins[kind].append(threshold - upper)
    for singles, doubles, full in shapes():
        r = singles+doubles+full
        s = singles+2*doubles+3*full
        regular, base = original(r, s)
        subsets = additional(version, singles, doubles, full)
        if not regular and not subsets:
            continue
        for n,m in combinations(regular, 2):
            record("regular", s-regular[n]-regular[m], c[n,m])
        for n in subsets:
            assert n < r
            if full > n:
                record("same_size", 3*(2*n-full), K[n]-1)
            for m, e in regular.items():
                assert n < m
                record("mixed", 3*n-e, c[n,m])
        for n,m in combinations(subsets, 2):
            record("two_subsets", 3*(n+m-full), c[n,m])
        fee = sum((Fraction(perm(full,n)*size(n), perm(Q,n)**3)
                   for n in subsets), Fraction())
        assert base + fee < Fraction(1,1000)
        cases.append(dict(shape=[singles,doubles,full], n=regular, extra=subsets,
                          count=sum(comb(full,n) for n in subsets), price=str(base+fee),
                          surcharge=str(fee)))
    worst = max(cases, key=lambda x:Fraction(x["price"]))
    extra = max(cases, key=lambda x:Fraction(x["surcharge"]))
    with_extra = max((x for x in cases if x["extra"]), key=lambda x:Fraction(x["price"]))
    cap = {}
    if version == "b":
        for n in LENGTHS:
            k = allowance(n)
            keep = n-k-1
            states = prod(len(cell) for row in books[n][:keep] for cell in row)
            assert states < size(n)
            cap[n] = dict(extra=k, retained=keep, patterns=states, messages=size(n))
    return dict(pairs={f"{n}/{m}":v for (n,m),v in c.items()},
                margins={k:min(v) if v else None for k,v in margins.items()},
                worst=worst, worst_price=float(Fraction(worst["price"])),
                worst_extra=extra, max_surcharge=float(Fraction(extra["surcharge"])),
                worst_coexist=with_extra, max_coexist=float(Fraction(with_extra["price"])),
                max_subsets=max(x["count"] for x in cases),
                nonempty=len(cases), extended=sum(bool(x["extra"]) for x in cases),
                optimality=cap, profiles=cases)


def counterexample():
    # q=187, original S23c+ size 4 compared with the n=2 signal without bytes.
    n = 4
    p, _, _ = schedule("plus", n)
    digits = (0,14,4,17,6,33,0)
    number = sum(a*p**i for i,a in enumerate(digits))
    assert size(3) <= number < size(4)
    content = (number-size(3)).to_bytes(4,"big")
    cells = blocks("plus", n)
    rows = [[min(column)+sum(a*(3*j+k)**i for i,a in enumerate(digits))%p
             for k,column in enumerate(row)] for j,row in enumerate(cells)]
    assert [rows[0],rows[2]] == [[0]*3,[108]*3]
    assert maximum_common(blocks("plus", 2), cells) == 6
    return dict(coefficients=digits, slot=number, data_hex=content.hex(), rows=rows,
                observed=[rows[0],rows[2],[rows[1][0],None,None]])


def run():
    data = {"counterexample":counterexample()}
    for version in ("a","b"):
        data[version] = verify(version)
        print(version, {k:v for k,v in data[version].items() if k != "profiles"})
    Path(__file__).with_name("bounds.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__ == "__main__":
    run()
