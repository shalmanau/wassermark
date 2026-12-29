"""Independent arithmetic and incompatibility checks for S37+, no text inputs."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb, factorial
from pathlib import Path
import json

from wassermark import event_code as ec, event_polynomial as rs
from . import plus as p, reader as original


HERE = Path(__file__).parent
# (new n, old m, injection of n rows into old m, short slot, long slot)
COLLISIONS = (
    (2, 8, (5, 2), 1507, 131015087059),
    (3, 6, (5, 1, 3), 165, 67234000),
    (3, 7, (1, 5, 2), 4522, 97884975),
    (4, 8, (2, 4, 6, 7), 18178, 729960656813861292),
)


def witnesses():
    # Identity suffices because the three permutations are common to all sizes.
    keys = [ec.EventKey((tuple(range(p.Q)),)*3), ec.EventKey.demo(637501, q=p.Q)]
    result = []
    for n, m, injection, u, v in COLLISIONS:
        for key in keys:
            code = ec.EventCode(key, version="insert")
            x = code.encode(ec.extract_bytes(u), n=n)
            y = code.encode(ec.extract_bytes(v), n=m)
            extra = tuple(row for i, row in enumerate(y) if i not in injection)
            obs = x + extra[:2] + tuple((a, b, None) for a, b, _ in extra[2:])
            full = x + extra[:2]
            profile = ec.shape(obs)
            first = code.read(obs)
            assert first.detected and first.size == m and ec.number(first.data) == v
            assert tuple(code._exact(full, n)) == (u,)
            assert p.incompatible(n, *profile[:2]) == (m,)
            assert p.planned(*profile) == (None, 0.)
            dist = sum(a != b for i, j in enumerate(injection)
                       for a, b in zip(x[i], y[j], strict=True))
            assert first.mismatches == dist
        result.append(dict(n=n, m=m, injection=injection, new_slot=u, old_slot=v,
                           shape=profile, old_errors=dist))
    return result


def _independent_systematic(known):
    # Interpolate a delta using the existing S26b decoder instead of multiplying
    # roots. Then count with two borrows from the LEAST significant digits.
    free = next(i for i in range(16) if i not in known)
    p8 = 23
    points = [(i, 0) for i in known if i != 23] + [(free, 1)]
    poly = rs.interpolate(points, p8)
    delta = [rs.evaluate(poly, i, p8) for i in range(16)]
    total = 0
    for scalar in range(1, p8):
        dp = {(0, 0): 1}
        for i, inc in enumerate(delta):
            cap = (rs.SIZES[8]-1)//18**i % 18
            nxt = Counter()
            for a in range(18):
                b = (a+scalar*inc) % p8
                if b >= 18:
                    continue
                for (u, v), number in dp.items():
                    nxt[(int(a+u>cap), int(b+v>cap))] += number
            dp = nxt
        total += dp[0, 0]
    return total


def systematic():
    # Small analogue, brute force over all ordered pairs and all projections.
    size = 431
    words = []
    for slot in range(size):
        digits = [(slot//5**i)%5 for i in range(4)]
        coefficients = rs.interpolate(list(enumerate(digits)), 7)
        words.append(tuple(rs.evaluate(coefficients, i, 7) for i in range(7))+(coefficients[3],))
    exact = Counter()
    for x, y in permutations(words, 2):
        agree = tuple(i for i, (a, b) in enumerate(zip(x, y, strict=True)) if a == b)
        if len(agree) == 3:
            exact[agree] += 1
        assert len(agree) <= 3
    for group in combinations(range(8), 3):
        value = p.joint_projection(group, size=size, base=5, p=7, k=4, infinity=7)
        assert exact[group] == value
    projections = p.projections8()
    for group, actual in zip(combinations(range(8), 5), projections, strict=True):
        known = [3*i+j for i in group for j in range(3)]
        assert _independent_systematic(known) == actual
    return dict(toy=size, toy_pairs=size*(size-1), toy_projections=comb(8, 3),
                real_projections=len(projections), real_sum=sum(projections),
                minimum=min(projections), maximum=max(projections))


def _patterns(size):
    # All partitions of 0..size-1, canonical order of first appearance.
    seq = [()]
    for _ in range(size):
        seq = [s+(i,) for s in seq for i in range(max(s, default=-1)+2)]
    return seq


def _direct_probability(n, rows):
    """Literal ordered injections, all admissible orientations. n=3 check."""
    terms = [perm for perm in permutations(set(rows), n)
             if all(len(set(col)) == n for col in zip(*perm, strict=True))]
    univ = p.Q*(p.Q-1)*(p.Q-2)
    single = Fraction(len(terms)*rs.SIZES[n], univ**3)
    both = 0
    for u, v in combinations(terms, 2):
        if len(set(u) | set(v)) != 5:
            continue
        if any(any(x in col and x != col[i] for i, x in enumerate(col2))
               for col, col2 in zip(zip(*u), zip(*v), strict=True)):
            continue
        agreements = sum(a == b for a, b in zip(sum(u, ()), sum(v, ()), strict=True))
        both += p.exact_matching(n, agreements)
    both = Fraction(both, p.prod(p.perm(p.Q, len(set(col))) for col in zip(*rows, strict=True)))
    return single-2*both, both


def restate():
    first = second = 0
    for col in product(_patterns(4), repeat=3):
        rows = tuple(zip(*col, strict=True))
        assert p.probabilities(2, rows) == original.probabilities(
            rows, p.Q, original.M, original._production_counts()
        )
        first += 1
    patterns = _patterns(5)
    for i, col in enumerate(patterns):
        for j in (0, 7, 23, len(patterns)-2, len(patterns)-1):
            rows = tuple(zip(col, patterns[j], tuple(range(5)), strict=True))
            assert p.probabilities(3, rows) == _direct_probability(3, rows)
            second += 1
    return dict(n2_profiles=first, n3_profiles=second)


def summary():
    conflicts = witnesses()
    all_bad = []
    rows = {}
    for n in p.N:
        l = p.length(n)
        f = n+l
        shapes = list(p.profiles(n))
        assert shapes[0] == (f, 3*f)
        safe = []
        for r, s in shapes:
            exc = p.incompatible(n, r, s)
            if exc:
                all_bad.append((n, r, s, f, exc))
                continue
            assert p.planned(r, s, f)[0] == n
            safe.append(p.planned(r, s, f)[1])
        assert p.planned(f, 3*f, f)[0] == n and max(safe) < .001
        reject = p.conditional(n)
        single, both = p.complete_max(n)
        assert 0 < single < Fraction(1, 10**6)
        assert 0 < both < single
        assert max(reject.values()) < Fraction(1, 10**6)
        assert n != 2 or max(reject.values()) == Fraction(39, (185*184)**2)
        assert l <= n
        rows[n] = dict(added=l, shared=n-l, d=rs.DIM[n]-3*(n-l), maximum_products=2**l,
                       profiles=len(shapes), safe=len(safe),
                       overlap={m:p.overlap(n, m) for m in range(n+1, 9)},
                       extra_exact=str(single), extra=float(single), multiple=float(both),
                       total_upper=max(safe), conditional={k:str(v) for k,v in reject.items()},
                       refusal_upper=float(max(reject.values())))
    assert all_bad == [(e["n"], *e["shape"], (e["m"],)) for e in conflicts]
    return dict(profiles=rows, conflicts=conflicts, shortened=systematic(),
                orientation=restate())


if __name__ == "__main__":
    report = summary()
    (HERE/"plus.json").write_text(json.dumps(report, indent=2)+"\n")
    print("S37+ verified", report["orientation"], report["shortened"])
