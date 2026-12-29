"""S37+ mathematical extension beyond the S26b guaranteed insertion radius.

No changes to S37 or to the production reader. All counting is over events,
after public extraction. This module does not select a route in R10c.
"""
from functools import lru_cache
from fractions import Fraction
from itertools import combinations, permutations
from math import comb, factorial, perm, prod

from wassermark import event_code as ec, event_polynomial as rs


Q = ec.EXTENDED
N = tuple(range(2, 9))


def length(n):
    return 1+(3*n-rs.DIM[n])//3


BY_FULL = {n+length(n): n for n in N}
assert len(BY_FULL) == len(N)


@lru_cache(maxsize=None)
def overlap(n, m):
    """Return max overlapping cells, then max fully overlapping row pairs."""
    x = ec.intervals(n, "insert")
    y = ec.intervals(m, "insert")
    def adjacent(i, j):
        a, b = x[i]
        c, d = y[j]
        return max(a, c) < min(b, d)
    weight = [[sum(adjacent(3*i+a, 3*j+a) for a in range(3)) for j in range(m)]
              for i in range(n)]
    cells = rows = 0
    for slots in permutations(range(m), n):
        w = [weight[i][j] for i, j in enumerate(slots)]
        cells = max(cells, sum(w))
        rows = max(rows, w.count(3))
    return cells, rows


def incompatible(n, r, s):
    """Any previous length whose exclusion fails the interval check."""
    l = length(n)
    ordinary, subsets, _ = ec.full_plan(r, s, n+l)
    assert all(m>n for m, e in ordinary) and all(m>n for m in subsets)
    unsafe = [m for m, e in ordinary if overlap(n, m)[0] >= 3*n-e]
    unsafe.extend(m for m in subsets if overlap(n, m)[1] >= m-l)
    return tuple(unsafe)


def profiles(n):
    """Nonempty rows up to 8, then a single representative of every larger size."""
    full = n+length(n)
    for r in range(full, 9):
        for doubles in range(r-full+1):
            yield r, 2*full+r+doubles
    r = max(full, 9)
    yield r, 2*full+r


def conditional(n):
    """Enumerate possible numbers of overlaps outside the n-L retained rows."""
    l = length(n)
    h = n-l
    d = rs.DIM[n]-3*h
    assert 1 <= d <= 3
    out = {}
    # c is the number of fields in each role disclosed by the original.
    masks = [(0, (0, 0, 0)), (1, (1, 0, 0)), (1, (1, 1, 0)),
             (2, (1, 1, 0)), (2, (2, 0, 0))]
    for fixed, c in masks:
        t = sum(c)
        if t >= d:
            continue
        j = 3*h+t
        choices = 17 if n == 8 else (rs.SIZES[n]-1)//rs.INSERT_PRIME[n]**j
        bound = Fraction(perm(n-fixed, l-fixed)*choices, prod(perm(Q-n, l-k) for k in c))
        out[f"{fixed}:{''.join(map(str, c))}"] = bound
    return out


def _counter(b, m):
    """Ordered distinct pairs in the same one of b balanced bins."""
    h, a = divmod(m, b)
    return b*h*(h-1)+2*a*h


def exact_matching(n, t):
    """n<8: number of ordered distinct messages with exactly t prescribed agreements."""
    if n == 8:
        raise ValueError("The systematic base-18 projection requires a separate count")
    return sum((-1)**j * comb(3*n-t, j) * _counter(rs.INSERT_PRIME[n]**(t+j), rs.SIZES[n])
               for j in range(rs.DIM[n]-t))


def digit_pairs(size, base, p, delta):
    """Count x,y < size, with y_j = x_j + delta_j (mod p) in base b."""
    if not 0 < size <= base**len(delta):
        raise ValueError("Invalid shortened code size")
    bound = size-1
    state = {(True, True): 1}
    for i in reversed(range(len(delta))):
        top = (bound//base**i) % base
        new = {}
        for (tight_x, tight_y), count in state.items():
            for x in range(top+1 if tight_x else base):
                y = (x+delta[i]) % p
                if y >= base or tight_y and y > top:
                    continue
                key = (tight_x and x==top, tight_y and y==top)
                new[key] = new.get(key, 0)+count
        state = new
    return sum(state.values())


def joint_projection(known, *, size, base, p, k, infinity):
    """Ordered distinct pairs that agree at k-1 prescribed evaluation points."""
    assert len(set(known)) == len(known) == k-1
    roots = set(known)-{infinity}
    v = [prod(i-t for t in roots) % p for i in range(k)]
    return sum(digit_pairs(size, base, p, [(weight*x) % p for x in v])
               for weight in range(1, p))


@lru_cache(maxsize=1)
def projections8():
    return tuple(joint_projection(tuple(3*i+a for i in group for a in range(3)),
                  size=rs.SIZES[8], base=18, p=23, k=16, infinity=23)
                 for group in combinations(range(8), 5))


def _seen_codewords(n, shared_fields, paired):
    """Ordered slot pairs summed over all compatible orientations of U and V."""
    l = length(n)
    h = n-l
    if n == 8:
        return 0 if shared_fields else sum(projections8())*factorial(h)*factorial(l)**2
    exact = exact_matching(n, 3*h+shared_fields)
    return factorial(n)*factorial(l-paired)*exact


def _paired(u, v):
    """Map all additional equalities in corresponding roles to forced partners."""
    forward, reverse = {}, {}
    overlaps = 0
    for x in u-v:
        for y in v-u:
            k = sum(a == b for a, b in zip(x, y, strict=True))
            if k:
                if forward.setdefault(x, y) != y or reverse.setdefault(y, x) != x:
                    return None
                overlaps += k
    return overlaps, len(forward)


def _feasible(rows):
    return all(len(set(col)) == len(rows) for col in zip(*rows, strict=True))


def probabilities(n, full):
    """Exact probabilities of one and two distinct added-length hits at S37+."""
    f = n+length(n)
    if len(full) != f or any(None in row or len(row) != 3 for row in full):
        raise ValueError("Supply just the counted full rows at the first extra radius")
    distinct = tuple(dict.fromkeys(full))
    columns_distinct = len(distinct) == f and _feasible(distinct)
    if columns_distinct:
        return complete_max(n)
    compatible = [frozenset(part) for part in combinations(distinct, n) if _feasible(part)]
    expected = Fraction(len(compatible)*factorial(n)*rs.SIZES[n], perm(Q, n)**3)
    if len(distinct) < f:
        return expected, Fraction()
    double = 0
    for u, v in combinations(compatible, 2):
        if len(u | v) != f:
            continue
        force = _paired(u, v)
        if force is not None:
            double += _seen_codewords(n, *force)
    both = Fraction(double, prod(perm(Q, len(set(col))) for col in zip(*full, strict=True)))
    return expected-2*both, both


def complete_max(n):
    """Exact price for F full rows, all values distinct in each role."""
    l = length(n)
    f = n+l
    choices = comb(f, n)
    per_set = Fraction(factorial(n)*rs.SIZES[n], perm(Q, n)**3)
    double = Fraction(choices*comb(n, l)*_seen_codewords(n, 0, 0), 2*perm(Q, f)**3)
    assert 2*double < per_set
    return choices*per_set-2*double, double


def planned(r, s, f):
    """Theoretical admissibility and conservative fee. Not used in S37-G."""
    if f not in BY_FULL:
        return None, 0.
    n = BY_FULL[f]
    if incompatible(n, r, s):
        return None, 0.
    premium = Fraction(perm(f, n)*rs.SIZES[n], perm(Q, n)**3)
    price = ec._up(Fraction.from_float(ec.full_plan(r, s, f)[2])+premium)
    return n, price
