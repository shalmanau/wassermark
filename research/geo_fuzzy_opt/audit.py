"""Independent exact risk audit. No dependency on the S31-F3/F4 scoring code."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
from struct import pack

from .edges import M, NORTH, SOUTH, build

N, S = 2800, 660
P = Fraction(4, (N - 2) * (S - 2) * (S - 3))
OPTIMUM = (65094 * 3) * P
PROFILES = ((1, 2), (2, 1), (1, 3), (2, 2), (3, 1), (2, 3), (3, 2))


def show(p):
    return dict(numerator=p.numerator, denominator=p.denominator, proportion=float(p))


def table(n, observed, draws):
    """Polynomial for how many of the drawn names belong to the observation."""
    return tuple(Fraction(comb(observed, x) * comb(n - observed, draws - x), comb(n, draws))
                 for x in range(draws + 1))


def risk(degrees, visible, i, j):
    k = max(3, i + j - 1)
    if sum(visible) >= k:
        return Fraction()
    cn = i - sum(visible[:2])
    cs = j - sum(visible[2:])
    common = [d - 1 for d in degrees]
    result = Fraction()
    # Slot 4 denotes a disjoint competitor, slots 0..3 a shared name.
    for slot, multiplicity in enumerate([*common, M - 1 - sum(common)]):
        fixed = visible[slot] if slot < 4 else 0
        other_n = 1 if slot in (0, 1) else 2
        other_s = 1 if slot in (2, 3) else 2
        for x, u in enumerate(table(N - 2, cn, other_n)):
            for y, v in enumerate(table(S - 2, cs, other_s)):
                if x + y + fixed >= k:
                    result += multiplicity * u * v
    return result


def verify(rows):
    if len(rows) != M:
        raise ArithmeticError("Wrong number of rows")
    degree = Counter()
    seen = set()
    digest = sha256()
    for row in rows:
        a, b, x, y = row
        if not (NORTH <= a < NORTH + 1400 <= b < SOUTH
                and SOUTH <= x < SOUTH + S and SOUTH <= y < SOUTH + S and x != y):
            raise ArithmeticError("Invalid row")
        for u, v in combinations(row, 2):
            pair = tuple(sorted((u, v)))
            if pair in seen:
                raise ArithmeticError(("Repeated pair", pair))
            seen.add(pair)
        degree.update(row)
        digest.update(pack("<4H", *row))

    north = Counter(degree[i] for i in range(NORTH, SOUTH))
    south = Counter(degree[i] for i in range(SOUTH, SOUTH + S))
    if (north != {0: 10, 46: 58, 47: 2732} or south != {0: 1, 198: 69, 199: 590}):
        raise ArithmeticError((north, south))
    distinct = Counter(tuple(degree[x] for x in row) for row in rows)
    if any((u < 199 or v < 199) and (a, b, u + v) != (47, 47, 397)
           for a, b, u, v in distinct):
        raise ArithmeticError("Unexpected low-degree intersection")

    counts = dict(N=north, S=south, pairs=len(seen), rows=M, digest=digest.hexdigest(),
                  types={str(t): v for t, v in sorted(distinct.items())})
    return distinct, counts


def check():
    rows, swaps = build()
    distinct, counts = verify(rows)
    cases = {
        "N_above_47": Fraction(3 * 47, comb(S - 2, 2)),
        "S_above_199": (M - 1 + 199 * (S - 5) - 46) * P,
        "both_bounded": 3 * (M - 1 - 46 - 197 - 198) * P,
    }
    if min(cases.values()) != OPTIMUM:
        raise ArithmeticError("Incorrect lower bound")
    summary = {}
    peak = shuffled_peak = Fraction()
    for i, j in PROFILES:
        masks = [v for v in product((0, 1), repeat=4) if sum(v[:2]) <= i and sum(v[2:]) <= j]
        p, d, visible = max((risk(d, v, i, j), d, v) for d in distinct for v in masks)
        shuffled = max(sum(n * risk(c, v, i, j) for c, n in distinct.items()) / M
                       for v in masks)
        shuffled_peak = max(shuffled_peak, shuffled)
        summary[f"{i},{j}"] = dict(masks=len(masks), degrees=d, visible=visible,
                                   risk=show(p), shuffled=show(shuffled))
        peak = max(peak, p)
    if peak != OPTIMUM:
        raise ArithmeticError(("Minimax gap", peak, OPTIMUM))
    if not shuffled_peak == Fraction(1066487461, 1651496534016) < peak:
        raise ArithmeticError(("Unexpected randomized-index risk", shuffled_peak))
    return dict(construction=counts, swaps=swaps, shuffled_peak=show(shuffled_peak),
                bounds={k: show(p) for k, p in cases.items()}, profiles=summary,
                optimum=show(OPTIMUM))


if __name__ == "__main__":
    report = check()
    Path(__file__).with_name("audit.json").write_text(json.dumps(report, indent=2) + "\n")
    for k, p in report["profiles"].items():
        print(k, p["risk"]["proportion"], p["degrees"], p["visible"])
    print("minimum", report["optimum"])
