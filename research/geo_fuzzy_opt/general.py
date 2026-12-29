"""Verify the S31-F6 mixture and the equality of all three active constraints."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from math import comb
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from struct import pack

from .audit import PROFILES, table
from .mixed import PARAMS, component, moment, soft_goal, weights


def show(x):
    return dict(exact=str(x), approximation=float(x))


def elementary_check(q, r):
    """Count directly on all competing 2+2 inputs for a small vocabulary."""
    n = list(range(q + 2))
    s = list(range(100, 100 + r + 2))
    original = set(n[:2] + s[:2])
    A = [set((x, *z)) for x in n[2:] for z in combinations(s[2:], 3)]
    B = [set((x, *z)) for x in n[:2] for z in combinations(s[2:], 3)]
    C = [set((x, y, *z)) for x in n[2:] for y in s[:2] for z in combinations(s[2:], 2)]
    den = (q + 2) * (r - 1) + 4 * q
    types = Counter()
    for north, south in product(combinations(n, 2), combinations(s, 2)):
        rival = set((*north, *south))
        shared = rival & original
        if len(shared) > 1:
            continue
        category = "disjoint" if not shared else ("N" if shared & set(n) else "S")
        # No sphere or degree formulas. Enumerate the outcome and the
        # actual intersection test with each competitor separately.
        value = sum(Fraction(w * sum(len(rival & x) >= 3 for x in outcomes), len(outcomes) * den)
                    for w, outcomes in zip((q * (r - 3), 2 * (r - 1), 6 * q), (A, B, C), strict=True))
        if value != Fraction(12, r * den):
            raise ArithmeticError(("Unequal rival probability", rival, value))
        types[category] += 1
    return dict(q=q, r=r, competitors=types, observations=list(map(len, (A, B, C))))


def actual(bits, colors, vertices):
    p = PARAMS[bits]
    rows, steps = component(bits, colors, vertices)
    if len(rows) != p.messages:
        raise ArithmeticError("Wrong number of rows")
    seen = set()
    digest = sha256()
    by_n, by_s = Counter(), Counter()
    for a, b, x, y in rows:
        if not (0 <= a < p.north // 2 <= b < p.north and
                0 <= x < p.south and 0 <= y < p.south and x != y):
            raise ArithmeticError("Invalid indices")
        by_n.update((a, b))
        by_s.update((x, y))
        digest.update(pack("<4H", a, b, x, y))
        for pair in combinations((a, b, x + p.north, y + p.north), 2):
            z = tuple(sorted(pair))
            if z in seen:
                raise ArithmeticError(("Repeated pair", z))
            seen.add(z)
    xn = Fraction(sum(d * (d - 1) for d in by_n.values()), 2 * p.messages)
    ys = Fraction(sum(d * (d - 1) for d in by_s.values()), 2 * p.messages)
    if xn != moment(p.messages, colors) or ys != moment(2 * p.messages, vertices):
        raise ArithmeticError(("Wrong degree moments", xn, ys))
    delta = (max(by_n.values()) - 1) + 2 * (max(by_s.values()) - 1)
    if 2 * delta * max(by_n.values()) >= p.messages:
        raise ArithmeticError("No exchange slack")
    report = dict(sha256=digest.hexdigest(), pairs=len(seen), north=Counter(by_n.values()),
                  south=Counter(by_s.values()), steps=steps, x=show(xn), y=show(ys))
    return xn, ys, report


def risk(p, x, y, i, j, mask):
    """Joint probability via counts of competitors sharing one given label."""
    k = max(3, i + j - 1)
    if sum(mask) >= k:
        return Fraction()
    q, r = p.north - 2, p.south - 2
    new_n = i - sum(mask[:2])
    new_s = j - sum(mask[2:])
    total = Fraction()
    for pos, count in enumerate((x, x, y, y, p.messages - 1 - 2 * x - 2 * y)):
        fixed = mask[pos] if pos < 4 else 0
        n = table(q, new_n, 2 - int(pos < 2))
        s = table(r, new_s, 2 - int(2 <= pos < 4))
        total += count * sum(u * v for a, u in enumerate(n)
                             for b, v in enumerate(s) if a + b + fixed >= k)
    return total


def alternative(bits, moments):
    n, s = weights(bits, soft=True)
    x = y = Fraction()
    p = PARAMS[bits]
    for (a, c), (b, v) in product(zip((n, 1-n), p.colors), zip((s, 1-s), p.vertices)):
        X, Y = moments[c, v]
        x += a * b * X
        y += a * b * Y
    if (x, y) != soft_goal(bits)[:2]:
        raise ArithmeticError("Wrong soft mixture")
    q, r = p.north - 2, p.south - 2
    free = comb(q, 2) * comb(r, 2)
    legal = free + 2 * q * comb(r, 2) + 2 * r * comb(q, 2)
    z = p.messages - 1 - 2 * (x + y)
    if not (z / free == x / (q * comb(r, 2)) == y / (r * comb(q, 2))
            == Fraction(p.messages - 1, legal) == soft_goal(bits)[2]):
        raise ArithmeticError("The soft coefficient was not equalized")
    return dict(choose_colors=show(n), choose_vertices=show(s), X=show(x), Y=show(y),
                legal=legal, per_set=show(z / free))


def check(bits):
    p = PARAMS[bits]
    a, b = weights(bits)
    components = {}
    moments = {}
    x = y = total = Fraction()
    for (u, c), (v, s) in product(zip((a, 1-a), p.colors), zip((b, 1-b), p.vertices)):
        X, Y, report = actual(bits, c, s)
        moments[c,s] = X,Y
        components[f"{c},{s}"] = dict(probability=show(u * v), **report)
        x += u * v * X
        y += u * v * Y
        total += u * v
    if (x, y) != p.goal[:2] or total != 1:
        raise ArithmeticError(("Mixture failure", x, y))
    profiles = {}
    peak = Fraction()
    for i, j in PROFILES:
        masks = [v for v in product((0, 1), repeat=4) if sum(v[:2]) <= i and sum(v[2:]) <= j]
        scores = {v: risk(p, x, y, i, j, v) for v in masks}
        top = max(scores.values())
        profiles[f"{i},{j}"] = dict(masks=len(masks), risk=show(top),
                                    ties=[v for v in masks if scores[v] == top])
        peak = max(peak, top)
    if peak != p.goal[2] or any(risk(p, x, y, 1, 3, v) != peak
                                for v in product((0, 1), repeat=4) if sum(v) <= 1):
        raise ArithmeticError("The equilibrium value is not attained")
    return dict(choose_colors=show(a), choose_vertices=show(b), components=components,
                X=show(x), Y=show(y), profiles=profiles, minimax=show(peak), soft=alternative(bits, moments))


def execute():
    report = dict(small_cases=[elementary_check(6, 3), elementary_check(8, 4)])
    for bits in (8, 16):
        out = check(bits)
        report[bits] = out
        print(bits, "minimax", out["minimax"], "moments", out["X"], out["Y"], flush=True)
        print("weights", out["choose_colors"], out["choose_vertices"], flush=True)
    Path(__file__).with_name("general.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    execute()
