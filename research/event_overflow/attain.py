"""S37+ one-revelation calculation for all seven short-message sizes."""
from fractions import Fraction
from itertools import combinations, permutations
from math import perm, prod
import json
from pathlib import Path

from wassermark import event_polynomial as rs
from .plus import conditional, length, Q


def sharp(n):
    """Check all simultaneous witnesses by interpolation in the actual field."""
    l = length(n)
    k = rs.DIM[n]
    field = rs.INSERT_PRIME[n]
    source = rs.SIZES[n]-1
    old = rs.encode(n, source, rs.INSERT_PRIME)
    highest = source//field**(k-1)
    # The pairs are (index of original copied row, retained role).
    # If two distinct roles are copied from row 0, both go to one new order.
    copy = {2: ((0, 0), (1, 0)), 3: ((0, 0),), 4: (), 5: ((0, 0), (0, 1)),
            6: ((0, 0),), 7: ()}[n]
    fixed = len({i for i, a in copy})
    shared = [sum(a==j for i, a in copy) for j in range(3)]
    known = tuple(3*i+a for i, a in copy)
    assert 3*(n-l)+len(known) == k-1
    variants = counterparts = 0
    for tail in permutations(range(fixed, n), l-fixed):
        assigned = tuple(range(fixed)) + tail
        equal = tuple(sorted(known + tuple(t for t in range(3*n) if t//3 not in assigned)))
        # Every complete lower block supplies one valid rival.
        seen = set()
        for high in range(highest):
            points = [(i, (old[i] - high*pow(i, k-1, field)) % field) for i in equal]
            low = rs.interpolate(points, field)
            rival = high * field**(k-1) + sum(a * field**i for i, a in enumerate(low))
            seen.add(rival)
            assert 0 <= rival < source
            new = rs.encode(n, rival, rs.INSERT_PRIME)
            assert tuple(i for i, v in enumerate(new) if old[i] == v) == equal
        assert len(seen) == highest
        variants += 1
        counterparts += len(seen)
    den = prod(perm(Q-n, l-c) for c in shared)
    result = Fraction(counterparts, den)
    assert result == max(conditional(n).values())
    return dict(n=n, slot=source, assignments=variants, per_assignment=highest,
                compatible=counterparts, shared=shared, exact=str(result), value=float(result))


def _projection(jset):
    """Differences in the 16 systematic digits at a fixed set of retained rows."""
    roots = [3*i+j for i in jset for j in range(3) if 3*i+j < 23]
    return [prod(i-x for x in roots)%23 for i in range(16)]


def _digit_masks():
    """Mask of nonzero scalars for a given systematic digit and coefficient."""
    return [[sum(1 << (u-1) for u in range(1, 23) if (x + u*v)%23 < 18)
             for x in range(18)] for v in range(23)]


def _max_mask(blocks, full):
    """Select one mask per digit to maximize surviving scalar shifts."""
    best = 0

    def visit(current, rest):
        nonlocal best
        if current.bit_count() <= best:
            return
        choices = None
        keep = []
        for masks in rest:
            branch = {current & m for m in masks}
            if current in branch:
                # The corresponding digit choice satisfies all remaining shifts.
                continue
            if choices is None or len(branch) < len(choices):
                choices = branch
                idx = len(keep)
            keep.append(masks)
        if not keep:
            best = current.bit_count()
            return
        del keep[idx]
        for cand in sorted(choices, key=int.bit_count, reverse=True):
            visit(cand, keep)

    visit(full, blocks)
    return best


def eight():
    """A verifiable sharper upper bound plus a direct lower witness for 64 bits."""
    top = (rs.SIZES[8]-1)//18**15
    masks = _digit_masks()
    cap = simple = lower = 0
    hist = {}
    for jset in combinations(range(8), 5):
        delta = _projection(jset)
        assert any(delta)
        if delta[-1]:
            # At most top+1 choices incl. original for the most significant digit.
            max_alt = top
            simple += top
        else:
            # Ignore the global range cut on the shortened words. A shift
            # and its negative allow the same family of masks via x -> 17-x.
            values = sorted({min(x, 23-x) for x in delta if x})
            max_alt = _max_mask([masks[v] for v in values], (1 << 22)-1)
            simple += 17
        cap += max_alt
        hist[max_alt] = hist.get(max_alt, 0)+1
        slot = 4652037799046312677
        x = rs.encode(8, slot, rs.INSERT_PRIME)
        available = 0
        for scalar in range(1, 23):
            digits = [(x[i]+v*scalar)%23 for i, v in enumerate(delta)]
            if max(digits) >= 18:
                continue
            y = sum(val*18**i for i, val in enumerate(digits))
            if y >= rs.SIZES[8]:
                continue
            word = rs.encode(8, y, rs.INSERT_PRIME)
            equal = tuple(i for i in range(24) if x[i] == word[i])
            assert equal == tuple(3*i+a for i in jset for a in range(3))
            available += 1
        assert available <= max_alt
        lower += available
    divisor = perm(179, 3)**3
    assert 0 < lower <= cap < simple < 56*17
    return dict(histogram=hist, basic=56*17, top_bound=simple, mask_bound=cap,
                witness=slot, lower_witness=lower, lower=6*lower/divisor, upper=6*cap/divisor,
                upper_rational=str(Fraction(6*cap, divisor)))


def report():
    return dict(sharp=[sharp(n) for n in range(2, 8)], other=eight())


if __name__ == "__main__":
    result = report()
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)
