"""Simultaneous structural guarantees for Ranked and a competing Contrast reader."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

from wassermark.meaning_contrast import _COMBINED, _node
from wassermark.meaning_invariant import _label
from wassermark.meaning_text import _pieces

from .multiple import Survival, bound, rows


def translated(tokens):
    """Express detailed Contrast events on the finite source vocabulary."""
    if any(g[0] not in "WFHKLRTPSUQAB" for g in _COMBINED):
        raise ValueError("untranslated Contrast relation")
    gates = set()
    if "A" in _COMBINED:
        gates.add("D1")
    if "B" in _COMBINED:
        gates.add("D2")
    for gate in _COMBINED:
        if gate[0] == "T":
            gates.add(gate.replace("A", "L"))
    for v in set(tokens) | {""}:
        if v and _node(v):
            gates.add("W" + v)
        label = _label(v)
        if "R" + label in _COMBINED or (len(v) > 4 and "S" + v[-3:] in _COMBINED):
            gates.add("L" + v)
        if "L" + label in _COMBINED or (len(v) > 4 and "U" + v[-3:] in _COMBINED):
            gates.add("R" + v)
        for old, new in zip("!#A123X", "!#L123X"):
            if "P" + old + label in _COMBINED:
                gates.add("Y" + new + v)
            if "Q" + old + label in _COMBINED:
                gates.add("X" + new + v)
    return frozenset(gates)


@dataclass(frozen=True)
class Joint:
    both: Survival
    one: Survival
    ranked: Survival


def _convolve(a, b, degree):
    out = [0] * (min(degree, len(a) + len(b) - 2) + 1)
    for i, x in enumerate(a):
        if not x:
            continue
        for j, y in enumerate(b):
            if i + j > degree:
                break
            out[i + j] += x * y
    return out


def _add(a, b):
    return [x + y for x, y in zip(a, b, strict=True)]


def _rescale(counts, degree, weights, scale):
    part = bound(counts, degree, weights)
    assert scale % part.scale == 0
    ratio = scale // part.scale
    return [v * ratio**k for k, v in enumerate(part.mass)]


def joint(
    text, active, limit=10, *, weights=(1, 1, 1), include_singletons=True, safe_groups=frozenset()
):
    """Bound simultaneous preservation at N, P+N, and P+N with one P exception.

    safe_groups is a caller-provided set of group indices. Each one must be
    proved harmless even after an arbitrary change to its P symbol with all
    other P symbols fixed. Changes which preserve both projections always
    count, regardless of the safe set. Length and framing are caller checks.
    """
    base = frozenset(active)
    merged = base | translated(_pieces(text).tokens)
    n_rows = rows(text, base, include_singletons=include_singletons)
    np_rows = rows(text, merged, include_singletons=include_singletons)
    ranked = bound(n_rows, limit, weights)
    if not safe_groups or len(ranked.mass) < 2:
        both = bound(np_rows, limit, weights)
        return Joint(both, both, ranked)
    scale = ranked.scale
    safe = frozenset(safe_groups)
    degree = len(ranked.mass) - 1
    zero = [1]
    one = [0]
    start = 0
    for g, items in groupby(np_rows, key=lambda q: q[1]):
        block = tuple(items)
        end = start + len(block)
        a = _rescale(block, degree, weights, scale)
        one = _convolve(one, a, degree)
        if g in safe:
            b = _rescale(n_rows[start:end], degree, weights, scale)
            extra = [y - x for x, y in zip(a, b, strict=True)]
            assert min(extra) >= 0
            one = _add(one, _convolve(zero, extra, degree))
        zero = _convolve(zero, a, degree)
        start = end
    assert start == len(n_rows)
    both = Survival(ranked.targets, scale, tuple(zero))
    allowed = Survival(ranked.targets, scale, tuple(_add(zero, one)))
    return Joint(both, allowed, ranked)
