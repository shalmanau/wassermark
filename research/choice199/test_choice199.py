"""Small independent checks on interval counts and feasibility certificates."""

from itertools import product
from math import log2
from random import Random
from types import SimpleNamespace

from wassermark.meaning_select import Choice, select

from .bounds import Trial, components, measure
from .delivery import failure


def enumerate_subsets(rows):
    full, valid = set(), []
    for flags in product((False, True), repeat=len(rows)):
        edits = [c for c, use in zip(rows, flags, strict=True) if use]
        value = 0
        for c in edits:
            value ^= c.delta
        full.add(value)
        edits.sort(key=lambda c: c.start)
        if all(a.end <= b.start for a, b in zip(edits, edits[1:])):
            valid.append(value)
    return full, valid


def test_small_counts_and_failures():
    rng = Random(199)
    for _ in range(90):
        rows = []
        for i in range(rng.randint(1, 10)):
            a = rng.randrange(9)
            rows.append(Choice(a, a + rng.randint(1, 4), rng.randint(1, 127), 1.0))
        target = rng.randrange(128)
        case = Trial("I", "tag", 35, target, 0, rows, [])
        out = measure(None, case)
        full, valid = enumerate_subsets(rows)
        allowed = {v for v in full if v % 8 == target % 8}
        local = [len(set(enumerate_subsets(g)[1])) for g in components(rows).values()]
        assert out["rank"] == log2(len(full))
        assert out["upper"] == (log2(len(allowed)) if allowed else None)
        assert out["allowed"] == (target in full)
        assert out["paths"] == round(log2(len(valid)), 4)
        assert out["local"] == round(sum(map(log2, local)), 4)
        assert out["local"] >= round(log2(len(set(valid))), 4)
        take = select(rows, target, case.width)
        assert (take is not None) == (target in valid)
        if take is None:
            reason = failure(rows, case.width, out)
            assert reason in ("outside", "unique", "dynamic")
            assert (reason == "outside") == (target not in full)


def test_duplicate_projected_edit_and_conflict():
    rows = [Choice(0, 3, 1, 3), Choice(0, 3, 1, 1), Choice(1, 4, 2, 1)]
    out = measure(None, Trial("I", "fixed", 32, 3, 0, rows, []))
    assert out["paths"] == 2 and out["rank"] == 2
    assert out["local"] == round(log2(3), 4)
    assert select(rows, 1, 32) == (1,)
    assert select(rows, 3, 32) is None
    assert failure(rows, 32, out) == "unique"


def test_projected_collision_across_touching_regions():
    rows = [Choice(0, 2, 1, 1), Choice(2, 4, 1, 1)]
    p = SimpleNamespace(groups=[0, 0])
    out = measure(p, Trial("P", "fixed", 37, 1, 0, rows, []))
    assert out["paths"] == out["local"] == 2
    assert out["grouped"] == 1
