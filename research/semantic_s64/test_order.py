from collections import Counter
from fractions import Fraction
import itertools as it
import json
from pathlib import Path

import pytest

from . import code as c
from . import order as o
from . import panel
from . import order_trial


def _reference(observed, special, n=2):
    # Independent exhaustive enumeration of all allowed dropped subsets on
    # either side, grouped only by the sequence left after masking.
    source = (0,1,2)*n
    delta = [observed.count(a)-n for a in range(3)]

    def choices(line, sign):
        locations = [[i for i, x in enumerate(line) if x == r] for r in range(3)]
        groups = [it.combinations(ids,max(0,sign*delta[r])) for r,ids in enumerate(locations)]
        for full in it.product(*groups):
            deleted = set(it.chain.from_iterable(full))
            keep = tuple(a for j,a in enumerate(line) if j not in deleted)
            mask = tuple(locations[special].index(j) for j in full[special])
            yield keep, mask
    left, right = choices(source,-1), choices(observed,1)
    if delta[special] > 0:
        left, right = right, left
    signatures = {u for u,_ in right}
    return tuple(sorted({m for u,m in left if u in signatures}))


def test_short_alignments():
    # Exhaustive short cases, including no compatible path.
    for size in range(2, 11):
        for labels in it.product(range(3), repeat=size):
            delta = [abs(labels.count(a)-2) for a in range(3)]
            if max(delta) == 2 and delta.count(2) == 1:
                r = delta.index(2)
                assert o.align(labels, r, 2) == _reference(labels,r)


def test_over_budget_and_ambiguous_checks():
    labels = (0,1,2)*14+(1,2)
    tapes = tuple(tuple(i % 4 for i in range(labels.count(a))) for a in range(3))
    plan = o.plan(labels, tapes)
    assert (plan.alignments, plan.candidates, plan.ambiguous) == (15,184,18)
    assert plan.over and plan.price == 0 and not plan.choices
    with pytest.raises(c.Refusal):
        plan.read(c.Book.demo(64399))


def test_ambiguous_paths_and_deduplication():
    labels = (0,1,2)*17+(0,)
    tapes = tuple(tuple(i%4 for i in range(labels.count(a))) for a in range(3))
    plan = o.plan(labels, tapes)
    assert (plan.alignments, plan.candidates, plan.ambiguous) == (17,17,0)
    assert plan.price == Fraction(c.M*17**3,4**48)
    plan = o.plan(labels, tuple((0,)*len(x) for x in tapes))
    assert (plan.alignments, plan.candidates, plan.ambiguous) == (17,1,0)
    assert plan.price == Fraction(c.M,4**48)


def test_class_filter_keeps_only_unique_tapes():
    # Three unpaired (colour, shape) anchors, one spurious. Distinct ways
    # to fill the missing quantities can now share a check label.
    labels = (1,2)+(0,1,2)*7+(1,2)+(0,1,2)*7+(1,2)
    seq = (0,0,0,2,1,2,2,1,0,1,3,3,2,3)
    tapes = (seq, (0,)*17, (1,)*17)
    assert o.align(labels,0) == ((0,8), (0,15), (7,15))
    # Enumerate filled arrays independently of the slicing in sources().
    candidates = set()
    for (i,j), x,y in it.product(((0,8),(0,15),(7,15)), range(4), range(4)):
        row = iter(seq)
        candidates.add(tuple(x if k==i else y if k==j else next(row) for k in range(16)))
    cnt = Counter(map(c._digest, candidates))
    filtered = {(c._digest(x),x) for x in candidates if cnt[c._digest(x)] == 1}
    plan = o.plan(labels, tapes)
    assert set(plan.choices) == filtered
    assert (plan.candidates, plan.ambiguous, len(plan.choices)) == (48,2,46)
    assert not plan.over and plan.price == Fraction(46*c.M,4**48)
    h = next(h for h,n in cnt.items() if n>1)
    assert h not in dict(plan.choices)
    with pytest.raises(c.Refusal):
        plan.read(c.Book((h, c._digest((0,)*16), c._digest((1,)*16)),0))


def test_order_on_clean_and_corrupted():
    b = c.Book.demo(64101)
    raw = "море".encode()
    text = panel.issue(b, raw)
    marks = list(panel.find(text))
    assert o.public(text).read(b) == raw
    for role in range(3):
        slots = [m for m in marks if m.role == role]
        for x,y in it.combinations(slots, 2):
            changed = text[:x.start]+" "+text[x.end:y.start]+" "+text[y.end:]
            plan = o.public(changed)
            assert len(plan.choices) == 16 and plan.price == c.PRICE*16/49
            assert plan.read(b) == raw
        offset = slots[4].start
        phrase = ("two three ", "red yellow ", "circle square ")[role]
        extra = o.public(text[:offset]+phrase+text[offset:])
        assert extra.read(b) == raw
        assert extra.price <= c.PRICE*4/49


def test_outside_and_preserved():
    b = c.Book.demo(64103)
    t = b.write(b"highway")
    assert o.plan((0,1,2)*16,t).read(b) == b"highway"
    assert o.plan((0,1,2)*14,tuple(x[:14] for x in t)).price==0
    assert o.plan((0,1,2)*16,((8,)*16,)*3).price==0
    with pytest.raises(c.Refusal):
        o.public("red "*19)
    path = Path(__file__).parent
    scores = order_trial.summary(path/"replay_b")
    assert scores == json.loads((path/"replay_c"/"transfer.json").read_text())
    assert scores["manual"]["counts"]["joint"] == 7
    assert scores["machine"]["counts"]["joint"] == 24

