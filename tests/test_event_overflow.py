"""Independent bounds, refusal and untouched R10c routes for S37."""
from dataclasses import replace
from fractions import Fraction
from itertools import permutations
import math

import pytest

from research.event_overflow import reader as s, verify
from wassermark import event_code as ec, event_extra as lex
from wassermark.event_reader import EventCosts, structured
from wassermark.exercise_reader import CompleteExerciseReader, ExerciseKey


@pytest.fixture(scope="module")
def reader():
    return s.OverflowReader(None, ExerciseKey.demo(864901))


def test_polynomial_histogram_and_interval_proof():
    assert verify.overlaps()["maximum"][6] == 2
    assert verify.exact_hist()["attaining_rivals"] == 39


def test_small_exhaustive():
    result = verify.toy()
    assert result["conditional_profiles"] == 16384
    assert result["keys"] == 13824


@pytest.mark.parametrize("data", [None, b"\x00", b"\x00\x00", b"\x00q", b"\xff\xff"])
def test_any_order_repeats_and_rounding(reader, data):
    code = reader.events
    a, b = code.encode(data)
    for rows in permutations((a, b, a, b)):
        extra = s.extra_price(rows)
        assert extra == Fraction(2*s.M, math.perm(s.Q, 2)**3)
        old = ec.full_plan(*s.SHAPE)[2]
        new = s.read(code, rows)
        assert not code.read(rows).detected and new.detected and new.data == data
        assert Fraction.from_float(new.p) >= Fraction.from_float(old) + extra
        assert not s.read(code, rows, alpha=old).detected
        assert s.read(code, rows, alpha=new.p) == new


def test_ambiguous_pairs_must_abstain(reader):
    code = reader.events
    rows = code.encode(None) + code.encode(b"\x00")
    for order in permutations(rows):
        assert s.read(code, order).reason == "conflict"
        assert not code.read(order).detected
    assert len(set(code._exact(rows, 2))) == 2


def test_preserve_old_answers(reader):
    code = reader.events
    for n in range(3, 7):
        data = bytes(n)
        rows = code.encode(data)
        rows = rows[:4] if n >= 4 else rows + (rows[0],)
        old = code.read(rows)
        assert old.detected and old.data == data
        assert old == s.read(code, rows)
        assert not tuple(code._exact(rows, 2))


def test_premium_only_four_complete_rows(reader):
    code = reader.events
    rows = code.encode(None)
    for extra in ((), rows[:1], rows*2, (rows[0], (7, 3, None)), (*rows, (9, None, 4))):
        assert s.extra_price(rows+extra) == 0
        assert code.read(rows+extra) == s.read(code, rows+extra)
    with pytest.raises(ValueError):
        s.read(ec.EventCode(code.key, version="insert", fixed=2), rows)
    with pytest.raises(ValueError):
        s.read(ec.EventCode(code.key, version="plus"), rows)
    with pytest.raises(ValueError):
        s.read(code, rows, alpha=2)
    with pytest.raises(ValueError):
        s.read(code, ((1, False, 4),)*4)


def test_combined_preserves_prices_and_priority(reader):
    rows = reader.events.encode(b"\x00")*2
    doc = lex.render(rows)
    base = CompleteExerciseReader.evaluate(reader, doc)
    assert isinstance(base.costs, EventCosts) and not base.structured
    new = reader.evaluate(doc)
    for alpha in (.001, .01):
        hit = new.decide(alpha)
        assert hit.detected and hit.bits == 8 and hit.value == 0
        assert hit.p == new.costs.total > base.costs.total
    # A previous entity observation stays at its original price. A branch
    # without enough remaining budget cannot even use the extra result.
    e = ec.EventResult(True, 0, None, .0001, "presence", 6)
    costs = replace(base.costs, entities=.0001)
    prior = structured(costs, e, "entities")
    assert reader._after(doc, prior) is prior
    full = structured(replace(costs, entities=.001-costs.events-1.e-12))
    assert full.costs.total <= .001
    assert reader._after(doc, full) is full
    ambiguous = lex.render(reader.events.encode(None) + reader.events.encode(b"\x00"))
    assert reader.evaluate(ambiguous) == CompleteExerciseReader.evaluate(reader, ambiguous)
