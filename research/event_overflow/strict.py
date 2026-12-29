"""S40 opt-in research diagnostic at a preselected public order route only."""
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb, nextafter, inf
import json
from pathlib import Path

from wassermark import entities as ep, event_code as ec, event_extra as lex
from wassermark.combined import LIMIT, CombinedResult
from wassermark.event_reader import EventCosts, structured
from wassermark.exercise_reader import CompleteExerciseReader as Old, ExerciseKey
from .reader import OverflowReader, SHAPE, _total
from .plus import BY_FULL, incompatible, planned


HERE = Path(__file__).parent


@dataclass(frozen=True)
class Decision:
    result: CombinedResult
    reason: str


def abstain(reason):
    return Decision(CombinedResult(False, 0, None, 1., reason, ()), reason)


def strict(reader, text, *, alpha=.001, plus=False):
    """Use only the authorized public form. Abstain on every competing reading.

    This opt-in diagnostic never retries another mode on the same invocation.
    The existing R10c evaluation determines the public route and prior answer.
    """
    if alpha not in (.001, .01):
        raise ValueError("Choose .001 or .01")
    rows = lex.extract(text)
    shape = ec.shape(rows)
    r, s, f = shape
    if not (shape == SHAPE or plus and f in BY_FULL):
        return abstain("unsupported-form")
    n = BY_FULL[f]
    if incompatible(n, r, s):
        return abstain("incompatible-length")
    if n == 8:  # F=11, old route has no event options or prior price.
        return abstain("no-event-route")
    old = Old.evaluate(reader, text)
    if not isinstance(old.costs, EventCosts):
        return abstain("no-event-route")
    prior = old.decide(alpha)
    fee = _total(old.costs.events, rows) if n==2 and shape==SHAPE else planned(*shape)[1]
    prices = replace(old.costs, events=fee)
    if prices.total > LIMIT:
        return abstain("insufficient-budget")
    slots = set(reader.events._exact(tuple(row for row in rows if None not in row), n))
    if len(slots) > 1:
        return abstain("two-orders")
    if not slots:
        return Decision(prior, "previous")
    data = ec.extract_bytes(slots.pop())
    value = int.from_bytes(data, "big") if data is not None else None
    bits = 8*len(data or b"")
    if prior.detected:
        if (bits, value) != (prior.bits, prior.value):
            return abstain("channels-disagree")
        return Decision(prior, "agreement")
    hit = ec.EventResult(True, bits, value, fee, "presence" if data is None else "payload",
                         s, n, 0)
    return Decision(structured(prices,hit,"events").decide(alpha), "extra")


def lattice():
    """Enumerate all attainable upper costs with a symmetric hypergeometric formula."""
    denom = comb(ep.Q, 2)**3
    cap = denom//(1000*ep.L)
    assert (cap+1)*ep.L*1000 > denom
    hist = [(comb(ep.Q-i, 2), i*(ep.Q-i), comb(i, 2)) for i in range(ep.Q+1)]
    maximum = 0
    count = 0
    for a, b, c in combinations_with_replacement(range(ep.Q+1), 3):
        x0, x1, x2 = hist[a]
        y0, y1, y2 = hist[b]
        z0, z1, z2 = hist[c]
        h6 = x2*y2*z2
        h5 = h6+x1*y2*z2+x2*y1*z2+x2*y2*z1
        h4 = h5+x0*y2*z2+x2*y0*z2+x2*y2*z0+x1*y1*z2+x1*y2*z1+x2*y1*z1
        for t, h in ((4,h4), (5,h5), (6,h6)):
            if maximum < h <= cap:
                maximum, profile = h, (a, b, c, t)
        count += 1
    assert count == comb(ep.Q+3, 3)
    costs = []
    for n in range(2, 8):
        from .plus import length, profiles
        for r, s in profiles(n):
            new, price = planned(r, s, n+length(n))
            if new is not None:
                costs.append(price)
    entity = nextafter(maximum*ep.L/denom, inf)
    assert ep.bound(profile[:3], profile[3]) == entity
    upper = EventCosts(0.,0.,0.,entity,max(costs)).total
    assert upper < LIMIT
    return dict(triples=count, integer_cap=cap, actual_max=maximum, shape=profile,
                old_entity_max=entity, max_supplemented_events=max(costs), total_upper=upper)


def demonstration():
    key = ExerciseKey.demo(637511)
    reader = OverflowReader(None, key)
    original = reader.events.encode(b"\x00\x00")
    second = ep.select(key.entities, 8, 7)
    report = {}
    for lang in ("en", "ru"):
        doc = lex.render(original+second, lang)
        assert tuple(lex.extract(doc)) == original+second
        old = Old.evaluate(reader, doc).decide()
        preserved = reader.evaluate(doc).decide()
        safe = strict(reader, doc)
        assert old == preserved and (old.bits, old.value) == (8,7)
        assert safe.reason == "channels-disagree" and not safe.result.detected
        report[lang] = dict(prior=[old.bits, old.value], after=safe.reason, p=old.p)
    return report


def clean_exact():
    """Conditional S17 wrong-answer probability with two visible S17 terms per role."""
    rows = ((160,160,160), (161,161,161), (0,0,0), (1,1,1))
    reader = OverflowReader(None, ExerciseKey.demo(637511))
    for lang in ("en","ru"):
        text = lex.render(rows,lang)
        assert lex.extract(text) == rows
        old = Old.evaluate(reader,text)
        assert isinstance(old.costs, EventCosts)
        assert old.costs.entities == ep.bound((2,2,2), 5)
    h = ep.tail_count((2,2,2),5)
    assert h == 949
    p17 = Fraction((ep.L-1)*h, ep.C**3)
    return dict(h=h, exhaustive_per_number=str(p17), wrong_prior=float(p17))


if __name__ == "__main__":
    result = dict(construction=demonstration(), clean=clean_exact(), pricing=lattice())
    print(result)
    (HERE/"strict.json").write_text(json.dumps(result, indent=2)+"\n")
