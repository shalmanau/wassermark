"""Common affine basis, common guard, canonical cell versus full source interval."""

from dataclasses import dataclass
from wassermark.meaning_rank import Ranked
from wassermark.meaning_text import _pieces, apply, Encoded, valid_message
from wassermark.meaning_reviewcost import ReviewCost, surcharge
from wassermark.meaning_boundary import columns
from wassermark.meaning_compact import _Interval, _model, _Invalid, _reverse
from wassermark.word_payload import _indices
from research.balls206.packing import independent
from .ordered import Ordered
from .probe import WIDTH, MASK, interval


def decode(t, wide):
    value = Ranked(_pieces(t)).value()
    if value % 2048 != 512:
        return
    try:
        msg = _model().transfer(_Interval(value >> 11))
        if not valid_message(msg):
            return
    except _Invalid:
        return
    cells = interval(msg)
    if not cells:
        return
    a, b = cells[int(wide)]
    point = _reverse(value & MASK, WIDTH)
    if a <= point < b:
        return msg


def prepare(t, bank):
    r = Ranked(_pieces(t))
    choices, variants = columns(r, bank, WIDTH)
    style = ReviewCost(t)
    order = sorted(
        range(len(choices)),
        key=lambda j: (
            choices[j].cost + style.local(variants[j]) + surcharge(variants[j].kind),
            choices[j].end,
        ),
    )
    _, chosen = independent(order, choices)
    rows = sorted(_indices(chosen), key=lambda j: choices[j].start)
    return Prepared(
        t,
        Ordered(
            WIDTH,
            _reverse(r.value() & MASK, WIDTH),
            [_reverse(choices[j].delta, WIDTH) for j in rows],
        ),
        [variants[j] for j in rows],
        style,
    )


@dataclass
class Prepared:
    text: str
    space: Ordered
    edits: list
    style: ReviewCost

    def send(self, message):
        cells = interval(message)
        if not cells:
            return None, None
        best = None
        emitted = []
        for wide, span in enumerate(cells):
            indexes = self.space.window(*span)
            # Fixed and bounded sampling; the old candidate is always retained.
            n = min(indexes.stop - indexes.start, 12)
            for k in range(n):
                j = indexes.start + (indexes.stop - indexes.start - 1) * k // max(
                    n - 1, 1
                )
                point, mask = self.space.select(j)
                if not mask:
                    continue
                ops = tuple(self.edits[i] for i in _indices(mask))
                price = self.style.price(ops)
                if best is None or price < best[0]:
                    best = (price, ops)
            if best is None:
                emitted.append(None)
            else:
                result = Encoded(apply(self.text, best[1]), best[1], False, WIDTH)
                assert decode(result.text, wide) == message
                emitted.append(result)
        return tuple(emitted)
