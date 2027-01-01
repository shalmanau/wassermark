"""Choose visible, non-overlapping edits and verify them with the blind reader."""

from __future__ import annotations

from math import log

from . import meaning_channel as channel
from . import meaning_message as frame
from .meaning_boundary import columns
from .meaning_reviewcost import ReviewCost
from .meaning_text import Encoded, _pieces, apply, valid_message


def offers(text, p, style, bank, mode, value, bits, *, automatic=True):
    """Share the same costs and pool in the blind and agreed-length experiments."""
    if mode == "P" and not 1 <= p.n <= channel.MAX_GROUPS:
        return
    pr = channel.profile(mode, p)
    extra = pr.layer.r if mode == "P" else 0
    check = extra + (channel.CHECKS[mode] if automatic else 0)
    width = bits + check
    if mode == "P":
        if p.n * channel.GROUP_BITS < width:
            return
    elif automatic and len(p.tokens) < 5 * width:
        return
    options, variants = columns(pr, bank, width)
    if not options:
        return
    target = (pr.value() ^ (value << check)) % (1 << width)
    for edits in style.search(options, variants, target, width):
        yield Encoded(apply(text, edits), edits, mode == "P", width)


def send_fixed(text, value, bits, bank, mode="P"):
    """Explicit, prearranged length. A separate experimental contract."""
    if (
        type(bits) is not int
        or not 1 <= bits <= frame.MAX_BITS
        or type(value) is not int
        or not 0 <= value < 1 << bits
    ):
        raise ValueError("invalid fixed payload")
    p = _pieces(text)
    if not p.n or not bank:
        return
    style = ReviewCost(text)
    packets = offers(text, p, style, bank, mode, value, bits, automatic=False)
    for q in sorted(packets, key=lambda x: style.price(x.edits)):
        if channel.receive_fixed(q.text, bits, mode) == value:
            return q


def write(
    text, message, bank, *, modes=channel.PROFILES, compatibility=True, trace=None
):
    """Use a prepared, safety-filtered bank. Preserve legacy short/long formats.

    Reliability only justifies a bounded increase in edit cost. The score is a
    heuristic trained on old reviews and cannot guarantee equivalent meaning.
    """
    if not bank or not valid_message(message):
        return
    p = _pieces(text)
    if not p.n:
        return
    packed = frame.pack(message)
    style = ReviewCost(text)
    selected = []
    if packed:
        for mode in modes:
            packets = offers(text, p, style, bank, mode, *packed)
            best = min(packets, default=None, key=lambda x: style.price(x.edits))
            if best:
                if trace is not None:
                    trace[mode] = best
                # S204. A design trade-off, not a calibrated probability.
                # 35% intact, 40% one word, 25% rewritten local clause.
                # Only P guarantees that last outcome within a single group.
                word, clause = {
                    "P": (1.0, 1.0),
                    "N": (0.8, 0.10),
                    "V": (0.65, 0.05),
                    "R": (0.0, 0.0),
                }[mode]
                penalty = -212 * log(0.35 + 0.4 * word + 0.25 * clause)
                selected.append((style.price(best.edits) + penalty, mode, best))
    for _, mode, packet in sorted(selected, key=lambda x: x[:2]):
        if channel.recover(packet.text) == channel.Found(message, mode):
            return packet
    if compatibility:
        from .meaning_native import write as old_write

        packet = old_write(text, message, bank)
        if packet:
            got = channel.recover(packet.text)
            if (
                isinstance(got, channel.Found)
                and got.message == message
                and not got.corrected
                and not got.tentative
            ):
                return packet
