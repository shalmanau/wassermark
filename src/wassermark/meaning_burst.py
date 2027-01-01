"""A list decoder for one group rewritten as a variable-length burst.

Only observations from the received text are needed. Never asserts
authenticity. A candidate is *not* a guarantee against different messages
surviving the same checks. See the S209 experiment in research/bursts209.
"""

from __future__ import annotations

from .meaning_channel import GROUP_BITS, CHECKS, admissible, recover, Conflict, Found
from .meaning_contrast import Contrast
from .meaning_spread import Layer, MAX_GROUPS
from .meaning_text import _pieces, WORD_RE
from .meaning_message import pack

BONUS = 2


def windows(observed, k, b=GROUP_BITS):
    """Yield (window start, restored symbol, corrected value) in linear time."""
    if type(k) is not int or k < 0:
        raise ValueError("invalid burst width")
    m = len(observed)
    n = m - k + 1
    if not 1 <= n <= MAX_GROUPS:
        return
    layer = Layer(n, b)
    low = (1 << b) - 1
    check = (1 << layer.r) - 1
    # Position 0 is initially vacant. Terms after the burst are restored to
    # their original indices. The two sums update across overlapping windows.
    value = layer.offset
    col = layer.column
    for j in range(1, n):
        value ^= col(j, observed[j + k - 1])
    for i in range(n):
        x = value & low
        restored = value ^ col(i, x)
        if not restored & check:
            yield i, x, restored >> layer.r
        if i + 1 < n:
            value ^= col(i, observed[i]) ^ col(i + 1, observed[i + k])


def messages(seq, sizes=(2, 3, 4), *, suffix=0):
    guard = CHECKS["P"]
    low = (1 << guard) - 1
    for k in sizes:
        n = len(seq) - k + 1
        for i, x, restored in windows(seq, k):
            if not restored & low:
                message = admissible(restored >> guard, n, guard)
                if message is not None and not (
                    restored >> (guard + pack(message)[1])
                ) & ((1 << suffix) - 1):
                    yield k, i, x, message


def extra(text, sizes=(2, 3, 4), *, suffix=0):
    sizes = tuple(sizes)
    p = _pieces(text)
    if not 1 <= p.n <= MAX_GROUPS + max(sizes, default=0) - 1:
        return
    possible = {
        m
        for k, i, x, m in messages(
            tuple(Contrast(p).symbols(GROUP_BITS)), sizes, suffix=suffix
        )
    }
    if len(possible) > 1:
        return Conflict(tuple(sorted(possible)))
    if possible:
        return Found(possible.pop(), "P", True)


def read(text):
    """Preserve priority of the frozen receiver, except its tentative letters."""
    prior = recover(text)
    if not prior or isinstance(prior, Found) and prior.tentative:
        return extra(text) or prior
    return prior


def receive(text):
    """Studio: reserve two extra checks for speculative 1→2,3,4 splits.

    Check every candidate when the algebraic guard passes but the raw frame
    is invalid. The first valid direct P still has unconditional priority.
    """
    prior = recover(text, exhaustive=True)
    if (
        isinstance(prior, Found)
        and prior.method != "P"
        and len(WORD_RE.findall(text[:140001])) < 8
    ):
        prior = None
    if not prior or isinstance(prior, Found) and prior.tentative:
        return extra(text, suffix=BONUS) or prior
    return prior


def prepared(text, message):
    """Does the emitted P centre incidentally satisfy the longer check?"""
    from .meaning_channel import Protected

    group = Protected(_pieces(text))
    checks = group.layer.r + CHECKS["P"]
    data, bits = pack(message)
    return group.value() % (1 << (checks + bits + BONUS)) == data << checks
