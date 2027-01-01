"""Solve local alternatives before combining sentence colours for S194."""

from __future__ import annotations

from math import log2

from wassermark.meaning_orbit import COLUMNS, Local, fold, symbols
from wassermark.meaning_text import Encoded, _pieces, apply


from wassermark.meaning_unordered import local_options, solve, Option as Option


def alternatives(text, bank):
    """Each group's DP has only 128 states. Keep cheapest path per colour."""
    p = _pieces(text)
    seq = tuple(symbols(p))
    return local_options(text, bank, p, seq, Local(p), COLUMNS, fold)


def write(text, geometry, channel, payload, budget=18):
    origin, buckets = geometry
    target = (origin ^ channel.frame(payload)) & ((1 << channel.width) - 1)
    if sum(log2(len(g)) for g in buckets) + 6 < channel.width:
        return
    edits = solve(buckets, target, channel.width, budget)
    if not edits:
        return
    marked = apply(text, edits)
    assert channel.read(marked) == (payload, False)
    return Encoded(
        marked, tuple(sorted(edits, key=lambda e: e.start)), True, channel.width
    )
