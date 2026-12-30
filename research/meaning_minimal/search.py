"""Bounded candidate search with the existing public A/D/B protocol."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from wassermark.meaning_frame import serialize
from wassermark.meaning_protocol import choose, protected, read
from wassermark.meaning_sparse import Found
from wassermark.meaning_style import conflict, guarded
from wassermark.meaning_text import BITS, SEED, Edit, Encoded, _Profile, apply, valid_message

from .rank import Ranker, Score


@dataclass(frozen=True)
class Plan:
    price: float
    delta: int
    edits: tuple[Edit, ...]


def _menus(ranker, profile, width):
    """Keep a cheap representative of each reachable A symbol per sentence.

    The interval includes the boundary transition, just as in the standard
    encoder. A sentence has at most 2**BITS symbols. A density penalty makes
    pruning by prefix cost approximate even before splitting the document.
    """
    groups = defaultdict(list)
    for e in ranker.bank:
        step = profile.delta(e)
        if step is not None:
            a, b, delta = step
            if delta:
                groups[ranker.parts.groups[a]].append((b, a, delta & ((1 << width) - 1), e))

    for g in sorted(groups):
        options = sorted(groups[g], key=lambda option: option[:2])
        ends = [opt[0] for opt in options]
        history = [{0: Plan(0, 0, ())}]
        for _, a, delta, e in options:
            current = history[-1].copy()
            for prev in history[bisect_right(ends, a)].values():
                value = prev.delta ^ delta
                edits = (*prev.edits, e)
                price = sum(ranker.price[x] for x in edits) + ranker.density(edits)
                if value not in current or price < current[value].price:
                    current[value] = Plan(price, value, edits)
            history.append(current)
        if len(history[-1]) > 1:
            yield sorted(history[-1].values(), key=lambda plan: plan.price)


def _half(menus, limit):
    """Keep cheap partial selections and compact back pointers."""
    prices = np.zeros(1, dtype=np.float64)
    values = np.zeros(1, dtype=np.uint64)
    path = []
    for i, menu in enumerate(menus):
        k = len(menu)
        next_size = len(menus[i+1]) if i+1 < len(menus) else 1
        budget = min(limit, (1 << 23) // next_size)
        cost = np.array([p.price for p in menu])
        delta = np.array([p.delta for p in menu], dtype=np.uint64)
        total = (prices[:, None] + cost[None, :]).ravel()
        if total.size > budget:
            kept = np.argpartition(total, budget - 1)[:budget].astype(np.uint32)
        else:
            kept = np.arange(total.size, dtype=np.uint32)
        prices = total[kept]
        values = values[kept // k] ^ delta[kept % k]
        path.append((menu, kept))
    return prices, values, path


def _unpack(path, row):
    for menu, kept in reversed(path):
        row, column = divmod(int(kept[row]), len(menu))
        yield from menu[column].edits


def _join(menus, target, limit, count):
    """Return inexpensive joint selections, before non-additive rescoring."""
    halves = [[], []]
    sizes = [1, 1]
    for menu in sorted(menus, key=len, reverse=True):
        i = int(sizes[0] > sizes[1])
        halves[i].append(menu)
        sizes[i] *= len(menu)
    lp, lv, left = _half(halves[0], limit)
    rp, rv, right = _half(halves[1], limit)
    order = np.lexsort((lp, lv))
    sorted_values = lv[order]
    need = rv ^ np.uint64(target)
    idx = np.searchsorted(sorted_values, need)
    idx = np.minimum(idx, len(order) - 1)
    y = np.flatnonzero(sorted_values[idx] == need)
    x = order[idx[y]]
    for k in np.argsort(lp[x] + rp[y], kind="stable")[:count]:
        choices = (*_unpack(left, x[k]), *_unpack(right, y[k]))
        yield tuple(sorted(choices, key=lambda e: e.start))


def _protected_pool(ranker, message, key):
    """Use only the original protected profile's contributions and frame."""
    p = ranker.parts
    profile = _Profile(p, True, key)
    value, size = serialize(message)
    width = profile.check + size
    if width > min(40, BITS * p.n) or p.n > 64:
        return
    target = ((value << profile.check) ^ profile.value()) & ((1 << width) - 1)
    menus = _menus(ranker, profile, width)
    limit = 1 << min(20, (width+1)//2 + 3)
    for edits in _join(menus, target, limit, count=20):
        if edits:
            yield Encoded(apply(ranker.text, edits), edits, True, width)


@dataclass(frozen=True)
class Candidate:
    packet: Encoded
    method: str
    score: Score

    def order(self):
        return ("ADB".index(self.method), self.score.cost, len(self.packet.edits))


def select(ranker: Ranker, message: str, *, key=SEED):
    """Return winner, conventional reference and number of distinct finalists.

    No modified Edit may escape the search. Even the repriced calls to the
    ordinary writer are mapped back to the exact input objects before use.
    """
    if not valid_message(message):
        return None, None, 0
    source = ranker.text
    original = set(ranker.bank)
    candidates = {}

    def admit(packet):
        if not packet or not packet.edits:
            return None
        if packet.edits in candidates:
            return candidates[packet.edits]
        if not original.issuperset(packet.edits) or apply(source, packet.edits) != packet.text:
            raise ValueError("foreign or inconsistent edit")
        result = read(packet.text, key=key)
        if (not isinstance(result, Found) or result.message != message or result.tentative
                or result.corrected or (result.method == "A") != packet.protected
                or conflict(source, packet)):
            return None
        candidate = Candidate(packet, result.method, ranker.score(packet.edits))
        candidates[packet.edits] = candidate
        return candidate

    def conventional(options):
        return (protected(source, message, options, key=key)
                or choose(source, message, options, key=key))

    def priced(banned=None):
        restore = {replace(e, cost=ranker.price[e]): e for e in ranker.bank if e != banned}
        packet = guarded(source, restore, conventional)
        if packet:
            edits = tuple(restore[e] for e in packet.edits)
            return Encoded(packet.text, edits, packet.protected, packet.width)
        return None

    baseline = admit(guarded(source, ranker.bank, conventional))
    admit(priced())
    for packet in _protected_pool(ranker, message, key):
        admit(packet)

    if candidates:
        best = min(candidates.values(), key=Candidate.order)
        # Sparse protected sets and fallback modes get extra alternatives.
        if sum(x.method == "A" for x in candidates.values()) < 4:
            for e in sorted(best.packet.edits, key=ranker.price.get, reverse=True)[:4]:
                admit(priced(e))
    winner = min(candidates.values(), key=Candidate.order, default=None)
    return winner, baseline, len(candidates)
