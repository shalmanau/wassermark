"""One-edit certificates for S68. No real model, search or text file required."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import numpy as np

from research.word_pivots.batch import ALPHAS, RULES, required, thresholds
from wassermark.wordcode import MIN_WORDS

RULE_NAMES = ("H", "mask", "triple", "split", "first", "max")
BOS = "#"
UNSEEN = "?"
HOLE = (UNSEEN, -1)


def feature(a, h, p=""):
    """Coarse labels unchanged. A space cannot occur in a normalized word."""
    return ((p + " " + a) if p else a, (h,))


def triples(seq):
    # j indexes the second word, starting at one for the very first edge.
    for j in range(1, len(seq)):
        yield j, seq[j-1][0], seq[j][1], seq[j-2][0] if j > 1 else BOS


def refined(a, h, p, rule, common):
    if rule == "triple" or (rule in ("split", "first", "max") and (a,h) in common):
        return p
    return ""


def relabel(events, terms, rule, common):
    """Use only the revealed prefix and a candidate, never the hidden suffix."""
    def adjust(event):
        if event is None or len(event[1]) != 1:
            return event
        a, h = event[0], event[1][0]
        if a != terms[-1]:
            raise ValueError("projected head has a different previous word")
        return feature(a, h, refined(a, h, terms[-2] if len(terms)>1 else BOS, rule, common))
    return [adjust(e) for e in events]


def render(seq, rule, common):
    """Return scores' descriptors, unresolved incident edges, possible collisions."""
    if rule not in RULE_NAMES:
        raise ValueError("unknown S68 rule")
    cells, hidden = set(), []
    chosen, grouped = {}, defaultdict(set)
    for j, a, h, p in triples(seq):
        if a == UNSEEN or h == -1:
            hidden.append((j,a,h,p))
            continue
        if rule == "mask" and (a,h) in common:
            continue
        value = refined(a,h,p,rule,common)
        if rule == "max":
            grouped[a,h].add(value)
        elif rule == "first":
            chosen.setdefault((a,h), (j, value))
        else:
            cells.add((a,h,(value,)))
    vulnerable = []
    if rule == "max":
        cells.update((a,h,tuple(sorted(v))) for (a,h),v in grouped.items())
    if rule == "first":
        cells.update((a,h,(p,)) for (a,h),(j,p) in chosen.items())
        for i, left, head, prefix in hidden:
            vulnerable.append([(a,h,(p,)) for (a,h),(j,p) in chosen.items()
                               if i < j and p and p != prefix and p != UNSEEN and
                               (left == UNSEEN or a == left) and (head == -1 or h == head)])
    if len(hidden) > 2:
        raise ValueError("only one edited word is supported")
    return cells, len(hidden), vulnerable


def edits(seq):
    """Exhaust deletions. Use a fresh unknown word for the other two edits."""
    for i in range(len(seq)):
        yield "del", seq[:i] + seq[i+1:]
        yield "sub", seq[:i] + [HOLE] + seq[i+1:]
    for i in range(len(seq)+1):
        yield "ins", seq[:i] + [HOLE] + seq[i:]


def needed(seq, rule, common):
    """Include all clean and deletion features. Insertions/substitutions can
    remove contexts but cannot create any new fully known context.
    """
    result = set()
    for doc in [seq, *(seq[:i] + seq[i+1:] for i in range(len(seq)))]:
        for _, a, h, p in triples(doc):
            result.add(feature(a, h, refined(a, h, p, rule, common)))
    return result


def scorer(lookup, width):
    zero = np.zeros(width, dtype=np.int64)
    @lru_cache(maxsize=None)
    def score(cell):
        a, h, contexts = cell
        # The unknown context may coincide with a known one. Counting it as a
        # new one with value zero only decreases the lower bound on max^d.
        best = np.maximum.reduce([lookup[feature(a,h,p)] if p != UNSEEN else zero for p in contexts])
        return np.searchsorted(thresholds(len(contexts),1), best, side="right")
    return score


def floor_for_edit(rule, old, total, altered, common, score):
    after, extra, risks = render(altered, rule, common)
    partial = total.copy()
    for d in old - after:
        partial -= score(d)
    for d in after - old:
        partial += score(d)
    length = len(after) + extra
    yield length, partial
    if rule == "max":
        for used in range(1, extra+1):
            yield length-used, partial-6*used
    if rule == "first" and extra:
        losses = [np.maximum.reduce([score(d) for d in candidates])
                  for candidates in risks if candidates]
        if losses:
            yield length-1, partial - np.maximum.reduce(losses)
        if len(losses) == 2:
            yield length-2, partial - sum(losses)


def envelope(seq, rule, common, lookup, width):
    """Per volume n keep the worst lower bound on the integer sum."""
    scale = np.zeros(width, dtype=np.int64)
    old, unknown, _ = render(seq, rule, common)
    if unknown:
        raise ValueError("cannot score an unspecified original")
    score = scorer(lookup,width)
    total = sum((score(c) for c in old), scale)
    limits = {name:{len(old):total} for name in RULES[:-1]}
    for kind, altered in edits(seq):
        rows = limits[kind]
        for n, s in floor_for_edit(rule,old,total,altered,common,score):
            if n < 0:
                raise ValueError("bad group count")
            rows[n] = np.minimum(rows[n],s) if n in rows else s
    return limits


def accepted(env, count, levels=ALPHAS):
    width = len(next(iter(env["clean"].values())))
    tests = np.ones((len(levels),len(RULES),width), dtype=bool)
    if count < MIN_WORDS:
        return np.zeros_like(tests)
    for i, alpha in enumerate(levels):
        if alpha <= 0:
            tests[i] = False
            continue
        for k, kind in enumerate(RULES[:-1]):
            for n, value in env[kind].items():
                tests[i,k] &= value >= required(n,alpha)
        if count == MIN_WORDS:
            tests[i,1] = False
        tests[i,4] = tests[i,:4].all(0)
    return tests
