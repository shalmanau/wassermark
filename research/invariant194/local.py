"""Count all visible single-word perturbations in I194 and Contrast.

The counts are exact for equality of observable event parities and lower
bounds for the projected fixed-format payload. No access to an edit bank,
language model, original unmarked text, or private state is needed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum

from wassermark.meaning_contrast import _COMBINED, Contrast, _edge, _node
from wassermark.meaning_invariant import _RULES, Invariant, _active, _label, _shape
from wassermark.meaning_text import _pieces

_SHAPES = "!#A123X"


@dataclass(frozen=True)
class Local:
    """Each tuple is ordered as deletion, substitution, then insertion."""

    total: tuple[int, int, int]
    same: tuple[int, int, int]
    rates: tuple[float | None, float | None, float | None]


def _vocabulary(p, profile):
    if profile is Invariant:
        flags = _RULES
        edge = _active

        def node(w):
            return "W" + _label(w) in flags

    elif profile is Contrast:
        flags = _COMBINED
        edge = _edge
        node = _node
    else:
        raise ValueError("use the frozen Invariant or Contrast projection")
    if any(k[0] not in "WFHKLRTPSUQ" for k in flags):
        raise ValueError("a gate is not separable by left or right shape")

    occurrences = defaultdict(int)
    for i, w in enumerate(p.tokens):
        if w.isalpha():
            occurrences[w] |= 1 << i
    active = {}
    out = {}
    into = {}
    # Positions of candidate neutral words divided by shape and by the
    # shape of a neighbour that would create an observable edge.
    masks = defaultdict(int)
    blocked_left = defaultdict(int)
    blocked_right = defaultdict(int)
    neutral = 0
    for w in set(p.tokens) | {""}:
        tag, form = _label(w), _shape(w)
        active[w] = bool(w and node(w))
        if "R" + tag in flags or (len(w) > 4 and "S" + w[-3:] in flags):
            out[w] = _SHAPES
        else:
            out[w] = [s for s in _SHAPES if "P" + s + tag in flags or "T" + form + s in flags]
        if "L" + tag in flags or (len(w) > 4 and "U" + w[-3:] in flags):
            into[w] = _SHAPES
        else:
            into[w] = [s for s in _SHAPES if "Q" + s + tag in flags]
        if active[w] or w not in occurrences:
            continue
        at = occurrences[w]
        neutral |= at
        masks[form] |= at
        for s in out[w]:
            blocked_right[s] |= at
        for s in into[w]:
            blocked_left[s] |= at
    after = {}
    before = {}
    for w in active:
        # Distinct shape masks are disjoint, so their union equals their sum.
        after[w] = neutral & ~(blocked_left[_shape(w)] | sum(masks[s] for s in out[w]))
        before[w] = neutral & ~(blocked_right[_shape(w)] | sum(masks[s] for s in into[w]))
    return dict(occurrences), active, edge, after, before


def _events(left, word, right, active, edge):
    """Terms of the local XOR, omitting the unchanged right node."""
    if word is None:
        return {(left, right)} if edge(left, right) else set()
    terms = {(word,)} if active[word] else set()
    if edge(left, word):
        terms.add((left, word))
    if edge(word, right):
        terms.symmetric_difference_update({(word, right)})
    return terms


def local(text, profile=Invariant):
    p = _pieces(text)
    occurrences, active, edge, after, before = _vocabulary(p, profile)
    sizes = Counter(p.groups)
    frequency = {w: mask.bit_count() for w, mask in occurrences.items()}
    pool = sum(frequency.values())
    sums = [0, 0, 0]
    points = opportunities = 0
    replacements = []
    insertions = []
    for j, w in enumerate(p.tokens):
        group = p.groups[j]
        if sizes[group] < 2 or w not in occurrences:
            continue
        left = p.tokens[j - 1] if j and p.groups[j - 1] == group else ""
        right = p.tokens[j + 1] if j + 1 < len(p.tokens) and p.groups[j + 1] == group else ""
        original = _events(left, w, right, active, edge)
        deleted = _events(left, None, right, active, edge)
        prior = _events(left, None, w, active, edge)
        points += 1
        sums[0] += original == deleted
        available = pool - frequency[w]
        if available == 0:
            continue
        opportunities += available
        # For other words neither new edge can equal an old edge. Thus
        # equality of event parities requires both local event sets empty.
        usual = after[left] & ~(
            occurrences[w] | occurrences.get(left, 0) | occurrences.get(right, 0)
        )
        replaced = (usual & before[right]).bit_count() if not original else 0
        inserted = (usual & before[w]).bit_count() if not prior else 0
        for sub in {left, right}:
            if sub == w or sub not in frequency:
                continue
            if original == _events(left, sub, right, active, edge):
                replaced += frequency[sub]
            if prior == _events(left, sub, w, active, edge):
                inserted += frequency[sub]
        sums[1] += replaced
        sums[2] += inserted
        replacements.append(replaced / available)
        insertions.append(inserted / available)
    rates = (
        sums[0] / points if points else None,
        fsum(replacements) / len(replacements) if replacements else None,
        fsum(insertions) / len(insertions) if insertions else None,
    )
    return Local((points, opportunities, opportunities), tuple(sums), rates)
