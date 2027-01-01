"""Structural certificate for the mixed-granularity Ranked projection.

Changing a contiguous span preserves the projection if the XOR of all
active event identities is unchanged. For one substitution/insertion these
counts can be found with sets of token positions rather than a quadratic
number of feature extractions. A disappearing group is charged as a failure.
See research/cert203 for the proof, validation and benchmark.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum

from .meaning_rank import shape
from .meaning_text import _pieces

_FORMS = "!#L123X"
_ANY = frozenset(_FORMS)
_NONEMPTY = _ANY - {"!"}
_EMPTY = frozenset()
_INDIVIDUAL = "WSFLRYXTACD"


@dataclass(frozen=True)
class Local:
    """Totals, structural successes and rates in delete, replace, insert order.

    Each eligible target has equal weight. For each target, every alphabetic
    occurrence of another word form has equal weight. Thus interchanging the
    two averages, or simply dividing same by total, is not always correct.
    Rates are floating-point approximations, or None for an empty channel.
    Singletons counts alphabetic single-token groups, even if not selected.
    """

    total: tuple[int, int, int]
    same: tuple[int, int, int]
    rates: tuple[float | None, float | None, float | None]
    singletons: int


def _node(w, active):
    if not w:
        return frozenset()
    terms = set()
    if "W" + w in active:
        terms.add(("W" + w, ""))
    if len(w) >= 4 and not w.isdecimal():
        for k in (2, 3, 4):
            suffix = w[-k:]
            if "B" + suffix in active:
                terms.add(("B" + suffix, ""))
            if "S" + suffix in active:
                terms.add(("S" + suffix, w))
        if "F" + w[:4] in active:
            terms.add(("F" + w[:4], w))
    return frozenset(terms)


class _Masks:
    """Compile the two endpoint filters and the possible shared observations."""

    def __init__(self, p, active):
        gates = frozenset(active)
        if any(not gate or gate[0] not in _INDIVIDUAL + "Bxytdhpq" for gate in gates):
            raise ValueError("unknown observation gate")
        self.gates = gates
        self.memo = {}
        occ = defaultdict(int)
        for i, w in enumerate(p.tokens):
            if w.isalpha():
                occ[w] |= 1 << i
        self.occ = dict(occ)
        self.freq = {w: m.bit_count() for w, m in occ.items()}
        vocab = set(p.tokens) | {""}
        self.forms = {w: shape(w) for w in vocab}
        self.nodes = {w: _node(w, gates) for w in vocab}
        self.buckets = defaultdict(int)
        self.form_bits = defaultdict(int)
        self.tails = defaultdict(int)
        self.head = defaultdict(int)
        self.end = defaultdict(int)
        self.suffix = [None, defaultdict(int), defaultdict(int)]
        self.has_t = any(g[0] == "t" for g in gates)
        self.detailed = tuple(i for i in (1, 2) if "D" + str(i) in gates)
        self.coarse = tuple(i for i in (1, 2) if "d" + str(i) in gates)
        self.tmap = {}
        self.pivots = {w: "p" + w if w and len(w) < 5 and "p" + w in gates else None for w in vocab}
        self.paired = {w: "q" + w if w and len(w) < 5 and "q" + w in gates else None for w in vocab}
        for w, bits in occ.items():
            terms = self.nodes[w]
            if any(g[0] != "B" for g, _ in terms):
                continue
            self.buckets[frozenset(g for g, _ in terms)] |= bits
            self.form_bits[self.forms[w]] |= bits
            self.tails[w[-2:]] |= bits
            long = len(w) >= 4
            if long:
                for i in (1, 2):
                    self.suffix[i][w[-i:]] |= bits
            h = "h1" + w[-2:]
            e = "h0" + w[-2:]
            self.head[h if long and h in gates else None] |= bits
            self.end[e if long and e in gates else None] |= bits
        # Index a gate by its fixed side. The set names the forms of
        # the opposite side that make the gate fire. T uses two forms.
        index = defaultdict(set)
        for label in gates:
            if label[0] in "XxYyAC" and len(label) > 1 and label[1] in _ANY:
                index[label[0] + label[2:]].add(label[1])
            elif label[0] == "T" and len(label) == 3 and label[1] in _ANY and label[2] in _ANY:
                index[label[:2]].add(label[2])
        self._endpoints(vocab, index)

    def _endpoints(self, vocab, index):
        def bits(forms):
            return sum(self.form_bits[s] for s in forms)

        # A non-neighbour candidate may not appear in a detailed event, or
        # as the literal (variable) side of an x/y/p/q trigger. Within the
        # remaining vocabulary, the other endpoint needs only a shape test.
        after_forbidden = defaultdict(int)
        before_forbidden = defaultdict(int)
        self.after = {}
        self.before = {}
        self.x_none = {}
        self.y_none = {}
        self.left = {}
        self.right = {}
        self.global_events = bool(self.detailed or self.coarse or self.has_t)
        for w in vocab:
            mask = self.occ.get(w, 0)
            x = index.get("x" + w, _EMPTY)
            y = index.get("y" + w, _EMPTY)
            outgoing = (
                _ANY
                if "L" + w in self.gates
                else (
                    index.get("Y" + w, _EMPTY)
                    | index.get("T" + self.forms[w], _EMPTY)
                    | (index.get("A" + w[-2:], _EMPTY) if len(w) >= 4 else _EMPTY)
                )
            )
            incoming = (
                _ANY
                if "R" + w in self.gates
                else (
                    index.get("X" + w, _EMPTY)
                    | (index.get("C" + w[-2:], _EMPTY) if len(w) >= 4 else _EMPTY)
                )
            )
            self.left[w] = (
                (outgoing, y, self.pivots[w]) if outgoing or y or self.pivots[w] else None
            )
            self.right[w] = (
                (incoming, x, self.paired[w]) if incoming or x or self.paired[w] else None
            )
            self.after[w] = bits(outgoing)
            self.before[w] = bits(incoming)
            self.y_none[w] = ~bits(y)
            self.x_none[w] = ~bits(x)
            for s in outgoing | y | (_NONEMPTY if self.pivots[w] else _EMPTY):
                before_forbidden[s] |= mask
            for s in incoming | x | (_NONEMPTY if self.paired[w] else _EMPTY):
                after_forbidden[s] |= mask
        for w in vocab:
            self.after[w] = ~(self.after[w] | after_forbidden[self.forms[w]])
            self.before[w] = ~(self.before[w] | before_forbidden[self.forms[w]])

    def edge(self, a, b):
        # Any detailed gate names both words in its value. Its bundle is
        # always the same for this edge and disjoint from all other edges,
        # so a single tuple can represent the whole bundle without loss.
        left, right = self.left[a], self.right[b]
        if a and b and not self.global_events and not left and not right:
            return _EMPTY
        key = (a, b)
        found = self.memo.get(key)
        if found is not None:
            return found
        terms = set()
        x, y = self.forms[a], self.forms[b]
        full = False
        if left:
            outs, short, p = left
            full = y in outs
            if y in short:
                terms.add(("y" + y + a, ""))
            if p and b:
                terms.add((p, b[-2:]))
        if right:
            ins, short, q = right
            full = full or x in ins
            if x in short:
                terms.add(("x" + x + b, ""))
            if q and a:
                terms.add((q, a[-2:]))
        if not a or not b:
            w = a or b
            h = ("h0" if a else "h1") + w[-2:]
            if len(w) >= 4 and h in self.gates:
                terms.add((h, ""))
        if self.has_t and "t" + x + y in self.gates:
            terms.add(("t" + x + y, ""))
        if len(a) >= 4 and len(b) >= 4:
            for k in self.detailed:
                if a[-k:] == b[-k:]:
                    full = True
            for k in self.coarse:
                if a[-k:] == b[-k:]:
                    terms.add(("d" + str(k), ""))
        if full:
            terms.add(("L", key))
        self.memo[key] = found = frozenset(terms)
        return found

    def segment(self, left, v, right):
        return self.edge(left, v) ^ self.nodes[v] ^ self.edge(v, right)

    def shape_options(self, left, right, wanted):
        a, b = self.forms[left], self.forms[right]
        key = a, b, wanted
        if key not in self.tmap:
            bits = 0
            for x in _FORMS:
                y, z = "t" + a + x, "t" + x + b
                fired = ({y} if y in self.gates else set()) ^ ({z} if z in self.gates else set())
                if fired == wanted:
                    bits |= self.form_bits[x]
            self.tmap[key] = bits
        return self.tmap[key]

    def _suffix(self, a, k):
        return self.suffix[k][a[-k:]] if len(a) >= 4 else 0

    def usual(self, left, right, target):
        """Positions satisfying a target event parity away from both neighbours."""
        ys = self.y_none[left]
        xs = self.x_none[right]
        bs = set()
        ts = set()
        ds = set()
        p = self.pivots[left]
        q = self.paired[right]
        given_p = given_q = False
        seen_y = seen_x = False
        head = end = None
        restriction = -1
        for gate, detail in target:
            kind = gate[0]
            if kind in _INDIVIDUAL:
                return 0
            if kind == "B":
                bs.add(gate)
            elif kind == "x":
                if seen_x or gate[2:] != right:
                    return 0
                xs = self.form_bits[gate[1]]
                seen_x = True
            elif kind == "y":
                if seen_y or gate[2:] != left:
                    return 0
                ys = self.form_bits[gate[1]]
                seen_y = True
            elif kind == "p":
                if gate != p or given_p:
                    return 0
                given_p = True
                restriction &= self.tails[detail]
            elif kind == "q":
                if gate != q or given_q:
                    return 0
                given_q = True
                restriction &= self.tails[detail]
            elif kind == "t":
                ts.add(gate)
            elif kind == "d":
                ds.add(int(gate[1]))
            elif kind == "h":
                if gate[1] == "1":
                    head = gate
                else:
                    end = gate
            else:
                raise ValueError("unsupported event")
        if bool(p) != given_p or bool(q) != given_q:
            return 0
        mask = (
            self.buckets[frozenset(bs)]
            & self.after[left]
            & self.before[right]
            & xs
            & ys
            & restriction
        )
        if not mask:
            return 0
        if not left:
            mask &= self.head[head]
        if not right:
            mask &= self.end[end]
        if self.has_t:
            mask &= self.shape_options(left, right, frozenset(ts))
        for k in self.detailed:
            mask &= ~(self._suffix(left, k) | self._suffix(right, k))
        for k in self.coarse:
            different = self._suffix(left, k) ^ self._suffix(right, k)
            mask &= different if k in ds else ~different
        return mask

    def count(self, left, right, w, target):
        ordinary = self.usual(left, right, target)
        direct = ordinary & ~(self.occ[w] | self.occ.get(left, 0) | self.occ.get(right, 0))
        result = direct.bit_count()
        for v in {left, right}:
            if v != w and v in self.freq and self.segment(left, v, right) == target:
                result += self.freq[v]
        return result


def _position_counts(p, masks, sizes, include_singletons, excluded_groups):
    """Yield token and group indices, source pool size, then three success counts."""
    pool = sum(masks.freq.values())
    for j, w in enumerate(p.tokens):
        if w not in masks.freq:
            continue
        group = p.groups[j]
        singleton = sizes[group] == 1
        if singleton and not include_singletons:
            continue
        size = pool - masks.freq[w]
        if group in excluded_groups:
            yield j, group, size, 0, 0, 0
            continue
        left = p.tokens[j - 1] if j and p.groups[j - 1] == group else ""
        right = p.tokens[j + 1] if j + 1 < len(p.tokens) and p.groups[j + 1] == group else ""
        old = masks.segment(left, w, right)
        delete = int(not singleton and old == masks.edge(left, right))
        replace = insert = 0
        if size:
            replace = masks.count(left, right, w, old)
            insert = masks.count(left, w, w, masks.edge(left, w))
        yield j, group, size, delete, replace, insert


def local(text, active, *, include_singletons=True, excluded_groups=frozenset()):
    """Bound preservation of Ranked's value for any key and projected width.

    Choose a target uniformly among alphabetic tokens. For substitution
    or insertion before the target, sample an alphabetic occurrence in
    the whole document, excluding all copies of the target word form.
    With include_singletons=False targets in one-token groups are omitted.

    Each excluded group (zero-based) keeps its targets in the denominator
    with zero guaranteed successes. A whole-group deletion also counts as
    a failure. Exclusions never restrict the source pool. An application
    with other checks or competing readers must account for them separately.
    """
    p = _pieces(text)
    masks = _Masks(p, active)
    sizes = Counter(p.groups)
    singles = sum(w.isalpha() and sizes[g] == 1 for w, g in zip(p.tokens, p.groups))
    total = opportunities = deleted = replaced = inserted = 0
    rep = []
    ins = []
    rows = _position_counts(p, masks, sizes, include_singletons, frozenset(excluded_groups))
    for _, _, size, d, r, i in rows:
        total += 1
        deleted += d
        if size:
            opportunities += size
            rep.append(r / size)
            ins.append(i / size)
            replaced += r
            inserted += i
    rates = (
        deleted / total if total else None,
        fsum(rep) / len(rep) if rep else None,
        fsum(ins) / len(ins) if ins else None,
    )
    return Local(
        (total, opportunities, opportunities), (deleted, replaced, inserted), rates, singles
    )
