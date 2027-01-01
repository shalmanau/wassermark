"""An additive label on a forward paraphrase graph with splits.

The only query to F is on text derivable from what is being read.
A timeout or non-simple recurrent split can be erased. The writer explicitly
checks both endpoints, so shortening this search cannot silently grant a
certificate.
"""

from functools import lru_cache
from wassermark.meaning_editor import _LOCKED
from research.mixtures212.algebra import parity
from research.mixtures212.voices import entries
from research.mixtures212.probe import Variant
from .observation import code, label
from .walks import next_parts

CLOSE = {"«": "»", "“": "”", '"': '"', "[": "]", "(": ")"}


def dangling(s):
    """Delimiters outside completed matches that could absorb a later end."""
    exposed = _LOCKED.sub("", s)
    return {CLOSE[c] for c in exposed if c in CLOSE}


def local_boundary(s, gap, last):
    if "\n" in s or "\r" in s:
        return False
    if last or "\n" in gap or "\r" in gap:
        return True
    sentinel = "Следующая фраза."
    return bool(gap and gap.isspace()) and next_parts(s + gap + sentinel) == next_parts(
        s
    ) + [sentinel]


def separated(doc, values):
    """A sufficient test for the segmentation of ALL mixtures, not just two."""
    closers = set()
    for (vs, gap, last), v in reversed(list(zip(entries(doc), values, strict=True))):
        if "\n" in gap or "\r" in gap:
            closers = set()
        both = [vs[v.j][k] for k in ("text", "after")]
        for s in both:
            if (
                "\n" in s
                or "\r" in s
                or not local_boundary(s, gap, last)
                or dangling(s) & closers
            ):
                return False
        for s in both:
            closers.update(set(s) & set(CLOSE.values()))
    return True


class Multi:
    """Canonical sums on trees of simple cycles, bounded depth and fan-out."""

    def __init__(self, F, depth=8, mode="cycle", *, emit=int):
        self.emit = emit
        if mode not in ("cycle", "last", "settled"):
            raise ValueError(mode)
        self.depth, self.mode = depth, mode
        self.calls = 0

        @lru_cache(maxsize=16384)
        def edge(s):
            self.calls += 1
            return F(s)

        @lru_cache(maxsize=16384)
        def advance(s):
            return tuple(next_parts(edge(s)))

        self.edge = edge
        self.advance = advance

        @lru_cache(maxsize=16384)
        def start(s):
            return self.walk(s, (), 0, [0])

        self.start = start
        self.limit = 96

    def walk(self, s, chain, base, branches):
        if s in chain:
            j = chain.index(s)
            if j < base:
                # A branching vertex on a recurrent path.
                return None
            return self.emit(min(code(label(t)) for t in chain[j:]))
        if len(chain) >= self.depth or branches[0] >= self.limit:
            if self.mode == "last":
                return self.emit(code(label(s)))
            return 0 if self.mode == "cycle" else None
        branches[0] += 1
        children = self.advance(s)
        new = chain + (s,)
        if len(children) == 1:
            return self.walk(children[0], new, base, branches)
        values = [self.walk(t, new, len(new), branches) for t in children]
        return None if None in values else parity(values)

    def read(self, t):
        vals = [self.start(s) for s in next_parts(t)]
        return None if None in vals else parity(vals)


def available(doc, reader):
    result = []
    for vs, gap, last in entries(doc):
        row = []
        for j, v in enumerate(vs):
            if not all(local_boundary(v[k], gap, last) for k in ("text", "after")):
                continue
            normalized = " ".join(v["text"].split())
            if (
                next_parts(v["text"]) != [normalized]
                or reader.edge(normalized) != v["after"]
            ):
                continue
            u, t = [reader.read(v[k]) for k in ("text", "after")]
            if u is not None and t is not None:
                row.append(Variant(j, u, u ^ t, v["cost"]))
        result.append(row)
    return result
