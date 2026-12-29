"""S33c. Sitewise robustness intervals for a fixed word-track reader and text.

A large p value is bad for detection. Each lower endpoint is attained by
an actual edit (or no edit). Upper endpoints hold for any single normalized
word of any admissible length. Sites and gaps use zero-based indices.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

from .word_tracks import Track, TrackReader, tail
from .wordcode import MIN_WORDS, words

PROBES = tuple(
    "и в с на от у за а не он по до да но для как "
    "a the and of to at no in is it on as by or an but".split()
)
KINDS = ("deletion", "substitution", "insertion")


@dataclass(frozen=True)
class Site:
    index: int
    lower: float
    upper: float

    def state(self, alpha: float) -> str:
        if not 0 < alpha < 1:
            raise ValueError("Expected 0 < alpha < 1")
        if self.upper <= alpha:
            return "protected"
        return "failure" if self.lower > alpha else "unknown"


@dataclass(frozen=True)
class Profile:
    count: int
    clean: float
    deletion: tuple[Site, ...]
    substitution: tuple[Site, ...]
    insertion: tuple[Site, ...]

    def interval(self, kind: str | None = None) -> tuple[float, float]:
        """Bracket the largest p at any site, always including no edit."""
        if kind is not None and kind not in KINDS:
            raise ValueError(f"Unknown action {kind}")
        actions = KINDS if kind is None else (kind,)
        lo = hi = self.clean
        for action in actions:
            for site in getattr(self, action):
                lo = max(lo, site.lower)
                hi = max(hi, site.upper)
        return lo, hi

    @property
    def lower(self) -> float:
        return self.interval()[0]

    @property
    def upper(self) -> float:
        return self.interval()[1]


def profile(reader: TrackReader, text: str, *, extra: Iterable[str] = (),
            verify: bool = False) -> Profile:
    """Bound each deletion, substitution and insertion for this one reader.

    Finite lower endpoints use the words of the text, PROBES and optionally
    extra normalized words. verify re-tokenizes one witness at each site
    where the finite maximum exceeds clean. It is intended for audits.
    """
    seq = words(text)
    w, rows = reader.rows(text)
    if w < MIN_WORDS:
        no = tuple(Site(i, 1., 1.) for i in range(w + 1))
        return Profile(w, 1., no[:-1], no[:-1], no)
    m = len(rows)
    scores = list(map(reader.score, rows))
    total = sum(scores)
    n = sum(r.size for r in rows)
    clean = tail(n, total, reader.scale)

    # A noninitial word has the same tokenization as the second word
    # of a two-word text. Only its track signature is needed.
    bank = {}
    for word in dict.fromkeys((*seq, *PROBES, *extra)):
        if words(word) != [word]:
            raise ValueError("Expected a single normalized word in extra")
        _, (signature,) = reader.rows("a " + word)
        bank.setdefault(signature, word)
    first = next(iter(bank))

    prefix = Counter(row.head for row in rows)
    minus, plus = defaultdict(int), defaultdict(int)
    point = lru_cache(maxsize=32768)(reader.point)

    def witness(kind, site, word=None):
        if not verify or site.lower <= clean:
            return
        x = seq.copy()
        if kind == "deletion":
            del x[site.index]
        elif kind == "substitution":
            x[site.index] = word
        else:
            x.insert(site.index, word)
        value = reader.detect(" ".join(x))
        if value != site.lower:
            raise ArithmeticError((kind, site.index, site.lower, value))

    def exact(index, size, score):
        v = max(clean, tail(size, score, reader.scale))
        return Site(index, v, v)

    # For each attainable length only the minimum actual score is needed.
    def changed(kind, index, left, right, base_n, base_s, old=None):
        def bridge(head):
            return 0 if left is None else point(left, 0, left.edge, head)

        excluded = None if old is None else old.head
        removed = 0 if old is None else minus[excluded]
        best = {}
        for x, word in bank.items():
            h = x.head
            k = prefix[h]
            edge = right is not None and x.edge is not None
            size = base_n + len(x.inside) + int(edge)
            own = sum(point(x, k, d, t) for d, t in enumerate(x.inside))
            if edge:
                own += point(x, k, x.edge, right)
            delta = 0 if h == excluded else removed + plus.get(h, 0)
            s = base_s + bridge(h) + own + delta
            if size not in best or s < best[size][0]:
                best[size] = (s, word)

        # The incoming edge is known for each repeated head. For a new
        # head, nonnegativity permits zero for both incoming and own terms.
        gain = 0
        for h, delta in plus.items():
            if h != excluded and delta < gain:
                gain = min(gain, delta + bridge(h))
        change = removed + gain
        if excluded is not None:
            change = min(change, bridge(excluded))
        upper_n = base_n + reader.cap - int(reader.rim and right is None)
        upper = max(clean, tail(upper_n, base_s + change, reader.scale))
        lower, word = max((tail(size, value, reader.scale), v)
                          for size, (value, v) in best.items())
        site = Site(index, max(clean, lower), upper)
        if site.lower > site.upper:
            raise ArithmeticError((kind, site))
        witness(kind, site, word)
        return site

    deletion, substitution, insertion = [], [], []
    for j in range(m, -1, -1):
        left = rows[j - 1] if j and rows[j - 1].edge is not None else None
        before = total - (reader.leave(left) if left is not None else 0)
        if j < m:
            # Suffix excludes the removed row. The prefix now excludes
            # that row too, even if the new word has the same head.
            old = rows[j]
            prefix[old.head] -= 1
            right = rows[j + 1].head if j + 1 < m else None
            keep = before - scores[j]
            changed_score = keep + minus[old.head]
            if left is not None and right is not None:
                changed_score += point(left, 0, left.edge, right)
            size = n - old.size - int(left is not None and right is None)
            lost = (Site(j + 1, 1., 1.) if w == MIN_WORDS else
                    exact(j + 1, size, changed_score))
            witness("deletion", lost)
            deletion.append(lost)
            substitution.append(changed("substitution", j + 1, left, right,
                                        n - old.size, keep, old))
            plus[old.head] += reader.score(old, 1) - scores[j]
            if old.k:
                minus[old.head] += reader.score(old, -1) - scores[j]

        # Insertion retains the row at this cut, so include it in plus.
        right = rows[j].head if j < m else None
        size = n + int(left is not None and right is None)
        insertion.append(changed("insertion", j + 1, left, right, size, before))

    # An edit of the unobserved first word requires separate indexing.
    # Deletion hides the earliest head. Insertion exposes the old first
    # word, whose observed row is fixed regardless of the added word.
    deletion.append(Site(0, deletion[-1].lower, deletion[-1].upper))
    witness("deletion", deletion[-1])
    substitution.append(Site(0, clean, clean))
    added = Track(first.head, 0, first.inside, first.edge,
                  rows[0].head if first.edge is not None else None)
    insertion.append(exact(0, n + added.size,
                           total + plus[added.head] + reader.score(added)))
    witness("insertion", insertion[-1], PROBES[0])
    return Profile(w, clean, tuple(reversed(deletion)),
                   tuple(reversed(substitution)), tuple(reversed(insertion)))
