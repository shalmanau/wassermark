"""S21. A deterministic check of a specified message before release.

The edits here remove one canonical word and rejoin the others by spaces,
exactly as in R4. They do not retain punctuation, order markers or layout.
See research/sender_check/PLAN.md for the two distinct reader contracts.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import math

import numpy as np
from scipy.special import gammaincc

from .combined import CombinedReader, Scores
from .prose_payload import ProsePayload, ProseResult, select
from .walsh_clock import Decoding, decide, scores
from .walsh_local import cell
from .wordcode import MIN_WORDS, words

LEVELS = (.001, .01)


def _require(bits, value, alpha):
    if type(bits) is not int or bits not in (0, 8, 16):
        raise ValueError("state the intended width, including 0 for presence")
    if bits and (type(value) is not int or not 0 <= value < 1 << bits):
        raise ValueError("specify the actual outgoing number")
    if not bits and value is not None:
        raise ValueError("presence has no value")
    if alpha not in LEVELS:
        raise ValueError("choose a tested level, .001 or .01")


@dataclass(frozen=True)
class Reading:
    prose: ProseResult
    combined: Scores | None = None

    def reported(self, *, alpha, profile):
        """Return the width/value pair, or None when this profile abstains."""
        if alpha not in LEVELS:
            raise ValueError("unsupported level")
        if profile == "S5":
            r = self.prose
        elif profile == "R5" and self.combined is not None:
            r = self.combined.decide(alpha)
        else:
            raise ValueError("profile missing or unsupported")
        return (r.bits, r.value) if r.detected and r.p <= alpha else None


@dataclass(frozen=True)
class DeletionAudit:
    original: Reading
    edits: tuple[Reading, ...]
    distinct_events: int
    occurrences: int

    def certifies(self, bits, value, *, alpha, profile):
        """Every decision including the original must return the *intended* pair."""
        _require(bits, value, alpha)
        return all(r.reported(alpha=alpha, profile=profile) == (bits, value)
                   for r in (self.original, *self.edits))


class _Once:
    """Supply the already evaluated prose branch to the unmodified R5 evaluator."""
    def __init__(self, text, result):
        self.text, self.result = text, result

    def detect(self, text, *, alpha):
        if text != self.text or alpha != .01:
            raise ValueError("inconsistent R5 scoring call")
        return self.result


def _texts(raw, terms):
    yield raw
    for i in range(len(terms)):
        yield " ".join(terms[:i] + terms[i+1:])


class SenderCheck:
    """Warm, trusted S5-L0 or R5 reader. No generation or alternate key search.

    An optional trusted transform must return the identical integer spectrum
    as walsh_clock.scores. This hook is only used for measured C++ replays.
    """
    def __init__(self, reader, *, transform=scores):
        if type(reader) is ProsePayload:
            self.prose, self.r5 = reader, None
        elif type(reader) is CombinedReader and type(reader.prose) is ProsePayload:
            self.prose, self.r5 = reader.prose, reader
        else:
            raise TypeError("expected ProsePayload or CombinedReader")
        self.transform = transform

    def _index(self, text, terms):
        # Encode actual canonical strings. Leading-space changes, repeated
        # predecessors and tokenizer boundary effects are all retained.
        events, rows = {}, []
        loc = self.prose.local
        for raw in _texts(text, terms):
            ids = loc.ids(raw)
            if not ids or len(ids) > 4096:
                raise ValueError("expected one to 4096 lexical tokens per variant")
            row = [events.setdefault((a, t), len(events))
                   for a, t in zip(loc.addresses(ids), ids, strict=True)]
            if len(set(row)) != len(row):
                raise ArithmeticError("event repeated within a variant")
            rows.append(np.asarray(row, dtype=np.intp))
        return events, rows

    def _evaluate(self, row, count, gains, tables):
        n = len(row)
        if count < MIN_WORDS:
            return ProseResult(False, 0, None, 1., "short")
        total = math.fsum(gains[row])
        candidates = {0: Decoding(0, float(gammaincc(n, total)), 1, n, n)}
        for b, (symbols, labels) in tables.items():
            val = self.transform(symbols[row], labels[row], b)
            candidates[b] = decide(val, units=n, types=n, count_words=count,
                                   score_law=self.prose.score_law)
        return select(candidates, alpha=.01)

    def _values(self, rows, gains, tables, count):
        for j, row in enumerate(rows):
            yield self._evaluate(row, count-int(j != 0), gains, tables)

    def audit(self, text):
        """Full check including cases in which the initial message was wrong."""
        if not isinstance(text, str):
            raise TypeError("a string is required")
        terms = words(text)
        if not MIN_WORDS <= len(terms) <= 1024:
            raise ValueError("expected 8 to 1024 canonical words")
        events, rows = self._index(text, terms)
        hist = {cell(a, t): 1 for a, t in events}
        if len(hist) != len(events):
            raise ArithmeticError("ambiguous address")
        gains = np.fromiter((-math.log1p(-self.prose.local.uniform(a, t))
                             for a, t in events), dtype=float, count=len(events))
        tables = {b: encoder.tables(hist) for b, encoder in self.prose.encoders.items()}
        auxiliary = copy(self.r5) if self.r5 is not None else None
        results = []
        readings = self._values(rows, gains, tables, len(terms))
        for raw, parsed in zip(_texts(text, terms), readings, strict=True):
            combined = None
            if auxiliary is not None:
                auxiliary.prose = _Once(raw, parsed)
                combined = auxiliary.evaluate(raw)
            results.append(Reading(parsed, combined))
        return DeletionAudit(results[0], tuple(results[1:]), len(events), sum(map(len, rows)))

    def certifies(self, text, bits, value, *, alpha, profile):
        """A missing or wrong original is rejected before checking any deletions."""
        _require(bits, value, alpha)
        if profile == "S5":
            hit = self.prose.detect(text, alpha=alpha)
            engine = copy(self)
            engine.r5 = None
        elif profile == "R5" and self.r5 is not None:
            hit = self.r5.detect(text, alpha=alpha)
            engine = self
        else:
            raise ValueError("profile missing or unsupported")
        if not hit.detected or (hit.bits, hit.value) != (bits, value):
            return False
        return engine.audit(text).certifies(bits, value, alpha=alpha, profile=profile)
