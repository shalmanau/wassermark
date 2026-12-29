"""One fixed family of tests for pasted text. See research/combined/THEORY.md.

The key is never used to decide how much statistical budget a branch gets.
Only the text, a public vocabulary and a fresh independent key are needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import secrets
import struct
from typing import NamedTuple

import numpy as np

from . import paired_examples as example
from .prose_payload import ProsePayload
from .sentence_bytes import SentenceBytes, KEY_BYTES
from .sentence_payload import segments
from .wide_list import WideList, MIN_ITEMS, MAX_ITEMS, exact_p
from .wordcode import lexical_text

LIMIT = .001
FORMAT = b"R5.1\x00"
COEFFICIENTS = struct.Struct("<6I")


@dataclass(frozen=True)
class CombinedKey:
    prose: bytes = field(repr=False)
    editorial: bytes = field(repr=False)
    order: int | bytes = field(repr=False)
    examples: tuple[example.Affine, ...] = field(repr=False)

    @classmethod
    def demo(cls, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("A nonnegative integer demo seed is required")
        return cls(np.random.default_rng([8,seed]).bytes(32),
                   np.random.default_rng([72819,seed]).bytes(KEY_BYTES),
                   seed, example.key(seed))

    @classmethod
    def fresh(cls):
        return cls(secrets.token_bytes(32), secrets.token_bytes(KEY_BYTES),
                   secrets.token_bytes(32), example.key())

    def to_bytes(self):
        if not isinstance(self.order, bytes):
            raise ValueError("Do not export a public demo seed as a private key")
        pairs = COEFFICIENTS.pack(*(v for k in self.examples for v in (k.a,k.b)))
        return FORMAT + self.prose + self.editorial + self.order + pairs

    @classmethod
    def from_bytes(cls, raw):
        if not isinstance(raw,bytes) or not raw.startswith(FORMAT):
            raise ValueError("Not an R5 key")
        raw = raw[len(FORMAT):]
        if len(raw) != 64+KEY_BYTES+COEFFICIENTS.size:
            raise ValueError("Invalid R5 key length")
        nums = COEFFICIENTS.unpack(raw[-COEFFICIENTS.size:])
        return cls(raw[:32],raw[32:32+KEY_BYTES],raw[32+KEY_BYTES:64+KEY_BYTES],
                   tuple(example.Affine(a,b) for a,b in zip(nums[::2],nums[1::2],strict=True)))


@dataclass(frozen=True)
class Costs:
    examples: float
    order: float
    editorial: float

    @property
    def total(self):
        # Round the union bound upward, including summation rounding.
        s = math.fsum((self.examples, self.order, self.editorial))
        return math.nextafter(s, math.inf) if s else 0.


def _upper(p):
    return math.nextafter(p, math.inf) if p else 0.


def allocate(tables, lines, fee):
    """Fixed rule. Use count, length and public table volumes, never a hit."""
    e = 0.
    if all(t is not None for t in tables):
        for level in (6,5):
            n = sum(v >= level for t in tables for v in t.values())
            needed = _upper(n*example.L/example.P)
            if needed and needed <= LIMIT:
                e = needed
    o = s = 0.
    if lines:
        center = _upper(exact_p(lines, corrected=False))
        if Costs(e,center,0.).total <= LIMIT:
            o = center
    if fee and Costs(e,o,_upper(fee)).total <= LIMIT:
        s = _upper(fee)
    if o:
        for corrected in (exact_p(lines, bits=8), exact_p(lines, bits=16)):
            if Costs(e,_upper(corrected),s).total <= LIMIT:
                o = _upper(corrected)
    total = Costs(e,o,s)
    if not 0 <= total.total <= LIMIT:
        raise ArithmeticError("Invalid structural budget")
    return total


def list_form(text):
    """Order carries information, never numbering, bullets or capitalization."""
    lines = [lexical_text(v) for v in text.splitlines() if v.strip()]
    if MIN_ITEMS <= len(lines) <= MAX_ITEMS and all(lines) and len(set(lines)) == len(lines):
        return lines
    return []


class Hit(NamedTuple):
    name: str
    bits: int
    value: int | None
    p: float


@dataclass(frozen=True)
class CombinedResult:
    detected: bool
    bits: int
    value: int | None
    p: float
    reason: str
    channels: tuple[str, ...]


@dataclass(frozen=True)
class Scores:
    costs: Costs
    structured: tuple[Hit, ...]
    prose: Hit

    def decide(self, alpha=.001, *, rule="support"):
        """Also implement fixed Bonferroni and an explicitly uncorrected diagnostic."""
        if alpha not in (.001,.01):
            raise ValueError("Choose .001 or .01")
        if rule == "support":
            g = self.costs.total
            found = [h for h in self.structured if h.p <= getattr(self.costs, h.name)]
            ordinary = min(1.,_upper(g+self.prose.p) if g else self.prose.p)
            p = g if found else ordinary
            if ordinary <= alpha:
                found.append(self.prose)
        elif rule in ("equal", "any"):
            scale = 4 if rule=="equal" else 1
            everything = (*self.structured,self.prose)
            found = [h for h in everything if scale*h.p <= alpha]
            p = min(1.,scale*min(h.p for h in everything))
        else:
            raise ValueError("Unknown combination rule")
        if not found or p > alpha:
            return CombinedResult(False,0,None,p,"outside",())
        channels = tuple(h.name for h in found)
        if len({(h.bits,h.value) for h in found}) > 1:
            return CombinedResult(False,0,None,p,"conflict",channels)
        best = found[0]
        return CombinedResult(True,best.bits,best.value,p,
                              "payload" if best.bits else "presence",channels)


class CombinedReader:
    def __init__(self, tokenizer, key: CombinedKey, *, fast_scores=False):
        """Enable the bounded, cold-start law explicitly. Keep R5's default for replay."""
        law = None
        if fast_scores:
            from .score_powers import PowerLaw
            from .walsh_clock import WEIGHTS
            law = PowerLaw(WEIGHTS)
        self.prose = ProsePayload(tokenizer,key.prose,score_law=law)
        self.order = WideList(key.order)
        self.examples = key.examples
        self.editorial = SentenceBytes(key.editorial,alpha=.001,sync=False,symbol_bits=8)

    def evaluate(self, text):
        if not isinstance(text,str):
            raise TypeError("Provide plain text")
        tables = example.possible(example.facts_from(text))
        items = list_form(text)
        n = len(segments(text))
        # Rank is at most 8 bits per sentence and the shortest label needs 33.
        fee = self.editorial.fee(n) if n >= 5 else 0.
        costs = allocate(tables, len(items), fee)
        structured = []
        if any(tables):
            hit = example.assess(tables,self.examples,alpha=.01)
            if hit.detected:
                structured.append(Hit("examples",hit.bits,hit.value,hit.p))
        if items:
            hit = self.order.decode(items,alpha=.01,soft=False)
            if hit.detected:
                structured.append(Hit("order",hit.bits,hit.value,hit.p))
        if fee:
            hit = self.editorial.decode(text)
            if hit.detected:
                structured.append(Hit("editorial",hit.bits,hit.value,hit.p))
        ordinary = self.prose.detect(text, alpha=.01)
        # Keep the actual p even outside .01 for diagnostic reports.
        prose = Hit("prose",ordinary.bits,ordinary.value,1. if ordinary.reason=="tie" else ordinary.p)
        return Scores(costs,tuple(structured),prose)

    def detect(self, text, *, alpha=.001):
        return self.evaluate(text).decide(alpha)


def write_order(key: CombinedKey, items, *, value=None, bits=None):
    """Preserve each line verbatim, but rank and write using normalized words."""
    source = list(items)
    if any(not isinstance(item, str) or len(item.splitlines()) != 1 for item in source):
        raise ValueError("Provide one complete item per line")
    normalized = [lexical_text(item) for item in source]
    if not all(normalized) or len(set(normalized)) != len(normalized):
        raise ValueError("The lexical forms of items must be distinct and nonempty")
    by_words = dict(zip(normalized,source,strict=True))
    arranged = WideList(key.order).encode(normalized,value,bits)
    return [by_words[item] for item in arranged]
