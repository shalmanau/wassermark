"""S5-L and blind payload-width detection over canonical Qwen words."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import struct

from .clock_race import Classes
from .local_race import LocalRace, VOCAB
from .projected_race import compete, weighted_choice
from .projector import QwenProjector
from .walsh_clock import Decoding, WalshClock, decide, scores
from .wordcode import lexical_text, words


def cell(address, token):
    previous, index = address
    return struct.pack('<iII', previous, index, token)


class LocalClasses:
    """One event for each canonical (previous, previous index, current) cell."""
    def __init__(self, tokenizer):
        self.tok = tokenizer

    def histogram(self, text):
        ids = self.tok.encode(lexical_text(text), add_special_tokens=False).ids
        events = Counter(cell(a, t) for a, t in zip(LocalRace.addresses(ids), ids, strict=True))
        if len(events) != len(ids):
            raise ValueError('A lexical address was repeated')
        return events


class WalshLocal(WalshClock):
    def __init__(self, classes: LocalClasses, key, *, bits=8, message=None):
        super().__init__(classes, key, bits=bits, message=message)
        self._tag = b'S5.Local.v1'+bytes([bits])

    def sampler(self, rng):
        if self.message is None:
            raise ValueError('Message required to generate')
        return LocalSampler(self, rng)


class LocalSampler:
    """Skip a non-prefix slot without forcing the generator to change its schedule."""
    def __init__(self, field, rng):
        self.field, self.rng = field, rng
        self.tok = field.classes.tok
        self.project = QwenProjector(self)
        self.used, self.counts = set(), Counter()

    address = staticmethod(LocalRace.address)

    def ids(self, text):
        return self.tok.encode(lexical_text(text), add_special_tokens=False).ids

    def uniform(self, address, token):
        return self.field.uniform(cell(address, token), 0)

    def draw(self, probability, ids, prefix):
        if any(t >= VOCAB for t in prefix):
            return int(ids[weighted_choice(probability, self.rng)])
        address, candidates = self.project(prefix, ids)
        i, winner = compete(probability, candidates, address, None, self, self.used, self.rng)
        if winner is not None:
            self.counts[cell(address, winner)] += 1
        return int(ids[i])


@dataclass(frozen=True)
class AutomaticResult:
    kind: str
    bits: int
    guess: int
    p: float
    attempts: int

    def accepted(self, alpha=.01):
        return (self.kind, self.bits, self.guess) if self.p <= alpha else None


def automatic(attempts: dict[tuple[str, int], Decoding], kind=None):
    """Bonferroni across the declared family. Never filter on the winning value."""
    expected = [(k, b) for k in ('clock', 'local') if kind in (None, k) for b in (8, 16)]
    if not expected or any(pair not in attempts for pair in expected):
        raise ValueError('Missing predeclared candidate')
    winner = min(expected, key=lambda a: attempts[a].p)
    best = attempts[winner]
    return AutomaticResult(*winner, best.guess, min(1., len(expected)*best.p), len(expected))


class PayloadReader:
    """Read both lengths with or without prior knowledge of the event address type."""
    def __init__(self, tokenizer, key):
        self.key = key
        self.clock = Classes(tokenizer)
        self.local = LocalClasses(tokenizer)

    def candidates(self, text, kind=None):
        if kind not in (None, 'local', 'clock'):
            raise ValueError('Unknown event address type')
        n = len(words(text))
        results = {}
        for name, cls, channel in [('clock', self.clock, WalshClock), ('local', self.local, WalshLocal)]:
            if kind is not None and name != kind:
                continue
            hist = cls.histogram(text)
            for bits in (8, 16):
                reader = channel(cls, self.key, bits=bits)
                symbols, rows = reader.tables(hist)
                values = scores(symbols, rows, bits)
                results[name, bits] = decide(values, units=len(symbols), types=len(hist),
                                             count_words=n)
        return results

    def detect(self, text, *, kind=None):
        return automatic(self.candidates(text, kind), kind)
