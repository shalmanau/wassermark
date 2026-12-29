"""One statistical decision for Local, S5-L8 and S5-L16 on ordinary prose."""
from __future__ import annotations

from dataclasses import dataclass
import math
from scipy.special import gammaincc

from .local_race import LocalRace
from .walsh_local import LocalClasses, WalshLocal, cell
from .walsh_clock import Decoding, decide, scores
from .wordcode import MIN_WORDS, words


@dataclass(frozen=True)
class ProseResult:
    detected: bool
    bits: int
    value: int | None
    p: float
    reason: str


def select(candidates: dict[int, Decoding], *, alpha=.001):
    """Bonferroni for the three prespecified lengths, including marker alone."""
    if set(candidates) != {0, 8, 16}:
        raise ValueError("all three modes are required")
    if not 0 < alpha < 1:
        raise ValueError("invalid level")
    widths = sorted(candidates, key=lambda w:candidates[w].p)
    w = widths[0]
    best = candidates[w]
    if best.units == 0:
        return ProseResult(False,0,None,1.,"short")
    p = min(1.,3*best.p)
    if p > alpha:
        return ProseResult(False,0,None,p,"outside")
    if best.tied != 1 or candidates[widths[1]].p == best.p:
        return ProseResult(False,0,None,p,"tie")
    return ProseResult(True,w,best.guess if w else None,p,"payload" if w else "presence")


class ProsePayload:
    """No model or reference text is needed. The vocabulary and key must match."""

    def __init__(self, tokenizer, key: bytes, *, score_law=None):
        self.local = LocalRace(tokenizer, key)
        self.classes = LocalClasses(tokenizer)
        self.score_law = score_law
        self.encoders = {b:WalshLocal(self.classes,key,bits=b) for b in (8,16)}

    def candidates(self, text: str):
        terms = words(text)
        if len(terms) < MIN_WORDS:
            return {b:Decoding(0,1.,1,0,0) for b in (0,8,16)}
        ids = self.local.tok.encode(" ".join(terms), add_special_tokens=False).ids
        events = list(zip(self.local.addresses(ids), ids, strict=True))
        n = len(events)
        if n == 0:
            raise ValueError("empty tokenization")
        total = -math.fsum(math.log1p(-self.local.uniform(a,i)) for a,i in events)
        answer = {0:Decoding(0,float(gammaincc(n,total)),1,n,n)}
        hist = {cell(a,i):1 for a,i in events}
        if len(hist) != n:
            raise ArithmeticError("non-unique event")
        for b, reader in self.encoders.items():
            symbols, rows = reader.tables(hist)
            values = scores(symbols, rows, b)
            answer[b] = decide(values,units=n,types=n,count_words=len(terms),
                               score_law=self.score_law)
        return answer

    def detect(self, text: str, *, alpha=.001):
        return select(self.candidates(text),alpha=alpha)
