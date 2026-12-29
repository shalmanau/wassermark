"""Experimental S38 H profile, compatible with the original S5-L0 writer."""
from __future__ import annotations

import math
from scipy.special import gammaincc

from wassermark.prose_payload import ProsePayload
from wassermark.walsh_clock import Decoding, decide, scores
from wassermark.walsh_local import cell
from wassermark.wordcode import MIN_WORDS, words


class BoundaryPayload(ProsePayload):
    """Use one Qwen ID for each space-to-word transition. Never reset occurrence counts."""
    def candidates(self, text: str):
        terms = words(text)
        if len(terms) < MIN_WORDS:
            return {b:Decoding(0,1.,1,0,0) for b in (0,8,16)}
        enc = self.local.tok.encode(" ".join(terms), add_special_tokens=False)
        ids = enc.ids
        events = list(zip(self.local.addresses(ids), ids, strict=True))
        n = len(ids)
        if not n:
            raise ValueError("empty tokenization")
        total = -math.fsum(math.log1p(-self.local.uniform(a,i)) for a,i in events)
        result = {0:Decoding(0,float(gammaincc(n,total)),1,n,n)}
        # The Qwen byte alphabet spells ASCII space with U+0120.
        selected = {cell(a,i):1 for ((a,i),token) in zip(events,enc.tokens,strict=True)
                    if token.startswith("\u0120")}
        units = len(selected)
        if units!=len(terms)-1 or enc.tokens[0].startswith("\u0120"):
            raise ValueError("requires the pinned Qwen tokenizer")
        for b,field in self.encoders.items():
            vals = scores(*field.tables(selected),b)
            result[b] = decide(vals,units=units,types=units,count_words=len(terms),
                               score_law=self.score_law)
        return result
