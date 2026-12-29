"""Public observations for S72; no answer, sender label or prompt is read."""
from __future__ import annotations

import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from wassermark.minilm import MiniLM
from .channel import R, Evidence

HERE=Path(__file__).parent


def load(name="johnson"):
    return json.loads((HERE/(name+".json")).read_text(encoding="utf-8"))


def fragments(text):
    return [s.strip() for s in re.split(r"(?<=[.!?…])\s+",text) if s.strip()]


def grams(text):
    line=" ".join(re.findall(r"[^\W_]+",text.casefold()))
    return frozenset(line[j:j+3] for j in range(len(line)-2))


def scores(sim):
    return tuple(map(int,np.rint(64*np.maximum(0.,np.max(sim,axis=0)-.4))))


class Search:
    """Optional experiment cache. Disable for timing or use with user text."""
    def __init__(self,facts,models=None,cache=False,encoder=None):
        self.cache={} if cache else None
        self.facts=list(facts)
        self.encoder=encoder
        start=perf_counter()
        if models is not None:
            self.encoder=MiniLM(Path(models)/"minilm")
        self.load_s=perf_counter()-start
        start=perf_counter()
        v=list(map(self.embed,self.facts))
        self.base=v if self.encoder is None else np.stack(v)
        self.index_s=perf_counter()-start

    def embed(self,text):
        if self.cache is not None and text in self.cache:
            return self.cache[text]
        result=grams(text) if self.encoder is None else self.encoder.encode(text)
        if self.cache is not None:
            self.cache[text]=result
        return result

    def match(self,body):
        docs=fragments(body)
        if not docs or len(docs)>128 or len(body)>16000:
            raise ValueError("Invalid input size")
        seq=list(map(self.embed,docs))
        if self.encoder is None:
            return np.array([[len(x&y)/max(1.,(len(x)*len(y))**.5) for y in self.base] for x in seq])
        return np.stack(seq)@self.base.T

    def evidence(self,text,r=R):
        return Evidence.build(scores(self.match(text)),r)
