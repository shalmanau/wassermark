"""Public-lookup variant retaining every non-contained bilingual window."""
from __future__ import annotations

from itertools import product
from . import pair,align
from wassermark import grammar_structure as gs,grammar_verb as gv

MODES=("single","last","align","flex","minilm")


def maximal(spans,lang):
    """Intervals are yielded by start, then end. Reject strict containment."""
    last={}
    for s in spans:
        if s.lang==lang and (s.start not in last or last[s.start].end<s.end):
            last[s.start]=s
    right=-1
    out=[]
    for start in sorted(last):
        s=last[start]
        if s.end>right:
            out.append(s)
            right=s.end
    return tuple(out)


def public_choice(words,spans,mode,encoder=None):
    if mode=="last":
        chosen=max(spans,key=lambda s:(s.support,s.start,s.end),default=None)
        return (chosen,"last") if chosen and chosen.support>=6 else (None,"fallback")
    if mode not in ("flex","minilm"):
        raise ValueError(f"Unknown strategy {mode!r}")
    en,ru=maximal(spans,"en"),maximal(spans,"ru")
    best=None
    vec={}
    def vector(s):
        if s not in vec:
            vec[s]=encoder.encode(" ".join(words[s.start:s.end+1]))
        return vec[s]
    for a,b in product(en,ru):
        if mode=="minilm":
            if max(a.support,b.support)<6:
                continue
            c,d=sorted((a,b),key=lambda s:s.start)
            rank=(float(vector(a)@vector(b)),-c.start,-d.start,-c.end,-d.end)
        else:
            rank=align.candidate(a,b)
            if rank is None:
                continue
        if best is None or rank>best[0]:
            best=(rank,a,b)
    if best is None:
        return None,"fallback"
    rank,a,b=best
    if mode=="flex" and rank[0]!=rank[1]:
        return None,"span_conflict"
    return max((a,b),key=lambda s:(s.support,-s.start)),mode


def prepare(text,mode="flex",encoder=None):
    if mode in ("single","align"):
        return align.prepare(text,mode)
    words=gv.ge._WORD.findall(gs.normalize(text))
    answer,reason=public_choice(words,tuple(align.intervals(words)),mode,encoder)
    if reason=="fallback":
        return pair.prepare(text)
    if answer is None:
        return pair.Prepared(None,reason,0,0)
    return pair.Prepared(" ".join(words[answer.start:answer.end+1]),reason,0,0)


def detect(reader,text,*,alpha=.001,mode="flex",encoder=None):
    request=prepare(text,mode,encoder)
    return request,reader.detect(request.text,alpha=alpha) if request.text is not None else None
