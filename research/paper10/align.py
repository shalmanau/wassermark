"""Public role alignment, independent of the key, expected payload, language order or page."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from wassermark import grammar_structure as gs,grammar_verb as gv
from . import pair

MODES=("pair","single","align")


@dataclass(frozen=True)
class Span:
    start:int
    end:int
    fields:tuple
    lang:str

    @property
    def support(self):
        return 7-self.fields.count(None)


def term(w):
    hit=gv.ge._load()[1].get(w)
    if hit is None:
        action=gv._lookup().get(w)
        if action is None:
            return None
        hit=(6,action)
    if all("а"<=c<="я" for c in w):
        return ("ru",*hit)
    if all("a"<=c<="z" for c in w):
        return ("en",*hit)
    return None


def intervals(words):
    obs=tuple(map(term,words))
    for j,item in enumerate(obs):
        if item is None:
            continue
        lang=item[0]
        ids=[None]*7
        for k in range(j,min(j+17,len(obs))):
            if obs[k] is None:
                continue
            other,role,value=obs[k]
            if other!=lang or ids[role] not in (None,value):
                break
            ids[role]=value
            if ids.count(None)<=2:
                yield Span(j,k,tuple(ids),lang)


def best_by_language(spans,lang):
    width=max((s.support for s in spans if s.lang==lang),default=0)
    # Equal surfaces with identical field maps have identical agreement scores.
    # Their first appearance (start, then end) dominates any later appearance.
    keep={}
    for s in spans:
        if s.lang==lang and s.support==width:
            keep.setdefault(s.fields,s)
    return tuple(keep.values())


def candidate(a,b):
    if b.start<a.start:
        a,b=b,a
    shared=[(x,y) for x,y in zip(a.fields,b.fields,strict=True) if x is not None and y is not None]
    common=len(shared)
    equal=sum(x==y for x,y in shared)
    if common<5 or equal<4 or max(a.support,b.support)<6:
        return None
    return (equal,common,-a.start,-b.start,-a.end,-b.end)


def choose(spans,mode):
    if mode=="single":
        out=max(spans,key=lambda s:(s.support,-s.start,-s.end),default=None)
        return (out,"single") if out is not None and out.support>=6 else (None,"fallback")
    if mode!="align":
        raise ValueError(f"Unknown strategy {mode!r}")
    best=None
    for a,b in product(best_by_language(spans,"en"),best_by_language(spans,"ru")):
        rank=candidate(a,b)
        if rank is not None and (best is None or rank>best[0]):
            best=(rank,a,b)
    if best is None:
        return None,"fallback"
    rank,a,b=best
    if rank[0]!=rank[1]:
        return None,"span_conflict"
    return max((a,b),key=lambda s:(s.support,-s.start)),"align"


def prepare(text,mode="align"):
    if mode=="pair":
        return pair.prepare(text)
    words=gv.ge._WORD.findall(gs.normalize(text))
    selected,reason=choose(tuple(intervals(words)),mode)
    if reason=="fallback":
        return pair.prepare(text)
    if selected is None:
        return pair.Prepared(None,reason,0,0)
    crop=" ".join(words[selected.start:selected.end+1])
    return pair.Prepared(crop,reason,0,0)


def detect(reader,text,*,alpha=.001,mode="align"):
    request=prepare(text,mode)
    return request,reader.detect(request.text,alpha=alpha) if request.text is not None else None
