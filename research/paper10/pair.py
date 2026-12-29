"""One fixed text transformation for repeated statements. Independent of all keys.

Input is ordinary text, not extracted PDF metadata. See PAIR_PLAN.md.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from wassermark import event_extra as lex

MODES=("raw","exact","pair")


@dataclass(frozen=True)
class Prepared:
    text:str|None
    reason:str
    original:int
    retained:int


def components(rows):
    """Components under equality of at least two observed role-value pairs."""
    parent=list(range(len(rows)))
    size=[1]*len(rows)

    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i

    first={}
    for i,row in enumerate(rows):
        known=[(role,value) for role,value in enumerate(row) if value is not None]
        for pair in combinations(known,2):
            a,b=root(i),root(first.setdefault(pair,i))
            if a!=b:
                if size[a]<size[b]:
                    a,b=b,a
                parent[b]=a
                size[a]+=size[b]
    # Dict insertion order is first occurrence, independent of the order of unions.
    result=defaultdict(list)
    for i,row in enumerate(rows):
        result[root(i)].append(row)
    return tuple(tuple(group) for group in result.values())


def reduce_rows(rows,mode):
    """Preserve unknown fields, without constructing the missing values."""
    if mode=="raw":
        return rows,"unchanged"
    if mode=="exact":
        counts=Counter(r for r in rows if None not in r)
        if sum(v>=2 for v in counts.values())<2:
            return rows,"unchanged"
        out=[]
        seen=set()
        for row in rows:
            if None in row or row not in seen:
                out.append(row)
                seen.add(row)
        return tuple(out),"exact"
    if mode!="pair":
        raise ValueError(f"Unknown strategy {mode!r}")
    representatives=[]
    repeats=0
    for group in components(rows):
        if any(len(set(col)-{None})>1 for col in zip(*group,strict=True)):
            return None,"conflict"
        chosen=min(group,key=lambda row:row.count(None))
        if any(x is not None and x!=y
               for row in group for x,y in zip(row,chosen,strict=True)):
            return None,"uncovered"
        representatives.append(chosen)
        repeats+=int(len(group)>=2 and None not in chosen)
    if repeats<2:
        return rows,"unchanged"
    return tuple(representatives),"pair"


def prepare(text,mode="pair"):
    if not isinstance(text,str):
        raise TypeError("Provide raw text")
    if mode=="raw":
        return Prepared(text,"unchanged",0,0)
    rows=lex.extract(text)
    reduced,reason=reduce_rows(rows,mode)
    if reduced is None:
        return Prepared(None,reason,len(rows),0)
    if reason=="unchanged":
        return Prepared(text,reason,len(rows),len(rows))
    phrases=(" ".join(term for term in row if term)+"." for row in lex.terms(reduced,"en"))
    canon=" ".join(phrases)
    if lex.extract(canon)!=reduced:
        return Prepared(None,"unstable",len(rows),0)
    return Prepared(canon,reason,len(rows),len(reduced))


def detect(reader,text,*,alpha=.001,mode="pair"):
    """Zero lookups on public conflict, one otherwise. No trial after a refusal."""
    request=prepare(text,mode=mode)
    if request.text is None:
        return request,None
    return request,reader.detect(request.text,alpha=alpha)
