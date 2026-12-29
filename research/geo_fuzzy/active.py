"""S31-F3. Conditional risk of a wrong public payload after an external edit.

This is a post-hoc diagnostic: the receiver does not know the transmitted quartet.
All laws condition only on the four images and on a key-blind editor's output.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
from math import comb, inf, nextafter
from pathlib import Path
import sys

from wassermark import cities as c,geo_fuzzy as f


@dataclass(frozen=True)
class Test:
    mode: int
    weights: dict[int,int]
    hits: int
    cutoff: int

    def accepts(self,ids):
        scores=[self.weights.get(x,0) for x in ids]
        return sum(s>0 for s in scores)>=self.hits and sum(scores)>=self.cutoff


def tests(text,alpha):
    """Integer acceptance rule for each width; no private key in thresholds."""
    exact=c.extract(text)
    req=c.public(exact)
    if req:
        j,ids,fee=req
        k=max(3,len(ids)-1)
        return "exact", [Test(j,dict.fromkeys(ids,1),k,k)] if fee<=alpha else []
    votes=f.pool({t for t in c.TOKENS.findall(c.normalize(text)) if len(t)>=4},"weighted")
    modes=f.widths(exact)
    rules=[]
    for j in modes:
        n,s,m,_=c.TABLES[j]
        north,south=f.candidate_groups(votes,j)
        tails=f.score_tail(n,s,list(north.values()),list(south.values()))
        denom=comb(n,2)*comb(s,2)
        for t,tail in enumerate(tails):
            if not tail:
                break
            if nextafter(float(Fraction(len(modes)*m*tail,denom)),inf)<=alpha:
                rules.append(Test(j,north|south,3,t))
                break
    return "weighted",rules


def law(n,positive,k):
    """(number of positive entries, total weight) for an unordered k-sample."""
    zeros=n-len(positive)
    if zeros<0 or any(x<=0 for x in positive) or k not in (1,2):
        raise ValueError("Invalid group")
    if k==1:
        out=Counter((1,v) for v in positive)
    else:
        single,double=f.pair_histogram(n,positive)
        out=Counter({(1,v):count for v,count in single.items()})
        out.update({(2,v):count for v,count in double.items()})
    out[0,0]=comb(zeros,k)
    assert sum(out.values())==comb(n,k)
    return out


def prob(n,s,north,south,hits,cutoff,*,shared=None,known=0):
    """Exact probability for one competing message.

    n,s exclude every fixed image, including a shared image if present.
    shared is an original position index in 0..3, never a vocabulary ID.
    """
    if shared not in (None,0,1,2,3) or known<0 or (shared is None and known):
        raise ValueError("Invalid shared slot")
    take_n=2-(shared in (0,1))
    take_s=2-(shared in (2,3))
    a=law(n,north,take_n)
    b=law(s,south,take_s)
    size=comb(n,take_n)*comb(s,take_s)
    good=sum(m*k for (i,u),m in a.items() for (j,v),k in b.items()
             if (i+j+int(known>0)>=hits and u+v+known>=cutoff))
    return Fraction(good,size)


@lru_cache(maxsize=3)
def degrees(mode):
    return Counter(x for i in range(c.TABLES[mode][2]) for x in c.positions(mode,i))


def bound(rule,mode,slot,images):
    """Sum individual rival probabilities for one tested width."""
    j=rule.mode
    n,s,m,_=c.TABLES[j]
    split=c.OFFSETS[j]+n
    values={i:w for i,w in rule.weights.items() if w>0 and i not in images}
    north=[w for i,w in values.items() if i<split]
    south=[w for i,w in values.items() if i>=split]
    if j!=mode:
        return m*prob(n,s,north,south,rule.hits,rule.cutoff)
    if rule.accepts(images):
        return Fraction(0)
    degree=degrees(j)
    d=[degree[x]-1 for x in c.positions(j,slot)]
    d0=m-1-sum(d)
    assert d0>=0
    args=n-2,s-2,north,south,rule.hits,rule.cutoff
    cost=d0*prob(*args)
    for i,weight in enumerate(d):
        if weight:
            cost+=weight*prob(*args,shared=i,known=rule.weights.get(images[i],0))
    return cost


def risk(rules,mode,slot,images):
    if len(set(images))!=4 or any(c.mode_of(x)!=mode for x in images):
        raise ValueError("Four distinct public images of the true mode are needed")
    if any(t.mode==mode and t.accepts(images) for t in rules):
        return True,Fraction(0)
    return False,min(Fraction(1),sum((bound(t,mode,slot,images) for t in rules),Fraction(0)))


def display(x):
    return dict(numerator=x.numerator,denominator=x.denominator,p=float(x))


def counterexample(mode):
    n,s,m,_=c.TABLES[mode]
    # The names shown here are placeholder indices. Only the exposed first
    # north name is retained. The other three are previously unshown south.
    start=c.OFFSETS[mode]
    images=[start,start+1,start+n,start+n+1]
    obs=[images[0],*(start+n+j for j in (2,3,4))]
    j,ids,fee=c.public(obs)
    assert j==mode and fee<.001
    rule=Test(j,dict.fromkeys(ids,1),3,3)
    d=degrees(mode)[c.positions(mode,0)[0]]-1
    x=risk([rule],mode,0,images)[1]
    assert x==Fraction(3*d,comb(s-2,2)) and x>Fraction(1,1000)
    return dict(bits=8*mode,slot=0,neighbors=d,nominal=fee,conditional=display(x))


def dataset(source):
    if source=="S29-E":
        from research.geo_editor import blind
        tasks=tuple(blind.INSTR)
    else:
        from . import blind
        tasks=("to_ru","from_ru")
    book=blind.cases()
    _,outputs=blind.load(blind.HERE)
    for i,row in sorted(outputs.items()):
        r=book[i//len(tasks)]
        if r["marked"] and not r["wide"]:
            yield i,tasks[i%len(tasks)],r,row["text"]


def run(source):
    result=[]
    records={}
    for i,task,r,text in dataset(source):
        mode,slot=r["bits"]//8,r["num"] or 0
        ids=tuple(r["ids"])
        # Positive public tests confirm the reported quartet and mode; neither
        # key nor any of its unobserved values enter the probability formula.
        reader=c.CityReader(c.CityKey.demo(r["key"]))
        assert reader.encode(r["bits"],r["num"])==ids
        for alpha in (.001,.01):
            kind,rules=tests(text,alpha)
            passed,x=risk(rules,mode,slot,ids)
            actual=f.FuzzyReader(reader).detect(text,alpha=alpha)
            if actual.detected:
                assert passed==((actual.bits,actual.value)==(r["bits"],r["num"]))
            if kind=="exact":
                assert passed==(actual.detected and (actual.bits,actual.value)==(r["bits"],r["num"]))
            z=dict(id=i,task=task,bits=r["bits"],alpha=alpha,route=kind,passed=passed,
                   excess=x>Fraction(str(alpha)),risk=display(x))
            result.append(z)
    for a in (.001,.01):
        subset=[r for r in result if r["alpha"]==a]
        assert len(subset)==(216 if source=="S29-E" else 72)
        peak=max(subset,key=lambda r:r["risk"]["p"])
        records[str(a)]=dict(total=len(subset),truth_passes=sum(r["passed"] for r in subset),
                             excess=sum(r["excess"] for r in subset),max=peak,
                             nonzero=sum(r["risk"]["p"]>0 for r in subset),
                             exact=sum(r["route"]=="exact" for r in subset))
    return dict(summary=records,rows=result)


if __name__=="__main__":
    data=dict(counterexamples=[counterexample(i) for i in (1,2)])
    for src in ("S29-E","S31-F2"):
        data[src]=run(src)
        print(src,data[src]["summary"],flush=True)
    Path(sys.argv[1]).write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+"\n")
