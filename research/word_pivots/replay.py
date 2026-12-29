"""Conditional S50/S36 comparisons on fixed S49 unmarked trajectories.

No token is replaced, and no new text is produced here. All decisions, including
the visible EOS and early off-prefix draws, enter the integration in reveal order.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from research.trace_s49.audit import check_text, verify_rows
from research.trace_s49.blind import read
from wassermark.lexical_pivot import M, WEIGHTS, Edge, Lexicon
from wassermark.pivot_sampling import Projection, pools
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import TrackReader, cutoffs
from wassermark.wordcode import MIN_WORDS
from .batch import ALPHAS, RULES, Matrix, required

HERE = Path(__file__).parent
REPEATS = 256
SIZES = (48,80)
STAGES = {"cpu":("answers",), "fastcpu":("fast",), "ar4":("answers",), "paired":("ar","fast")}
NAMES = ("S","H","W","E","R")


def all_edges(edges):
    yield from edges
    for left,right in zip(edges,edges[1:]):
        yield Edge((left.group[0],right.path[0]),right.path)


def integers(exponential):
    return np.minimum(M-1,np.floor(M*np.exp(-exponential)).astype(np.int64))


class Posterior:
    """Track only events that could be queried in the text or a known deletion."""
    def __init__(self,features):
        self.features = features
        self.exposure = defaultdict(list)
        self.won = set()

    def visit(self,index,events,prob,selected):
        _,mass = pools(events,prob,self.won)
        raw = events[selected]
        winner = None if raw in self.won else raw
        total = sum(mass.values())
        for e,p in mass.items():
            if e in self.features:
                self.exposure[e].append((index,p/total,e==winner))
        if winner is not None:
            self.won.add(winner)

    def simulate(self,times,noise,*,reuse):
        out = {}
        for e in sorted(self.features):
            trace = self.exposure.get(e,[])
            if not reuse:
                trace = trace[:1]
            life = np.zeros(times.shape[1])
            for i,p,_ in trace:
                life += p*times[i]
            if not trace or not trace[-1][2]:
                life += noise[e]
            out[e] = integers(life)
        return out


class Legacy:
    """S36 opened the conditional race once per address, for eligible winners."""
    def __init__(self):
        self.tape = {}

    def visit(self,index,addr,codes,prob,selected):
        if addr in self.tape or codes[selected] is None:
            return
        mass = defaultdict(float)
        for c,p in zip(codes,prob,strict=True):
            if c is not None and p:
                mass[c] += p
        if len(mass)>1:
            total = sum(mass.values())
            self.tape[addr] = (index,{k:v/total for k,v in mass.items()},codes[selected])

    def points(self,times,rng):
        @lru_cache(maxsize=None)
        def value(address,token):
            item = self.tape.get(address)
            n = times.shape[1]
            if item is None:
                life = rng.exponential(size=n)
            else:
                i,mass,winner = item
                life = mass.get(token,0.)*times[i]
                if winner!=token:
                    life = life+rng.exponential(size=n)
            return np.searchsorted(cutoffs(3),integers(life),side="right")
        return value


def old_paths(rows,count,points,repeats):
    """Vectorized rim1 envelope. Compare with the production scalar reader in tests."""
    mask = np.zeros((len(ALPHAS),len(RULES),repeats),dtype=bool)
    if count<MIN_WORDS:
        return mask
    assert len(rows)==count-1
    zero = np.zeros(repeats,dtype=np.int64)
    def score(row,shift=0):
        if row.target is None:
            return zero
        return points((row.head,row.k+shift,row.edge),row.target)
    values = [score(r) for r in rows]
    total = sum(values)
    candidates = {k:total.copy() for k in ("sub","del","ins")}
    plus,minus = {},{}
    for s in range(len(rows),-1,-1):
        prev = values[s-1] if s else zero
        cheap = np.minimum.reduce([zero,*plus.values()])
        candidates["ins"] = np.minimum(candidates["ins"],total-prev+cheap)
        if not s:
            break
        j = s-1
        r = rows[j]
        preserved = total-values[j]-(values[j-1] if j else zero)
        removed = preserved+minus.get(r.head,zero)
        other = np.minimum.reduce([zero,*(v for h,v in plus.items() if h!=r.head)]) if r.head in plus else cheap
        candidates["sub"] = np.minimum.reduce([candidates["sub"],preserved,removed+other])
        if j and s<len(rows):
            old = rows[j-1]
            removed = removed+points((old.head,old.k,old.edge),rows[s].head)
        candidates["del"] = np.minimum(candidates["del"],removed)
        plus[r.head] = plus.get(r.head,zero)+score(r,1)-values[j]
        if r.k:
            minus[r.head] = minus.get(r.head,zero)+score(r,-1)-values[j]
    n = len(rows)-1
    for i,alpha in enumerate(ALPHAS):
        mask[i,0] = total>=required(n,alpha)
        mask[i,1] = mask[i,0] & (count>MIN_WORDS) & (candidates["del"]>=required(n-1,alpha))
        mask[i,2] = mask[i,0] & (candidates["sub"]>=required(n,alpha))
        mask[i,3] = mask[i,0] & (candidates["ins"]>=required(n+1,alpha))
        mask[i,4] = mask[i,:4].all(0)
    return mask


def label(y):
    return {f"{a:g}":{rule:int(v.sum()) for rule,v in zip(RULES,rows,strict=True)}
            for a,rows in zip(ALPHAS,y,strict=True)}


def simulate(item,records,project,lex,stage,*,repeats=REPEATS):
    terms,edges = lex.edges(item["text"])
    features = {e for edge in all_edges(edges) for e in edge.features()}
    post,legacy = Posterior(features),Legacy()
    for i,s in enumerate(records):
        if s.ready:
            address,codes,events = project.project(s.prefix,s.options)
            post.visit(i,events,s.prob,s.selected)
            legacy.visit(i,address,codes,s.prob,s.selected)
    ident = stage+"/"+item["model"]+"/"+item["id"]
    seed = int.from_bytes(hashlib.sha256(ident.encode()).digest()[:8],"big")
    rng = np.random.default_rng([501007,seed])
    times = rng.exponential(size=(len(records),repeats))
    noise = {e:rng.exponential(size=repeats) for e in sorted(features)}
    conditions = {reuse:post.simulate(times,noise,reuse=reuse) for reuse in [True,False]}
    old = TrackReader(project.track,mode="rim1",scale=3)
    points = legacy.points(times,rng)
    result = {}
    for length in [len(terms),*(k for k in SIZES if len(terms)>=k)]:
        units = terms[:length]
        used = edges[:max(0,length-1)]
        m,rows = old.rows(" ".join(units))
        stats = {"S":label(old_paths(rows,m,points,repeats))}
        for name in NAMES[1:]:
            lookup = conditions[name!="R"].__getitem__
            out = Matrix(units,used,WEIGHTS["W" if name=="R" else name],lookup).evaluate(repeats)
            stats[name] = label(out)
        result["full" if not result else str(length)] = stats
    final = {f for e in edges for f in e.features()}
    return dict(words=len(terms),model=item["model"],id=item["id"],
                unique_groups=len({e.group for e in edges}),unique_features=len(final),
                aligned=len(final & post.won),total_wins=len(post.won),probabilities=result)


def evaluate(stage,source,tok,*,quick=False):
    lex = Lexicon(tok)
    project = Projection(tok)
    jobs = {j['id']:j for j in read(HERE.parent/'trace_s49/questions.jsonl')}
    rows = []
    for stem in STAGES[stage]:
        items = read(source/(stem+'.jsonl'))
        for row in items:
            t = time.process_time()
            job = jobs[row['id']]
            check_text(tok,row,job)
            with np.load(source/row['file'],allow_pickle=False) as data:
                steps = verify_rows(data,row)
            result = simulate(row,steps,project,lex,stage)
            rows.append(result)
            p = result['probabilities']['full']
            print(row['file'],result['words'],round(time.process_time()-t,2),
                  [(k,p[k]['0.01']['clean'],p[k]['0.01']['worst']) for k in NAMES],flush=True)
            if quick:
                return
    expected = {"cpu":12,"fastcpu":12,"ar4":48,"paired":24}[stage]
    if len(rows)!=expected or len({(r['model'],r['id']) for r in rows})!=expected:
        raise ValueError("Incomplete S49 packet")
    output = dict(stage=stage,repeats=REPEATS,rows=rows)
    (HERE/("conditional_"+stage+".json")).write_text(json.dumps(output,indent=2,
                                              allow_nan=False,sort_keys=True)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=STAGES)
    cli.add_argument('source',type=Path)
    cli.add_argument('tok')
    cli.add_argument('--quick',action='store_true')
    arg = cli.parse_args()
    evaluate(arg.stage,arg.source,vocabulary(arg.tok),quick=arg.quick)
