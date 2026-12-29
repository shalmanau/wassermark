"""S24-F. Common-key controls by private-address rank peeling on fixed inputs."""
from __future__ import annotations

import argparse
from collections import Counter,deque
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

from wassermark.sentence_payload import segments
from .channel import Reader,_insert
from .drafts import HERE,dump,fingerprint
from .evaluate import SEEDS,draw_key

NAMES = ("en-human","en-chat","ru-human","ru-chat")
SHA = "8c7d2d0ab415d24b066906892a8f6fbd6d2e6ca6f2601aa39776ce12a1f410d4"


def reduce_class(v,basis):
    for bit,x in sorted(basis.items(),reverse=True):
        if (v>>bit)&1:
            v ^= x
    return v


def vectors(r,n,private):
    return [t[1<<b] for i,t in enumerate(r.tables(n)) if (private>>i)&1 for b in range(5)]


def price(r,n,private):
    """Return full private rank, unconditional mass and two sequential bounds."""
    d = max(r.active(n).values())
    columns = vectors(r,n,private)
    basis = {}
    for c in columns:
        _insert(basis,c)
    cost = r.fee(n)
    if len(basis)==d:
        return True,cost,cost,cost
    delta = [0]+[v for row in r.tables(n) for v in row[1:]]
    simple = tight = 0.
    for b,w in r.active(n).items():
        mask = ((1<<w)-1)^(((1<<b)-1)<<12)
        projected = {}
        for v in columns:
            _insert(projected,v&mask)
        # Adding the same width tag to all classes permutes their names.
        counts = Counter(reduce_class(v&mask,projected) for v in delta)
        mass = 2.**(-len(projected))
        simple += mass*len(delta)
        tight += mass*max(counts.values())
    if not cost<=tight<=simple:
        raise ArithmeticError("misordered conditional bounds")
    return False,cost,min(1.,simple),min(1.,tight)


def enumerate_small():
    r = Reader(draw_key(2027),.001)
    n = 4
    if r.active(n)!={0:19}:
        raise ValueError("unexpected short profile")
    # X is the shifted state. Evaluate all offsets through the actual correction code.
    values = np.arange(1<<19)
    active = np.array([r.correct(int(x)^r.offset,n).detected for x in values],dtype=np.float64)
    assert active.sum()==125
    counts = []
    for row in r.tables(n):
        centers = {v for v in row}
        possible = set(np.flatnonzero(active).tolist())
        assert len(centers)==32
        assert all({c^v for v in row}<=possible for c in centers)
        counts.append(len(centers))
    bounds = []
    for private in range(16):
        # Independent check: uniformly average over each private bit, without ranks.
        y = active.copy()
        for v in vectors(r,n,private):
            y = .5*(y+y[values^v])
        full,c,s,g = price(r,n,private)
        assert np.max(y)==g and np.mean(y)==c and (not full or np.min(y)==c)
        bounds.append(dict(private_mask=private,rank_full=full,fee=c,simple=s,max_exact=g))
    return dict(n=n,active=int(active.sum()),all=len(active),centers=counts,bounds=bounds)


def peel(reader,documents,total):
    """Open no random labels. O(address occurrences) updates of remaining counts."""
    labels = [tuple(row) if reader.active(len(row)) else () for row in documents]
    alive = [bool(t) for t in labels]
    degree,owner = [0]*total,[0]*total
    position = [0]*total
    for i,doc in enumerate(labels):
        for j,k in enumerate(doc):
            degree[k] += 1
            owner[k] ^= i
            position[k] = j
    private = [0]*len(labels)
    for k,d in enumerate(degree):
        if d==1:
            private[owner[k]] |= 1<<position[k]
    cached = lru_cache(maxsize=None)(lambda n,m:price(reader,n,m))
    def now(i):
        return cached(len(labels[i]),private[i])
    ready = deque(i for i,doc in enumerate(labels) if doc and now(i)[0])
    records = [None]*len(labels)
    cursor = 0
    phase = "peeled"
    while True:
        if ready:
            i = ready.popleft()
            if not alive[i]:
                continue
        else:
            phase = "residual"
            while cursor<len(labels) and not alive[cursor]:
                cursor += 1
            if cursor==len(labels):
                break
            i = cursor
        full,c,s,g = now(i)
        records[i] = dict(phase=phase,full=full,p=c,coarse=s,bound=g)
        alive[i] = False
        for k in labels[i]:
            degree[k] -= 1
            owner[k] ^= i
            if degree[k]==1:
                j = owner[k]
                private[j] |= 1<<position[k]
                if now(j)[0]:
                    ready.append(j)
    return records


def poisson_sf(probabilities,observed):
    """P(sum >= observed), via exact discrete convolution in floating point."""
    if observed<=0:
        return 1.
    mandatory = sum(p==1 for p in probabilities)
    k = observed-mandatory
    if k<=0:
        return 1.
    vals = np.zeros(k+1)
    vals[0] = 1.
    for p in probabilities:
        if 0.<p<1.:
            vals[-1] += p*vals[-2]
            vals[1:-1] = vals[1:-1]*(1-p)+vals[:-2]*p
            vals[0] *= 1-p
    return float(min(1.,vals[-1]))


def report(labels,results,active):
    hist = {}
    for n in sorted({len(t) for t in labels}):
        rows = [r for t,r in zip(labels,results,strict=True) if len(t)==n]
        hist[n] = dict(total=len(rows),hits=sum(x>=0 for x in rows))
    summary = dict(N=len(labels),lengths=hist,groups={},
                   emitted={b:sum(v==b for v in results) for b in (0,4,8,16)})
    for phase in ("all","peeled","residual"):
        indices = [i for i,d in enumerate(active) if d and (phase=="all" or d["phase"]==phase)]
        count = sum(results[i]>=0 for i in indices)
        d = dict(n=len(indices),hits=count,full=sum(active[i]["full"] for i in indices))
        for key in ("p","coarse","bound"):
            d[key] = sum(active[i][key] for i in indices)
        d["upper_tail"] = poisson_sf([active[i]["bound"] for i in indices],count)
        summary["groups"][phase] = d
    assert summary["groups"]["all"]["hits"]==sum(v>=0 for v in results)
    return summary


def collect(source):
    if fingerprint(source)!=SHA:
        raise ValueError("unexpected negative corpus")
    index = {}
    docs = []
    with source.open() as f:
        for raw in f:
            row = json.loads(raw)
            for name in NAMES:
                items = tuple(index.setdefault((i,tuple(x)),len(index))
                              for i,x in enumerate(segments(row[name])))
                docs.append(items)
    assert len(docs)==24000
    return docs,list(index)


def test(source):
    start = time.process_time()
    proof = enumerate_small()
    docs,addresses = collect(source)
    result = []
    for seed in SEEDS:
        for alpha in (.001,.01):
            r = Reader(draw_key(seed),alpha)
            structure = peel(r,docs,len(addresses))
            colors = [r.symbol(i,w) if i<32 else -1 for i,w in addresses]
            output = []
            for labels in docs:
                h = r.read(tuple(colors[i] for i in labels))
                output.append(h.bits if h.detected else -1)
            for j,name in enumerate(NAMES):
                st = report(docs[j::4],output[j::4],structure[j::4])
                st.update(group=name,alpha=alpha,seed=seed)
                result.append(st)
                c = st["groups"]["all"]
                print(seed,alpha,name,c["hits"],c["n"],st["groups"]["residual"]["n"],
                      round(c["bound"],3),round(c["upper_tail"],5),flush=True)
    threshold = .05/48
    exceed = sum(row["groups"][s]["upper_tail"]<threshold for row in result for s in ("all","peeled"))
    totals = {}
    for a in (.001,.01):
        subset = [r["groups"]["all"] for r in result if r["alpha"]==a]
        totals[a] = {k:sum(r[k] for r in subset) for k in ("hits","n","p","bound","coarse")}
    dump(HERE/"fixed.json",dict(sha=SHA,addresses=len(addresses),proof=proof,
                                reports=result,totals=totals,threshold=threshold,
                                exceed=exceed,cpu=time.process_time()-start))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    test(**vars(p.parse_args()))
