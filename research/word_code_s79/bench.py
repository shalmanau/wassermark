"""S79 fixed-grid experiment. No text, word sequence or person ID in JSON."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np

from .codec import Book, MIN_WORDS, MODES, SearchLimit, WEIGHTS, words
from .strict import Strict, center

SEEDS=range(79001,79013)
TARGET="h"


def strict_coverage(b,rows,budget):
    """Enumerate all allowed path sums. Width-w centers form a binary coset."""
    layer={(0,0):np.array([0],dtype=np.uint32)}
    for group in rows:
        new=defaultdict(list)
        count=0
        for (off,cost),states in layer.items():
            for option in group:
                price=cost+option.edits
                if price>budget:
                    continue
                count+=len(states)
                if count>2_000_000:
                    raise SearchLimit("strict auxiliary enumeration cap")
                n,_,z=b._extend(off,off,option.seq)
                new[n,price].append(states^z)
        layer={tag:np.concatenate(bucket) for tag,bucket in new.items()}
    reachable=np.zeros(b.p,dtype=np.bool_)
    for (n,_),states in layer.items():
        if n>=MIN_WORDS:
            reachable[states^b._length(n)]=True
    count={}
    a=np.flatnonzero(reachable).astype(np.uint32)
    width=1
    for target in sorted(set(WEIGHTS[b.weights])):
        while width<target:
            a=np.minimum(a,a^center(width,b.r))
            width*=2
        count[target]=int(target*np.unique(a).size)
    return count


def diagnostic(b,result):
    t=process_time()
    assert b.read(result.text)==TARGET
    read_us=round(1e6*(process_time()-t),1)
    seq=tuple(words(result.text))
    assert b.read("\n".join(seq).upper())==TARGET
    active=set(result.positions)
    inside=type(b) is Book and b.mode in ("grid","adaptive")
    if inside:
        assert len(active)*5<=len(seq)
    b._score=lru_cache(4096)(b._score)
    b._jump=lru_cache(4096)(b._jump)
    # Each row is [correct, wrong, refused]. Reuse only tokens in this text.
    counts={fix:[0,0,0] for fix in ("replace","delete","insert")}
    swapped=[]
    for i,w in enumerate(seq):
        other=next(x for x in seq[i+1:]+seq[:i] if x!=w)
        swapped.append(w if i in active else other)
        for name,edit in zip(counts,(
                seq[:i]+(other,)+seq[i+1:],
                seq[:i]+seq[i+1:],
                seq[:i]+(other,)+seq[i:])):
            answer=b.decode(edit)
            counts[name][0 if answer==TARGET else 2 if answer is None else 1]+=1
            if name=="replace" and ((inside and i not in active) or isinstance(b,Strict)):
                assert answer==TARGET
    assert b.decode(swapped)==TARGET
    del b._score,b._jump
    return dict(words=len(seq),active=len(active),edits=result.edits,read_us=read_us,**counts)


def once(arm,i,rows,budget,seed,mode,weights):
    strict=mode=="strict"
    b=Strict(seed,weights=weights) if strict else Book(seed,mode=mode,weights=weights)
    info=dict(arm=arm,id=i,seed=seed,mode=mode,weights=weights,p=b.p)
    t=process_time()
    try:
        job=b.analyze(rows,TARGET,budget,coverage=not strict)
        search_ms=round(1e3*(process_time()-t),3)
        mass=strict_coverage(b,rows,budget) if strict else job.fractions
    except SearchLimit as exc:
        return dict(**info,limit=str(exc),mass={w:0 for w in set(WEIGHTS[weights])})
    if job.result is not None:
        info["hit"]=diagnostic(b,job.result)
    return dict(**info,mass=mass,work=job.transitions,search_ms=search_ms)


def summaries(data):
    for arm in ("C","P"):
        for weights in WEIGHTS:
            for mode in MODES+("strict",):
                sub=[x for x in data if (x["arm"],x["weights"],x["mode"])==(arm,weights,mode)]
                t=WEIGHTS[weights][1]
                width=lambda x,w: x["mass"][int(w) if 1 in x["mass"] else str(w)]/x["p"]
                h=[x["hit"] for x in sub if "hit" in x]
                doc=[mean(width(x,t) for x in sub if x["id"]==i)
                     for i in sorted(set(x["id"] for x in sub))]
                score={str(w):round(mean(width(x,w) for x in sub),8)
                       for w in sorted(set(WEIGHTS[weights]))}
                remove=lambda name:[sum(x[name][j] for x in h) for j in range(3)]
                cpu=[x["search_ms"] for x in sub if "search_ms" in x]
                yield dict(arm=arm,weights=weights,mode=mode,coverage=score,
                           h_by_doc=[round(a,8) for a in doc],
                           h_gate=mean(doc)>=.25 and sum(a>=.10 for a in doc)>=4,
                           hits=len(h),attempts=len(sub),limits=len(sub)-len(cpu),
                           edits=round(mean(x["edits"] for x in h),2) if h else None,
                           active=sum(x["active"] for x in h),words=sum(x["words"] for x in h),
                           replace=remove("replace"),insert=remove("insert"),delete=remove("delete"),
                           search_ms=round(mean(cpu),3) if cpu else None,
                           read_us=round(mean(x["read_us"] for x in h),1) if h else None)


def main():
    from research.inline_s75.run import records
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    data=[]
    inputs=[]
    start=process_time()
    for arm,i,text,rows,formal,_ in records():
        budget=len(words(text))//4
        inputs.append(dict(arm=arm,id=i,words=len(words(text)),formal=formal,budget=budget))
        for weights in WEIGHTS:
            for seed in SEEDS:
                for mode in MODES+("strict",):
                    data.append(once(arm,i,rows,budget,seed,mode,weights))
        print(arm,i,len(data),round(process_time()-start,1),flush=True)
    stats=list(summaries(data))
    if args.write:
        path=Path(__file__).with_name("results.json")
        path.write_text(json.dumps(dict(inputs=inputs,summary=stats,data=data),
                                   separators=(",",":"))+"\n")
    for x in stats:
        print(x["arm"],x["weights"],x["mode"],x["coverage"],x["hits"],x["replace"],x["limits"])


if __name__=="__main__":
    main()
