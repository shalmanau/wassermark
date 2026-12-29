"""S30e. Integrate exact output frequencies over all proposals on each book."""
from __future__ import annotations

import argparse
from fractions import Fraction
from functools import lru_cache
from statistics import mean,median
from time import process_time_ns

import numpy as np

from wassermark import grammar_structure as st, grammar_verb as gv

from . import balance as b
from .balance_check import exact_risks,proposals
from .pilot import fixed_file,HERE,LANG

MODES=("transfer","diverse")
ARMS=("best","local","balanced")
PREVIOUS=(889601,889603,889607)


def number(value):
    return dict(exact=str(value),value=float(value))


@lru_cache(maxsize=6)
def all_offers(groups):
    return np.array(proposals(groups,3),dtype=np.int64)


def votes(offers,selected):
    count=selected.sum(axis=1)
    assert np.all(count>0)
    return (6//count[:,None])*selected


def direct_votes(offers,selector):
    """Vector form of the closed formula. Exact unit 1/(6k)."""
    groups=np.array(selector.groups)[offers]
    good=np.array(selector.valid)[offers]
    num=good.sum(axis=1,keepdims=True)
    offsets=(num*np.array(selector.d)[groups]-np.array(selector.v)[groups])*good
    net=selector.k*(num-1)+num*offsets-offsets.sum(axis=1,keepdims=True)
    factor=6//np.maximum(1,num*(num-1))
    w=np.where(num==1,6*selector.k,net*factor)*good
    assert np.all(w>=0) and np.all(w.sum(axis=1)==6*selector.k)
    return w


def law(offers,scores,mass,total):
    counts=np.zeros(len(scores),dtype=np.int64)
    np.add.at(counts,offers.ravel(),mass.ravel())
    assert int(counts.sum())==total
    weights=counts.tolist()
    collision=Fraction(sum(z*z for z in weights),total**2)
    merit=Fraction(sum(a*c for a,c in zip(scores,weights,strict=True) if a is not None),total)
    return dict(collision=number(collision),merit=number(merit),support=sum(c>0 for c in weights),
                numerator=weights,denominator=int(total))


def exact(selector,scores):
    k=selector.k
    if not k:
        return None
    all_s=all_offers(selector.groups)
    observed=np.array(selector.valid)[all_s]
    issued=np.any(observed,axis=1)
    a=int(issued.sum())
    subset=all_s[issued]
    eligible=observed[issued]
    assert len(all_s)==b.elementary(selector.d,3)
    blocks=b.flow(selector.d,selector.v,3)
    assert blocks is not None
    assert sum(w for _,w,_ in blocks)==a
    # All templates must be represented exactly by the compressed network.
    grouping=np.array(selector.groups)[subset]
    masks=((1<<grouping)*eligible).sum(axis=1)
    hist=np.bincount(masks)
    assert sum(1 for z in hist if z)==len(blocks)
    for idx,w,_ in blocks:
        assert hist[sum(1<<j for j in idx)]==w
    merits=np.array([v if v is not None else -10**6 for v in scores])[subset]
    maximizer=merits==merits.max(axis=1,keepdims=True)
    result=dict(offered=len(all_s),issued=a,refusal=number(Fraction(len(all_s)-a,len(all_s))),
                blocks=len(blocks))
    best=law(subset,scores,votes(subset,maximizer),6*a)
    local=law(subset,scores,votes(subset,eligible),6*a)
    balanced=law(subset,scores,direct_votes(subset,selector),6*k*a)
    assert all(c==6*a*ok for c,ok in zip(balanced["numerator"],selector.valid,strict=True))
    if min(selector.d)==max(selector.d):
        tv,rel=exact_risks(selector.v,selector.d[0])
        assert rel==k*Fraction(local["collision"]["exact"])-1
    for name,row in zip(ARMS,(best,local,balanced),strict=True):
        result[name]=row
    return result


def prepared(detector,index,n):
    words=[detector.word(index,t) for t in range(n)]
    scores=[st.merit(z) for z in words]
    policy=b.Selector([i%gv.V for i in range(n)],[s is not None for s in scores])
    return words,scores,policy


def benchmark(detector,index,n,policy,seed,repeats=15):
    rng=np.random.default_rng([953057,seed,n])
    pool=all_offers(policy.groups)
    offers=pool[rng.integers(len(pool),size=repeats)]
    build=[]
    choose=[]
    local=[]
    for offered in offers.tolist():
        start=process_time_ns()
        prepared(detector,index,n)
        build.append(process_time_ns()-start)
        start=process_time_ns()
        policy.choose(offered,rng=rng)
        choose.append(process_time_ns()-start)
        start=process_time_ns()
        accepted=[i for i in offered if st.merit(detector.word(index,i)) is not None]
        if accepted:
            _=accepted[int(rng.integers(len(accepted)))]
        local.append(process_time_ns()-start)
    return tuple(median(d)*1e-3 for d in (build,choose,local))


def trial(seed,mode,data,style,timing):
    detector=gv.Exercise(gv.Key.demo(seed),mode=mode)
    index=gv.ge.message(data)
    n=gv._size(index,detector.sizes)
    words,scores,policy=prepared(detector,index,n)
    for row,valid in zip(words,policy.valid,strict=True):
        if not valid:
            continue
        for lang in LANG:
            text=st.render(row,lang,style)
            received=detector.detect(text,alpha=.001)
            if not (received.detected and received.data==data):
                raise ValueError(f"Bad read for {seed}, {mode}, {lang}")
    record=dict(seed=seed,mode=mode,bits=8*len(data or b""),versions=n,
                eligible=policy.k,read=len(LANG)*policy.k,observed=exact(policy,scores))
    if timing is not None:
        timing[mode,n].append(benchmark(detector,index,n,policy,seed))
    return record


def summary(rows):
    out=dict(n=len(rows),unavailable=sum(not t["eligible"] for t in rows),
             read=sum(t["read"] for t in rows))
    seen=[r["observed"] for r in rows if r["observed"]]
    if not seen:
        return out
    out["mean_refusal"]=(sum(z["refusal"]["value"] for z in seen)+out["unavailable"])/len(rows)
    out["mean_eligible"]=mean(t["eligible"] for t in rows)
    for name in ARMS:
        out[name]={k:mean(r[name][k]["value"] for r in seen) for k in ("collision","merit")}
    best,balanced=out["best"],out["balanced"]
    out["relative_improvement"]=1-balanced["collision"]/best["collision"]
    out["merit_loss"]=best["merit"]-balanced["merit"]
    return out


def evaluate(timing):
    items=[]
    old=[]
    for i,seed in enumerate(PREVIOUS):
        old.append(trial(seed,"diverse",bytes(2),i,None))
    for i in range(48):
        data=np.random.default_rng([953003,i]).bytes(i%3) if i%3 else None
        for mode in MODES:
            items.append(trial(953001+i,mode,data,i//3%3,timing))
    tables={mode:{str(bits):summary([r for r in items if r["bits"]==bits and r["mode"]==mode])
                  for bits in (0,8,16)} for mode in MODES}
    primary=tables["diverse"]["16"]
    threshold=primary["relative_improvement"]>=.2 and primary["merit_loss"]<=2
    return dict(passed=threshold,tables=tables,previous=old,records=items)


if __name__=="__main__":
    from collections import defaultdict
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timing",action="store_true")
    args=ap.parse_args()
    times=defaultdict(list) if args.timing else None
    output=evaluate(times)
    fixed_file(HERE/"balance_trials.json",output)
    print("S30e additional review",output["passed"])
    for mode,cases in output["tables"].items():
        for bits,summary_row in cases.items():
            print(mode,bits,summary_row)
    for row in output["previous"]:
        print(row["seed"],row["eligible"],row["observed"]["refusal"]["value"],
              [row["observed"][a]["collision"]["value"] for a in ARMS])
    if times:
        for index,v in times.items():
            print(index,"microseconds, median",np.median(v,axis=0),"p95",np.quantile(v,.95,axis=0))
