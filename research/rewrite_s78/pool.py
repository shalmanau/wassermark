"""Estimate the headroom for replacing the critic at fixed proposal sets."""
from __future__ import annotations

import argparse
from collections import Counter
from math import log2
from pathlib import Path
from random import Random
from statistics import median

from .audit import PEOPLE, prepare, reviews, sample, positions, verify_rows
from .source import HERE, read, save, checksum


def location(r):
    return r["doc"],r["sentence"],tuple(r["locations"])


def candidates(base):
    docs=read(base/"docs.json")
    rows=read(base/"pairs.json")
    if checksum(base/"pairs.json")!=read(base/"cost.json")["nli_sha"]:
        raise ValueError("Source changed")
    verify_rows(rows,docs)
    selected=sample(rows,docs,[True]*len(rows))
    sites=[location(rows[x["pair_ids"]["P"]]) for x in selected]
    chosen=[i for i,r in enumerate(rows) if location(r) in sites]
    by_pair={(rows[i]["src"],rows[i]["alt"]):i for i in chosen}
    if len(set(sites))!=32 or len(chosen)!=len(by_pair) or len(chosen)!=99:
        raise ValueError("Unexpected coverage")
    early={}
    for person in PEOPLE:
        data=read(base/"blind"/person/"items.json")
        early[person]={by_pair[(r["src"],r["alt"])]:r for r in data}
    labels=reviews(base,early)
    pending=[i for i in chosen if i not in labels]
    if len(labels)!=37 or len(pending)!=62:
        raise ValueError("Changed original sample")
    Random(78005).shuffle(pending)
    packs={p:{i:dict(id=j,src=rows[i]["src"],alt=rows[i]["alt"])
              for j,i in enumerate(pending[k::len(PEOPLE)],1)}
           for k,p in enumerate(PEOPLE)}
    return rows,sites,labels,packs


def summarize(rows, sites, grades):
    counts=Counter(k[0] for k in positions(rows))
    sample_counts=Counter(k[0] for k in sites)
    if any(n!=4 for n in sample_counts.values()):
        raise ValueError("Bad sample allocation")
    profile=[]
    by_mode={}
    for mode in ("P","G","all"):
        data=[]
        total=Counter()
        for k in sites:
            candidates=[i for i in grades if location(rows[i])==k
                        and (mode=="all" or mode in rows[i]["ranks"])]
            codes=[grades[i]["grade"] for i in candidates]
            total.update(codes)
            data.append(dict(doc=k[0],choices=len(codes),good=codes.count("111"),
                        factual=sum(c[0]=="1" for c in codes)))
        est={doc:counts[doc]*sum(log2(1+x["good"]) for x in data if x["doc"]==doc)/4
             for doc in sorted(sample_counts)}
        by_mode[mode]=dict(sites_ok=sum(x["good"]>0 for x in data),
              sites_meaning=sum(x["factual"]>0 for x in data),
              alternatives=sum(total.values()), grades=dict(total),
              bits=est,median_bits=median(est.values()),data=data)
    overall=by_mode["all"]
    return dict(by_mode=by_mode,approved=overall["sites_ok"]>=8 and overall["median_bits"]>=16.05)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("mode",choices=("blind","finish"))
    args=p.parse_args()
    base=args.folder
    if base.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError("Keep raw datasets local")
    rows,sites,early,packs=candidates(base)
    if args.mode=="blind":
        prepare(base/"extra",packs)
    else:
        supplement=reviews(base/"extra",packs)
        if early.keys() & supplement.keys():
            raise ValueError("Duplicate rating")
        results=summarize(rows,sites,early|supplement)
        save(base/"pool.json",dict(**results,early=early,supplement=supplement))
        for mode,group in results["by_mode"].items():
            print(mode,group["sites_ok"],group["sites_meaning"],group["grades"],group["median_bits"])
