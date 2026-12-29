"""S72-A. Fixed-plan comparison with a common public ranking and a fresh reader."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from research.trace_s49.cpu import save
from .text import HERE, load, Search, fragments
from .channel import LEVELS, M, N, R, RULES, Evidence, book

SEEDS=range(72001,72018)


def bank_data():
    bank=load()
    tr=load("translations")
    if hashlib.sha256((HERE/"johnson.json").read_bytes()).hexdigest()!=tr["source"]:
        raise ValueError("Bank changed")
    catalogue={"en":bank["core"]+bank["extra"]}
    for lang in ("ru","de"):
        catalogue[lang]=tr["outputs"][lang]["translation"]
    if any(len(v)!=N+2 for v in catalogue.values()):
        raise ValueError
    return catalogue


def variants(data,plan):
    extra=sorted(plan)
    def parts(lang,positions):
        items=data[lang]
        return items[:2]+[items[2+i] for i in positions]

    full=parts("en",extra)
    clean=" ".join(full)
    if fragments(clean)!=full:
        raise ValueError("Unexpected original split")
    yield "clean",clean
    for lang in ("ru","de"):
        yield lang," ".join(parts(lang,extra))
    yield "reverse"," ".join(parts("en",extra[::-1]))
    for i in range(len(extra)):
        yield "drop"," ".join(parts("en",extra[:i]+extra[i+1:]))
    body=" ".join(full[2:])
    hits=list(re.finditer(r"[a-zA-Z]+",body))
    mid=hits[len(hits)//2]
    yield "edit"," ".join(full[:2]+[body[:mid.start()]+"detail"+body[mid.end():]])
    pairs=[]
    for a,b in zip(full[2::2],full[3::2],strict=True):
        assert a[-1]=="."
        b=re.sub("^(She|Her) ",lambda t:t[0].lower(),b)
        pairs.append(a[:-1]+", "+b)
    yield "merge"," ".join(full[:2]+pairs)


def assess(f,words,target,stats):
    for factor in LEVELS:
        for rule in RULES:
            result=f.decode(words,factor,rule)
            cell=stats[str(factor)+"/"+rule]
            cell["total"]+=1
            cell["correct" if result==target else "refused" if result is None else "wrong"]+=1
            cell["budget_used"]+=f.size(len(words),factor,rule)
            if rule=="reserve" and len(f.top-words[target])<=1:
                assert result==target


def counts():
    return defaultdict(lambda:defaultdict(Counter))


def run(models,kind):
    data=bank_data()
    base=data["en"][2:]
    search=Search(base,models if kind=="cosine" else None,cache=True)
    by={}
    t=perf_counter()
    for seed in SEEDS:
        words=book(seed)
        panel,marks=counts(),counts()
        retrieval=defaultdict(Counter)
        for index,plan in enumerate(words):
            first=None
            for name,text in variants(data,plan):
                f=search.evidence(text)
                if name=="clean":
                    first=f
                if name=="reverse" and f!=first:
                    raise ValueError("changed by reversal")
                retrieval[name][str(len(f.top-plan))]+=1
                assess(f,words,index,panel[name])
                if index==0:
                    assess(f,words[:1],0,marks[name])
        by[str(seed)]=dict(all=panel,mark=marks,errors=retrieval)
        print(kind,seed,round(perf_counter()-t,1),len(search.cache),flush=True)
    elapsed=perf_counter()-t
    uncached=Search(base,encoder=search.encoder)
    times=[]
    for seed in SEEDS:
        words=book(seed)
        content=next(variants(data,words[0]))[1]
        stamp=perf_counter()
        f=uncached.evidence(content)
        _=f.decode(words,100,"reserve")
        times.append((perf_counter()-stamp)*1000)
    save(HERE/(kind+".json"),dict(by=by,load=search.load_s,index=search.index_s,
                                  cached_elapsed=elapsed,distinct_fragments=len(search.cache),
                                  fresh_ms=times))


def summarize(out):
    by=out["by"]
    assert set(by)==set(map(str,SEEDS))
    bootstrap=np.random.default_rng(72729).integers(0,len(by),size=(4096,len(by)))
    result={}
    for task in ("all","mark"):
        section={}
        for name in next(iter(by.values()))[task]:
            weighted={}
            for factor in LEVELS:
                rule_table={}
                paired=[]
                for rule in RULES:
                    tag=str(factor)+"/"+rule
                    totals=Counter()
                    seq=[]
                    for row in by.values():
                        item=Counter(row[task][name][tag])
                        assert item["total"]==sum(item[k] for k in ("correct","refused","wrong"))
                        totals.update(item)
                        seq.append(item["correct"]/item["total"])
                    if rule=="hard":
                        baseline=np.array(seq)
                    if rule=="reserve":
                        paired=np.array(seq)-baseline
                        assert min(paired)>=0
                    rule_table[rule]=dict(count=totals["total"],ok=totals["correct"],wrong=totals["wrong"],
                                          admitted=totals["budget_used"]/totals["total"])
                rule_table["gain"]=dict(higher=int(np.sum(paired>0)),lower=int(np.sum(paired<0)),
                                        mean=float(np.mean(paired)),
                                        interval=np.quantile(paired[bootstrap].mean(axis=1),[.025,.975]).tolist())
                weighted[str(factor)]=rule_table
            section[name]=weighted
        result[task]=section
    table=result["all"]
    def rate(k):
        a=table[k]["100"]["reserve"]
        return a["ok"]/a["count"]
    admit=(rate("clean")>=.95 and rate("ru")>=.85 and rate("de")>=.85 and rate("drop")>=.80)
    limit=max(p["100"]["reserve"]["wrong"]/p["100"]["reserve"]["count"] for p in table.values())
    gain=table["merge"]["100"]["gain"]["mean"]
    result["gate"]=dict(admit=admit,gain=gain>=.05 and limit<=.01,
                        merge_gain=gain,worst_wrong=limit)
    print(result["gate"])
    for k,item in table.items():
        a=item["100"]
        print(k,a["reserve"]["count"],[a[r]["ok"] for r in RULES],a["reserve"]["wrong"])
    return result


def main(models):
    result={}
    for key in ("lexical","cosine"):
        run(models,key)
        result[key]=summarize(load(key))
    save(HERE/"summary.json",result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models",type=Path)
    main(cli.parse_args().models)
