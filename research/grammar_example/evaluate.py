"""Recompute S30 from the frozen short exercise plans, ratings and translations."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from statistics import median
import time

import numpy as np
from scipy.stats import binomtest

from wassermark import grammar_example as ge
from .pilot import DIRECT, PICK, HERE, LANG, fixed_file, package, packets, specification, writer


def grades(rows):
    reports=json.loads((HERE/"ratings.json").read_bytes())
    _,ref=packets(rows)
    scores={}
    for name,ids in ref.items():
        for j,key in enumerate(ids):
            r=reports[name][j]
            assert r["id"]==j
            for index in key:
                if index in scores:
                    raise ValueError("Duplicate grade")
                scores[index]=r["grade"]
    return scores


def verdict(hit,target,marked):
    if not marked:
        return "false_positive" if hit.detected else "negative"
    if not hit.detected:
        return "refusal"
    if hit.data!=target or hit.bits!=8*len(target or b""):
        return "wrong"
    return "correct"


def score(text, detector, data, marked):
    d=dict(shape=list(map(len,ge.extract(text))),words=len(text.split()))
    for suffix,args in (("normal",dict()),("secondary",dict(alpha=.01)),("exact",dict(exact=True))):
        hit=detector.detect(text,**args)
        d[suffix]=verdict(hit,data,marked)
    return d


def ci(k,n):
    x=binomtest(k,n).proportion_ci(confidence_level=.95,method="exact")
    return [x.low,x.high]


def evaluate():
    rows=package()
    assert json.loads((HERE/"examples.json").read_bytes())==json.loads(json.dumps(rows))
    review=grades(rows)
    mt=json.loads((HERE/"translations.json").read_bytes())
    decisions=[]
    sent=sum(x["examples"][PICK] is not None for x in rows[:24])
    languages={}
    for lang in LANG:
        source,dest=(lang,"ru" if lang=="en" else "en")
        direction=source+"-"+dest
        group=[]
        for r in rows:
            i=r["id"]
            chooser=writer(i)
            marked=r["marked"]
            data=specification(i)
            bits=len(data or b"")*8
            item=dict(id=i,lang=source,marked=marked,bits=bits,selected=False)
            for name in (DIRECT,PICK):
                if not (v:=r["examples"].get(name)):
                    continue
                text=v[lang]
                grade=review.pop((i,name,lang))
                item[name]=dict(grade=grade,ok=grade=="111",text=score(text,chooser,data,marked))
                if name==PICK:
                    item["selected"]=True
                    row=r["candidates"][v["index"]]
                    item[name]["lesson"]=score(ge.render(row,lang,explain=True),chooser,data,marked)
                    if marked:
                        item["mt"]=score(mt[direction][str(i)],chooser,data,marked)
            group.append(item)
        decisions.extend(group)
        coded=group[:24]
        def good(x,k):
            return int(x.get(k,{}).get("ok",False))
        x=sum(good(r,DIRECT) for r in coded)
        y=sum(good(r,PICK) for r in coded)
        gain=sum(not good(r,DIRECT) and good(r,PICK) for r in coded)
        loss=sum(good(r,DIRECT) and not good(r,PICK) for r in coded)
        p=binomtest(gain,gain+loss,p=.5,alternative="two-sided").pvalue if gain+loss else 1.
        summaries={}
        for name,focus in (("plain",group[24:]),("example",coded),("lesson",coded),("mt",coded)):
            key="text" if name!="lesson" else "lesson"
            obs=[v.get("mt") if name=="mt" else v.get(PICK,{}).get(key) for v in focus]
            vals=[o for o in obs if o]
            summary={m:dict(Counter(v[m] for v in vals)) for m in ("normal","secondary","exact")}
            summary.update(n=len(obs),unavailable=len(obs)-len(vals),
                           avg_words=sum(o["words"] for o in vals)/len(vals) if vals else None)
            if name!="plain":
                summary["correct_ci"]=ci(summary["normal"].get("correct",0),len(obs))
                summary["by_bits"]=[sum((r["bits"]==b and o and o["normal"]=="correct") or False
                                       for r,o in zip(focus,obs,strict=True)) for b in (0,8,16)]
                summary["joint"]=sum(bool(o and o["normal"]=="correct") and good(r,PICK)
                                     for r,o in zip(focus,obs,strict=True))
            summaries[name]=summary
        normal=summaries["mt"]["normal"]
        gates=dict(coverage=sent>=23,quality=y>=20,retention=y>=x-2,
                   own=summaries["example"]["normal"].get("correct",0)==sent,
                   transfer=normal.get("correct",0)>=16,no_wrong=not normal.get("wrong",0))
        languages[lang]=dict(summaries=summaries,
                             quality=dict(first=x,best=y,plain=sum(good(r,PICK) for r in group[24:]),
                                          improved=gain,lost=loss,unadjusted=p,bonferroni=min(1.,2*p),
                                          best_ci=ci(y,len(coded))),
                             gates=gates,passed=all(gates.values()))
    assert not review
    return dict(passed=all(s["passed"] for s in languages.values()),sent=sent,
                languages=languages,decisions=decisions)


def timing(repeats=21):
    rows=package()
    readers=[writer(i) for i in range(len(rows))]
    stats= {"reading":[],"generation":[]}
    for r in rows:
        i=r["id"]
        if not r["marked"] or not r["examples"][PICK]:
            continue
        rng=np.random.default_rng([889621,i])
        run=readers[i]
        for lang in LANG:
            txt=r["examples"][PICK][lang]
            target=specification(i)
            times,draws=[],[]
            for trial in range(1+repeats):
                start=time.process_time_ns()
                run.detect(txt)
                end=time.process_time_ns()
                run.generate(target,lang=lang,rng=rng)
                done=time.process_time_ns()
                if trial:
                    times.append((end-start)/1e6)
                    draws.append((done-end)/1e6)
            stats["reading"].append(median(times))
            stats["generation"].append(median(draws))
    return {k:dict(n=len(v),median_ms=median(v),p95_ms=float(np.percentile(v,95)))
            for k,v in stats.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing",action="store_true")
    args=parser.parse_args()
    result=evaluate()
    fixed_file(HERE/"evaluation.json",result)
    for lang,data in result["languages"].items():
        print(lang,data["quality"],data["gates"])
        for name,value in data["summaries"].items():
            print(name,value["normal"],value["secondary"],value["exact"],value.get("by_bits"))
    if args.timing:
        print(timing())
