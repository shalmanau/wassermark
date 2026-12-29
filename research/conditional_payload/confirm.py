"""S22h-G: pair frozen readers on a single, fully reconciled set of active answers."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import resource
import time

import numpy as np

from research.conditional_payload.blind import ARMS,grades,reconcile
from research.conditional_payload.eval import LEVELS,make
from research.conditional_payload.generate import KEYS
from research.grounded_prose.evaluate import classify,telemetry
from research.paired_prose.evaluate import forced
from research.visible_race.stop import check
from wassermark.conditional_payload import ConditionalLaw
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import select
from wassermark.score_powers import PowerLaw
from wassermark.walsh_clock import WEIGHTS
from wassermark.wordcode import lexical_text


METHODS=("s5","d2","d4","full1","full4")
VIEWS=("clean","typed","forced_10","forced_30","forced_50","forced_70","forced_90")


def block_sign(deltas):
    """One-sided block sign test conditional on the absolute observed effects."""
    pmf=Counter({0:1})
    for x in deltas:
        if not x:
            continue
        new=Counter()
        for s,w in pmf.items():
            new[s+abs(int(x))]+=w
            new[s-abs(int(x))]+=w
        pmf=new
    threshold=sum(deltas)
    return sum(w for s,w in pmf.items() if s>=threshold)/pmf.total()


def reader_suite(tok):
    laws={0:PowerLaw(WEIGHTS),2:ConditionalLaw(2),4:ConditionalLaw(4)}
    return {seed:{k:r for k,r in make(tok,seed,laws,False).items() if k in METHODS} for seed in KEYS}


def observe(order,r,readers):
    """Measure all views, rotating the first variant on every text."""
    text=r["text"]
    views=dict(clean=text,typed=lexical_text(text).upper().replace(' ','   '))
    views.update(forced(text,readers["s5"].local))
    check(tuple(views)==VIEWS,"missing edit")
    b,v=r["bits"],r["payload"]
    result,initial={},{}
    for view,body in views.items():
        z=result[view]={}
        j=order%len(METHODS)
        for k in METHODS[j:]+METHODS[:j]:
            t=time.process_time_ns()
            candidates=readers[k].candidates(body)
            hit=select(candidates,alpha=.01)
            ms=(time.process_time_ns()-t)/1.e6
            if view=="clean":
                initial[k]=candidates
            elif view=="typed":
                check(candidates==initial[k],"typed version differs")
            raw=bool(b and candidates[b].tied==1 and candidates[b].guess==v)
            z[k]=dict(ms=ms,p=float(hit.p),raw=raw,units=int(candidates[0].units),
                      result={str(a):classify(candidates,b,v,a,not b) for a in LEVELS})
        order+=1
    return result


def compare(rows,method,alpha,view):
    """Pairing is by answer, even where individual edit variants repeat."""
    names=VIEWS[2:] if view=="forced" else (view,)
    counts=Counter()
    for r in rows:
        clean=r["results"]["clean"][method]["result"][alpha]
        for name in names:
            z=r["results"][name]
            verdict=z[method]["result"][alpha]
            base=z["s5"]["result"][alpha]
            counts.update({"n":1,verdict:1,"raw":int(z[method]["raw"]),
                           "strict_right":int(verdict=="right" and r["grade"].startswith("22")),
                           "rich_right":int(verdict=="right" and r["grade"]=="222"),
                           "gains":int(verdict=="right" and base!="right"),
                           "losses":int(verdict!="right" and base=="right"),
                           "novel_wrong":int(verdict=="wrong" and base!="wrong"),
                           "was_right":int(clean=="right"),
                           "retained":int(verdict==clean=="right")})
    for key in ("right","wrong","false","silent"):
        counts[key]+=0
    check(counts["n"]==sum(counts[k] for k in ("right","wrong","false","silent")),
          "missing verdict")
    return counts


def group(items,all_views=False):
    views=VIEWS+("forced",) if all_views else ("clean","forced_10","forced")
    return {k:{str(a):{v:compare(items,k,str(a),v) for v in views} for a in LEVELS} for k in METHODS}


def inference(active):
    draws=np.random.default_rng(228604).integers(0,24,size=(10000,24))
    result={}
    for view in ("clean","forced_10"):
        s=compare(active,"d2","0.001",view)
        blocks=[]
        for i in range(24):
            rows=[r for r in active if r["question"]==i]
            check(len(rows)==4,"unmatched block")
            pair=compare(rows,"d2","0.001",view)
            blocks.append(pair["gains"]-pair["losses"])
        boot=np.asarray(blocks)[draws].sum(axis=1)/len(active)
        delta={f:compare([r for r in active if r["family"]==f],"d2","0.001",view) for f in ("ar","fast")}
        by_model={f:d["gains"]-d["losses"] for f,d in delta.items()}
        check(sum(by_model.values())==sum(blocks)==s["gains"]-s["losses"],"block total")
        result[view]=dict(per_question=blocks,net=sum(blocks),by_model=by_model,
                          gains=s["gains"],losses=s["losses"],novel_wrong=s["novel_wrong"],
                          p=block_sign(blocks),ci95=np.quantile(boot,[.025,.975]).tolist(),
                          gate=sum(blocks)>=4 and not s["novel_wrong"] and min(by_model.values())>=0)
    return dict(views=result,effect=all(x["gate"] for x in result.values()),
                supported=all(x["gate"] and x["p"]<=.05 for x in result.values()))


def readiness(group,baseline):
    x=group["scores"]["d2"]["0.01"]
    return (group["strict"]>=16 and group["strict"]>=baseline-4 and
            x["clean"]["strict_right"]>=12 and x["forced"]["strict_right"]>=48 and
            not (x["clean"]["wrong"] or x["forced"]["wrong"]))


def aggregate(rows,record):
    active=[r for r in rows if r["arm"]!="plain"]
    plain=[r for r in rows if r["arm"]=="plain"]
    info=dict(marked=group(active,True),plain=group(plain,True),inference=inference(active),
              quality={},by_width={},timing_ms={})
    for b in (8,16):
        info["by_width"][b]=group([r for r in active if r["arm"]=="local"+str(b)])
    for name in METHODS:
        values=[r["results"][v][name]["ms"] for r in rows for v in VIEWS]
        orig=values[::len(VIEWS)]
        info["timing_ms"][name]=dict(n=len(values),first=values[0],sum=sum(values),
                                     median=float(np.median(values)),p95=float(np.percentile(values,95)),
                                     clean_median=float(np.median(orig)),clean_p95=float(np.percentile(orig,95)))
    for family in ("ar","fast"):
        modes=info["quality"][family]={}
        for arm in ARMS:
            samples=[r for r in rows if r["family"]==family and r["arm"]==arm]
            grades=[r["grade"] for r in samples]
            raw=[record[family,arm,i] for i in range(24)]
            t=telemetry(raw)
            t.update(aligned=sum(r["aligned"] for r in raw),
                     off_prefix=sum(r["off_prefix"] or 0 for r in raw),
                     units=sum(r["results"]["clean"]["s5"]["units"] for r in samples))
            g=modes[arm]=dict(grades=grades,strict=sum(x.startswith("22") for x in grades),
                              rich=grades.count("222"),facts=sum(x[0]=="2" for x in grades),
                              language=sum(x[1]=="2" for x in grades),telemetry=t,scores=group(samples))
            if arm!="plain":
                g["quality_and_reading"]=readiness(g,modes["plain"]["strict"])
                g["practical_gate"]=g["quality_and_reading"] and info["inference"]["effect"]
    return info


def evaluate(tok,data,folder,blind,cache,out):
    inputs,record,sums,meta=reconcile(tok,data,folder)
    ratings,manifest=grades(blind,inputs,record)
    tokenizer=vocabulary(tok)
    readers=reader_suite(tokenizer)
    results=[]
    for f in ("ar","fast"):
        for i in range(24):
            for arm in ARMS:
                row=record[f,arm,i]
                value=observe(len(results)*len(VIEWS),row,readers[row["key"]])
                results.append(dict(family=f,arm=arm,question=i,grade=ratings[f,arm,i],results=value))
            if i%6==5:
                print(f,i+1,"questions",flush=True)
    check(len(results)==144,"missing results")
    cache.write_text(json.dumps(results,allow_nan=False)+"\n")
    output=aggregate(results,record)
    output.update(hashes=sums,session=meta,grades_sha=manifest,
                  max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    out.write_text(json.dumps(output,separators=(',',':'),allow_nan=False)+"\n")
    print(output["inference"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("tok","data","folder","blind","cache","out"):
        p.add_argument(name,type=Path)
    evaluate(**vars(p.parse_args()))
