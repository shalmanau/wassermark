"""S22e/f. Active paired marker checks on unchanged archived outputs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import gammaincc

from research.competitor_rank.archive import derive, original, records, transfer
from research.competitor_rank.proxy import load
from research.visible_race.stop import check, decision, sha
from wassermark.competitor_rank import fisher_observed, shrink, token_clocks, values
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import ProsePayload, select
from wassermark.score_powers import PowerLaw
from wassermark.walsh_clock import Decoding, WEIGHTS
from wassermark.wordcode import words


METHODS = ("s5","rank","hedged","shrink05","shrink20","shrink50")
LEVELS = (.001,.01)


def review(text,ids,reader,alternatives):
    """Check baseline equivalence before replacing width-zero p only."""
    base = reader.candidates(text)
    n = len(ids)
    check(base[0].units==n and n>0,"empty archive event")
    start = time.process_time_ns()
    e,a = token_clocks(reader.local,ids,alternatives)
    table_ms = (time.process_time_ns()-start)/1.e6
    terms = dict(s5=fisher_observed(e),rank=values(e,a),hedged=values(e,a,1.),
                 shrink05=shrink(e,a),shrink20=shrink(e,a,.2),shrink50=shrink(e,a,.5))
    answer = {}
    for method,w in terms.items():
        p = float(gammaincc(n,math.fsum(w)))
        cand = dict(base)
        cand[0] = Decoding(0,p,1,n,n)
        if method=="s5":
            check(math.isclose(base[0].p,p,abs_tol=1.e-12),"unexpected marker baseline")
        answer[method] = dict(p=p,z=(math.fsum(w)-n)/math.sqrt(n),
                              result={str(x):decision(select(cand,alpha=x),x,(0,None))
                                      for x in LEVELS})
    addresses = reader.local.addresses(ids)
    repeated = np.array([i>0 for _,i in addresses])
    groups = {}
    for name,mask in (("first",~repeated),("repeat",repeated)):
        groups[name] = dict(n=int(mask.sum()),forecast=int(np.isfinite(a[mask]).sum()),
                            scores={k:float(v[mask].sum()) for k,v in terms.items()})
    return answer,groups,table_ms


def overlap(before,after):
    common = set(before).intersection(after)
    out = {}
    for mode in ("first","repeat","all"):
        match = [k for k in common if mode=="all" or (k[0][1]>0)==(mode=="repeat")]
        tv = []
        for k in match:
            a,b = before[k],after[k]
            if a and b:
                tv.append(.5*math.fsum(abs(a.get(j,0.)-b.get(j,0.)) for j in a.keys()|b.keys()))
        out[mode] = dict(same=len(match),projected=len(tv),tv_sum=math.fsum(tv),
                         changed=sum(x>1.e-10 for x in tv))
    return out


def evaluate(work,folder,dataset):
    tok = vocabulary(work/"qwen/Qwen3-0.6B/tokenizer.json")
    rows = (original(work,"marker") if dataset=="archive" else list(transfer(work,"marker")))
    readers,law,series = {},PowerLaw(WEIGHTS),[]
    for r in records(tok,rows):
        seed = r["key"]
        if seed not in readers:
            readers[seed] = ProsePayload(tok,derive(seed),score_law=law)
        reader = readers[seed]
        text,ids = r["text"],r["ids"]
        h,t1,t2 = load(folder/(r["tag"]+".npz"),tok,ids)
        answer,groups,t3 = review(text,ids,reader,h)
        events = dict(zip(zip(reader.local.addresses(ids),ids,strict=True),h,strict=True))
        check(len(events)==len(ids),"nonunique addresses")
        if r["view"]=="clean":
            last,comparison = events,None
        else:
            comparison = overlap(last,events)
        series.append(dict(tag=r["tag"],cohort=r["cohort"],model=r["model"],ru=r["ru"],
                           group="plain" if r["bits"]<0 else r["view"],n=len(ids),words=len(words(text)),
                           digest=sha(text.encode()),timing=dict(forecast=t1*1.e3,project=t2*1.e3,table=t3),
                           cells=groups,comparison=comparison,methods=answer))
    check(len(series)==108 and len({r["tag"] for r in series})==108,"unexpected sample")
    return series


def pooled(rows):
    out = {}
    for subset in ("plain","clean","forced"):
        items = [r for r in rows if r["group"]==subset]
        if not items:
            continue
        entry = out[subset] = dict(count=len(items),n=sum(r["n"] for r in items),
                                    words=sum(r["words"] for r in items),cells={},methods={})
        for group in ("first","repeat"):
            cells = [r["cells"][group] for r in items]
            n = sum(c["n"] for c in cells)
            entry["cells"][group] = dict(n=n,forecast=sum(c["forecast"] for c in cells),
                                         mean={k:math.fsum(c["scores"][k] for c in cells)/n if n else None
                                               for k in METHODS})
        if subset=="forced":
            entry["common"] = {group:{k:sum(r["comparison"][group][k] for r in items)
                                      for k in ("same","projected","tv_sum","changed")}
                               for group in ("first","repeat","all")}
        for k in METHODS:
            z = [r["methods"][k]["z"] for r in items]
            method = entry["methods"][k] = dict(mean_z=float(np.mean(z)))
            for level in map(str,LEVELS):
                pairs = [(r["methods"]["s5"]["result"][level],r["methods"][k]["result"][level])
                         for r in items]
                method[level] = dict(counts=Counter(b for _,b in pairs),
                                    gained=sum(b=="right" and a!="right" for a,b in pairs),
                                    lost=sum(a=="right" and b!="right" for a,b in pairs),
                                    new_error=sum(b=="wrong" and a!="wrong" for a,b in pairs))
                if subset=="plain":
                    c = method[level]["counts"]
                    method[level]["issued"] = c["right"]+c["wrong"]
    return out


def summarize(series,folder):
    summary = {"all":pooled(series)}
    for group in ("cohort","model","ru"):
        for value in sorted({r[group] for r in series}):
            summary[str(value)] = pooled([r for r in series if r[group]==value])
    profile = json.loads((folder/"meta.json").read_bytes())
    profile.pop("records")
    timings = {}
    for kind in ("forecast","project","table","total"):
        ms = [sum(r["timing"].values()) if kind=="total" else r["timing"][kind] for r in series]
        timings[kind] = dict(median=float(np.median(ms)),p95=float(np.quantile(ms,.95)),
                             sum=math.fsum(ms))
    return dict(profile=profile,timing_ms=timings,sets=summary)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--dataset",choices=("archive","transfer"),default="archive")
    args = p.parse_args()
    rows = evaluate(args.work,args.folder,args.dataset)
    out = summarize(rows,args.folder)
    (args.folder/"evidence.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    for group,d in out["sets"]["all"].items():
        print(group,[(k,m["0.001"]["counts"]["right"],m["0.001"]["counts"]["wrong"])
                     for k,m in d["methods"].items()])
