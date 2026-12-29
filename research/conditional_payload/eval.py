"""S22g/h. Paired active archive comparison. No raw answers in the exported tables."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from research.competitor_rank.archive import derive, original, records, transfer
from research.competitor_rank.proxy import load
from research.conditional_payload.shortlist import ShortlistReader
from research.visible_race.stop import check, decision, sha
from wassermark.conditional_payload import ConditionalReader, ConditionalLaw
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import ProsePayload, select
from wassermark.score_powers import PowerLaw
from wassermark.walsh_clock import WEIGHTS


LEVELS = (.001,.01)


def make(tok,seed,laws,proxies):
    key = derive(seed)
    readers = dict(s5=ProsePayload(tok,key,score_law=laws[0]))
    if not proxies:
        for d in (2,4):
            readers["d"+str(d)] = ConditionalReader(tok,key,law=laws[d])
    for method in (("rank","shrink") if proxies else ("full","redraw")):
        for k in (1,4):
            readers[method+str(k)] = ShortlistReader(tok,key,k=k,mode=method)
    return readers


def examples(work,tok,proxies):
    main = list(records(tok,original(work,"payload")))
    check(len(main)==144,"missing primary evidence")
    yield "main",main
    if not proxies:
        extra = list(records(tok,transfer(work,"payload")))
        check(len(extra)==96,"missing transfer evidence")
        yield "extra",extra
    control = [r for r in records(tok,original(work,"marker")) if r["view"]=="clean"]
    check(len(control)==72,"missing controls")
    yield "control",control


def read(work,experiments,forecasts):
    tok = vocabulary(work/"qwen/Qwen3-0.6B/tokenizer.json")
    t0 = time.process_time_ns()
    laws = {0:PowerLaw(WEIGHTS),2:ConditionalLaw(2),4:ConditionalLaw(4)}
    init_ms = (time.process_time_ns()-t0)/1.e6
    cache,rows = {},[]
    for name,batch in experiments(work,tok,bool(forecasts)):
        for i,r in enumerate(batch):
            key = r["key"]
            if key not in cache:
                cache[key] = make(tok,key,laws,bool(forecasts))
            readers = cache[key]
            if forecasts:
                folder = forecasts/("payload" if name=="main" else "archive")
                h,infer,project = load(folder/(r["tag"]+".npz"),tok,r["ids"])
            else:
                h,infer,project = None,0.,0.
            results = {}
            # Rotate order to avoid giving the last variant a fixed cache advantage.
            keys = list(readers)
            shift = i%len(keys)
            for k in keys[shift:]+keys[:shift]:
                reader = readers[k]
                t0 = time.process_time_ns()
                if isinstance(reader,ShortlistReader):
                    cand = reader.candidates(r["text"],alternatives=h)
                else:
                    cand = reader.candidates(r["text"])
                hit = select(cand,alpha=.01)
                ms = (time.process_time_ns()-t0)/1.e6
                extra_ms = (infer+project)*1.e3 if forecasts and k!="s5" else 0.
                pair = r["bits"],r["value"]
                mode = {str(a):decision(hit,a,pair) for a in LEVELS}
                b,v = pair
                raw = None if b<=0 else cand[b].tied==1 and cand[b].guess==v
                results[k] = dict(timing=ms,total=ms+extra_ms,raw=raw,outcome=mode,
                                  width=hit.bits if hit.detected else -1,p=hit.p,
                                  payload=hit.value if hit.detected else None)
            rows.append(dict(group=name,model=r["model"],cohort=r["cohort"],ru=r["ru"],bits=b,
                             view=r["view"],tag=r["tag"],n=len(r["ids"]),sha=sha(r["text"].encode()),
                             results=results))
            if i%24==23:
                print(name,i+1,flush=True)
    return init_ms,rows


def summary(rows,key):
    out = {}
    groups = {"main":[r for r in rows if r["group"]=="main"],
              "extra":[r for r in rows if r["group"]=="extra"],
              "presence":[r for r in rows if r["bits"]==0],
              "plain":[r for r in rows if r["bits"]==-1]}
    for field in ("model","cohort","bits","ru"):
        for value in sorted({r[field] for r in rows if r["bits"]>0}):
            groups[str(value)] = [r for r in rows if r[field]==value and r["bits"]>0]
            if field in ("model","bits"):
                for g in ("main","extra"):
                    groups[g+"-"+str(value)] = [r for r in groups[str(value)] if r["group"]==g]
    for g,items in groups.items():
        if not items:
            continue
        entry = out[g] = {}
        for v in ("clean","forced"):
            sub = [r for r in items if r["view"]==v]
            if not sub:
                continue
            p = entry[v] = dict(n=len(sub),raw=sum(r["results"][key]["raw"] is True for r in sub))
            for a in map(str,LEVELS):
                pairs = [(r["results"]["s5"]["outcome"][a],r["results"][key]["outcome"][a])
                         for r in sub]
                s = p[a] = dict(right=sum(y=="right" for x,y in pairs),
                                wrong=sum(y=="wrong" for x,y in pairs),
                                absent=sum(y=="absent" for x,y in pairs),
                                gained=sum(x!="right" and y=="right" for x,y in pairs),
                                lost=sum(x=="right" and y!="right" for x,y in pairs),
                                novel_wrong=sum(x!="wrong" and y=="wrong" for x,y in pairs))
                if v=="forced":
                    prev = {r["tag"].rsplit("-",1)[0]:r["results"][key]["outcome"][a]
                            for r in items if r["view"]=="clean"}
                    s["retained"] = sum(r["results"][key]["outcome"][a]=="right" and
                                        prev[r["tag"].rsplit("-",1)[0]]=="right" for r in sub)
    return out


def statistics(rows,key):
    primary = [r["results"][key] for r in rows if r["group"]=="main"]
    info = {}
    for kind in ("timing","total"):
        ms = [r[kind] for r in primary]
        info[kind] = dict(first=ms[0],median=float(np.median(ms)),p95=float(np.quantile(ms,.95)),
                          sum=sum(ms),n=len(ms))
    return info


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--forecasts",type=Path)
    args = p.parse_args()
    init,rows = read(args.work,examples,args.forecasts)
    output = dict(init_ms=init,counts=Counter(r["group"] for r in rows),
                  digest=sha("".join(r["sha"] for r in rows).encode()),methods={})
    for key in rows[0]["results"]:
        result = summary(rows,key)
        timing = statistics(rows,key)
        output["methods"][key] = dict(cpu_ms=timing,counts=result)
        print(key,round(timing["total"]["median"],2),
              {g:[r["0.001"]["right"] for r in result.get(g,{}).values()] for g in ("main","extra")})
    args.out.write_text(json.dumps(output,separators=(",",":"),allow_nan=False)+"\n")
    args.out.with_suffix(".raw").write_text(json.dumps(rows,allow_nan=False)+"\n")
