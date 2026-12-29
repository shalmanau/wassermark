"""Static reader comparison. Never prints generated or participant texts."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.stats import binomtest

from research.geo_editor.blind import load
from research.geo_editor.tasks import HERE as S29, INSTR, cases
from research.geo_coordinates.cheap import label
from wassermark import cities as c
from wassermark import geo_fuzzy as f


HERE=Path(__file__).parent
LEVELS=(.001,.01)
VARIANTS=("base","weighted","hard","alias")


def compare(data,key):
    pairs=[(row[key]=="right",row["base"]=="right") for row in data]
    gain=sum(a and not b for a,b in pairs)
    loss=sum(b and not a for a,b in pairs)
    p=float(binomtest(gain,gain+loss).pvalue) if gain+loss else 1.
    return dict(gain=gain,loss=loss,p=p,adjusted_2=min(1.,2*p))


def combine(data):
    main=[r for r in data if r["marked"] and not r["wide"]]
    extra=[r for r in data if r["wide"]]
    control=[r for r in data if not r["marked"]]
    assert len(main)==36 and len(extra)==24 and len(control)==12
    out={}
    for k in VARIANTS:
        out[k]=dict(totals=Counter(r[k] for r in main),by_width={
            b:Counter(r[k] for r in main if r["width"]==b) for b in (0,8,16)},
            wide=Counter(r[k] for r in extra),control=Counter(r[k] for r in control),
            paired=compare(main,k))
    return out


def evaluate(inputs,outputs):
    t0=time.process_time_ns()
    index=f.index()
    cold_ms=(time.process_time_ns()-t0)/1e6
    elapsed={k:[] for k in VARIANTS}
    rows=[]
    for job,(task,r) in enumerate(inputs):
        text=outputs[job]["text"]
        typed="   ".join(c.TOKENS.findall(text)).upper()
        base=c.CityReader(c.CityKey.demo(r["key"]))
        active=c.public(c.extract(text)) is None
        for alpha in LEVELS:
            result=dict(id=job,width=r["width"],task=task,marked=r["marked"],wide=r["wide"],
                        alpha=alpha,approximate=active)
            for name in VARIANTS:
                reader=f.FuzzyReader(base,variant=name)
                t0=time.process_time_ns()
                hit=reader.detect(text,alpha=alpha)
                dt=(time.process_time_ns()-t0)/1e6
                if alpha==.001:
                    elapsed[name].append((active,dt))
                if hit!=reader.detect(typed,alpha=alpha):
                    raise AssertionError("different retype "+str((job,name,alpha)))
                result[name]=label(hit,r['bits'],r['num'],r["marked"])
                if not active and result["base"]!=result[name]:
                    raise AssertionError("diverged from exact branch")
            rows.append(result)
        if job%72==71:
            print("verified",job+1,flush=True)
    stats={}
    for k,values in elapsed.items():
        stats[k]=dict(first=values[0][1],median_p95=np.percentile([ms for _,ms in values],[50,95]).tolist(),
                      fuzzy_median_p95=np.percentile([ms for active,ms in values if active],[50,95]).tolist(),
                      calls=sum(x for x,_ in values))
    return rows,dict(build_ms=cold_ms,aliases=len(index[0]),deletions=len(index[1]),cpu_ms=stats)


def assess(rows,timing):
    by_task={str(a):{t:combine([r for r in rows if r["alpha"]==a and r["task"]==t]) for t in INSTR}
             for a in LEVELS}
    source=[r for r in rows if r["alpha"]==.001 and r["marked"] and not r["wide"] and r["task"]!="summary"]
    assert len(source)==180
    errors=Counter(r["task"] for r in source if r["weighted"]=="wrong")
    main=by_task["0.001"]
    forward=main["to_ru"]
    reverse=main["from_ru"]
    assert forward["base"]["totals"]["right"]==14 and reverse["base"]["totals"]["right"]==19
    gate=(forward["weighted"]["totals"]["right"]>=22 and
          reverse["weighted"]["totals"]["right"]>=23 and
          not errors and timing['cpu_ms']['weighted']['median_p95'][0]<50)
    return dict(timing=timing,by_task=by_task,wrong=errors,eligible=gate,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,records=rows)


if __name__=="__main__":
    _,outputs=load(S29)
    inputs=[(tag,r) for r in cases() for tag in INSTR]
    rows,timing=evaluate(inputs,outputs)
    report=assess(rows,timing)
    Path(sys.argv[1]).write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+"\n")
    print("gate",report["eligible"],"errors",report["wrong"],"timing",timing)
    for tag in ("to_ru","from_ru"):
        print(tag,{k:v["totals"] for k,v in report["by_task"]["0.001"][tag].items()})
