"""Prespecified paired comparisons for the map-reading experiment."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from scipy.stats import binomtest

from wassermark import cities as c
from wassermark import geo_coordinates as g
from .blind import digest,verify,grades
from .cheap import label
from .tasks import HERE,design,rows


LEVELS=(.001,.01)


def retype(text):
    return " ".join(re.sub(r"[^\w\s]"," ",text.lower()).split())


def compare(records,method):
    gain=sum(r["map"]=="right" and r[method]!="right" for r in records)
    loss=sum(r["map"]!="right" and r[method]=="right" for r in records)
    p=float(binomtest(gain,gain+loss).pvalue) if gain+loss else 1.
    return dict(gain=gain,loss=loss,p=p,p_adjusted=min(1.,2*p))


def combine(records):
    judged=[r for r in records if r["rating"]]
    result=dict(n=len(records),n_audited=len(judged),
                rubric=[sum(int(r["rating"][i]) for r in judged) for i in range(3)],
                strict=sum(r["rating"]=="111" for r in judged),
                strict_right=sum(r["rating"]=="111" and r["map"]=="right" for r in judged),
                cap=sum(r["capped"] for r in records),tokens=sum(r["tokens"] for r in records),
                true_points=sum(r["recovered"] for r in records),matches=Counter(r["recovered"] for r in records),
                exact_value_sets=sum(r["same"] for r in records),extra_points=sum(r["extra"] for r in records),
                gained_from_three=sum(r["map"]=="right" and r["exact"]!="right" for r in records))
    for k in ("map","typed","exact","names","previous"):
        result[k]=Counter(r[k] for r in records)
    return result


def group(records,profile,level):
    series=[r for r in records if r["profile"]==profile and r["level"]==level]
    assert len(series)==36
    out=combine(series)
    out["by_width"]={w:combine([r for r in series if r["width"]==w]) for w in (0,8,16)}
    out["paired_names"]=compare(series,"names")
    out["paired_previous"]=compare(series,"previous")
    out["passed_technical"]=(out["map"]["right"]>=30 and not out["map"]["wrong"] and
                              out["by_width"][16]["map"]["right"]>=9 and
                              out["map"]["right"]>=out["names"]["right"]+8)
    out["passed_quality"]=out["strict_right"]>=8
    out["eligible"]=level==.001 and out["passed_technical"] and out["passed_quality"]
    return out


def evaluate(root,folder,out):
    inputs=rows()
    data=design()
    run,outputs=verify(root)
    scoring=grades(folder,outputs)
    past=json.loads((HERE.parent/"geo_editor"/"result.json").read_bytes())["records"]
    prior={r['i']:{"correct":"right","wrong":"wrong","miss":"silent"}[r["result"]]
           for r in past if r["marked"] and not r["wide"] and r["task"]=="to_ru"}
    assert len(prior)==36 and Counter(prior.values())["right"]==14
    timing,records=[],[]
    for k,(p,t) in enumerate(data):
        base=c.CityReader(c.CityKey.demo(t["key"]))
        reader=g.CoordinateReader(base,p)
        source=inputs[k]["input"]
        answer=outputs[k]
        text=answer["text"]
        truth=Counter(reader.points[i] for i in t["ids"])
        assert truth==Counter(g.extract(source))
        observed=Counter(g.extract(text))
        for a in LEVELS:
            def verdict(result):
                return label(result,t["bits"],t["num"])
            assert verdict(reader.detect(source,alpha=a))=="right"
            start=time.process_time_ns()
            decision=reader.detect(text,alpha=a)
            timing.append((time.process_time_ns()-start)/1e6)
            item=dict(id=k,case=t["i"],level=a,width=t["bits"],profile=p,capped=answer["capped"],
                      tokens=answer["tokens"],map=verdict(decision),price=decision.p,reason=decision.reason,
                      matched=decision.matched,exact=verdict(reader.detect(text,alpha=a,exact=True)),
                      names=verdict(base.detect(text,alpha=a)),previous=prior[t["i"]],rating=scoring.get(k),
                      recovered=sum((truth&observed).values()),extra=sum((observed-truth).values()),same=observed==truth,
                      typed=verdict(reader.detect(retype(text),alpha=a)) if p=="I" else "not_tested")
            records.append(item)
    identical=[j for j in range(36) if inputs[j]['input']==inputs[j+36]['input']]
    assert len(identical)==20
    groups={p:{str(a):group(records,p,a) for a in LEVELS} for p in ("I","A")}
    report=dict(groups=groups,session=run,records=records,median_p95_ms=np.percentile(timing,[50,95]).tolist(),
                n_equal_input=len(identical),same_outputs=sum(outputs[j]["text"]==outputs[j+36]["text"] for j in identical),
                outputs_sha256=digest((root/"outputs.jsonl").read_bytes()),
                ratings_sha256={i:digest((folder/f"r{i}.txt").read_bytes()) for i in range(1,4)})
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for p in groups:
        d=groups[p]["0.001"]
        print(p,d["map"],d["names"],d["strict_right"],d["rubric"],d["paired_names"],d["eligible"])


if __name__=="__main__":
    evaluate(*map(Path,sys.argv[1:]))
