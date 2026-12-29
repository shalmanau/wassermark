"""S28. Apply all diagnostic modes to the same 72 S27 outputs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import process_time_ns

import numpy as np

from research.creative_events import workload as base
from research.creative_events.evaluate import classify
from wassermark.event_links import LinkReader, public_plan

HERE = Path(__file__).parent
NAMES = ("s26b","inventory_only","links_only","inventory","links")


def readers(i):
    first=base.reader(i)
    return first, LinkReader(first.key,links=False), LinkReader(first.key)


def assess(rows,grades):
    lookup = {(r["source"],r["model"],r["arm"]):r for r in grades}
    assert len(lookup)==len(rows)==len(grades)==72
    engines = [readers(i) for i in range(len(base.TASKS))]
    records = []
    for r in rows:
        i,model,arm = r["source"],r["model"],r["arm"]
        grade = lookup.pop((i,model,arm))
        book, loose, linked = engines[i]
        n,data,_ = base.specification(i)
        text = r["text"]
        case = dict(source=i,model=model,arm=arm,grade=grade["grade"])
        plan = public_plan(text)
        case.update(sizes=plan.sizes, assignments=plan.assignments, B=plan.price,
                    E=plan.base_price,total=plan.total)
        assert plan.total<=.001
        for method in NAMES:
            reader = book if method=="s26b" else linked if method.startswith("links") else loose
            kwargs = {} if reader is book else dict(standalone=method.endswith("_only"))
            x = reader.detect(text,alpha=.001,**kwargs)
            y = reader.detect(text,alpha=.01,**kwargs)
            assert x==y
            value = classify(x,data,n,arm=="plain")
            case[method] = dict(outcome=value, binding=getattr(x,"binding",None),
                                source=getattr(x,"source",None),p=x.p)
            if method=="s26b":
                assert value == grade["outcome"] == grade["outcome_1pct"]
            elif not method.endswith("_only") and case["s26b"]["outcome"]=="correct":
                assert value=="correct"
        records.append(case)
    assert not lookup
    return records


def aggregate(records, method):
    out = Counter()
    for r in records:
        x = r[method]
        code = x["outcome"]
        before = r["s26b"]["outcome"]
        out[code] += 1
        if code=="correct":
            if r["grade"]=="11111":
                out["joint"] += 1
            if r["grade"][-1]=="0":
                out["unconfirmed_relation"] += 1
            if x["binding"]:
                out[x["binding"]] += 1
            if before!="correct":
                out["added"] += 1
                if r["grade"]=="11111":
                    out["added_joint"] += 1
                if r["grade"][-1]=="0":
                    out["added_unconfirmed"] += 1
        elif before=="correct":
            out["lost"] += 1
        if code=="false_positive" and before!="false_positive":
            out["added_fp"] += 1
    return out


def evaluate():
    records = assess(json.loads((base.HERE/"answers.json").read_bytes()),
                     json.loads((base.HERE/"evaluation.json").read_bytes())["outputs"])
    counts = {m:aggregate(records,m) for m in NAMES}
    check = counts["links"]
    gates = dict(improvement=check["added"]>=3, quality=check["added_joint"]>=2,
                 correct=not check["wrong"], retention=not check["lost"],
                 negatives=not check["added_fp"])
    subs = {}
    for family in base.MODELS:
        for arm in base.ARMS:
            part=[r for r in records if r["model"]==family and r["arm"]==arm]
            subs[family+"_"+arm]={m:aggregate(part,m) for m in NAMES}
    return dict(passed=all(gates.values()),gates=gates,counts=counts,details=subs,outputs=records)


def timing(repeats=11):
    rows = json.loads((base.HERE/"answers.json").read_bytes())
    engines = [readers(i) for i in range(len(base.TASKS))]
    elapsed={"s26b":[],"inventory":[],"links":[]}
    for r in rows:
        for name, engine in zip(elapsed,engines[r["source"]],strict=True):
            text=r["text"]
            engine.detect(text)
            times=[]
            for j in range(repeats):
                start=process_time_ns()
                engine.detect(text)
                times.append((process_time_ns()-start)/1e6)
            elapsed[name].append(median(times))
    return {k:dict(n=len(v),median_ms=median(v),p95_ms=float(np.quantile(v,.95)))
            for k,v in elapsed.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing",action="store_true")
    args=parser.parse_args()
    res=evaluate()
    (HERE/"stories.json").write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")
    print(res["counts"],res["gates"])
    if args.timing:
        print(json.dumps(timing(),indent=2))
