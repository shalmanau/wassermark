"""S54. Local counterfactuals on frozen S49 mass histories."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from research.trace_s49.audit import check_text, digest, verify_rows
from research.trace_s49.blind import read
from research.word_pivots.replay import STAGES
from wassermark.pivot_sampling import Projection
from wassermark.prose_generate import vocabulary
from .transport import Memory, strategy

HERE = Path(__file__).parent
S49 = HERE.parent/"trace_s49"
RULES = ("steer","fresh","temp","matched")
GROUPS = ("all","first","repeated","sharp","not_sharp")


def analyse(project, record):
    mem = Memory()
    budget = {method:1. for method in RULES}
    data = {g:{k:np.zeros(3) for k in RULES} for g in GROUPS}
    counts = {g:0 for g in GROUPS}
    profile = defaultdict(float)
    eligible = 0
    for s in record:
        if not s.ready:
            continue
        t = time.process_time()
        events = project.project(s.prefix,s.options)[2]
        active = mem.active(events,s.prob)
        winner = events[s.selected]
        profile["projection"] += time.process_time()-t
        if len(active.p)>1:
            eligible += 1
            buckets = ("all", "repeated" if active.repeat.any() else "first",
                       "sharp" if max(active.p.max(),1.-active.p.sum())>=.99 else "not_sharp")
            for g in buckets:
                counts[g] += 1
            cost = 0.
            for k in RULES:
                t = time.process_time()
                dest = strategy(active,cost if k=="matched" else budget[k],k)
                profile[k] += time.process_time()-t
                result = active.evaluate(dest)
                if k=="steer":
                    cost = result[0]
                    if result[1]<3*cost-1e-10:
                        raise ValueError("missed the lower improvement bound")
                    changed = active.change(dest,s.prob)
                    if abs(changed.sum()-s.prob.sum())>5.e-12:
                        raise ValueError("mass drift")
                budget[k] -= result[0]
                if budget[k]<-1.e-9:
                    raise ValueError("document cap breached")
                for g in buckets:
                    data[g][k] += result
        t = time.process_time()
        mem.visit(active, winner, active.p)
        profile["history"] += time.process_time()-t
    times = {name:1000.*v/len(record) for name,v in profile.items()}
    return dict(counts=counts,total=len(record),eligible=eligible,ms_per_decision=times,
                data={g:{k:v.tolist() for k,v in record.items()} for g,record in data.items()})


def summary(rows):
    by = defaultdict(list)
    for row in rows:
        by[row["model"]+'-'+row["id"][:2]+'-'+row["id"].split("-")[-1]].append(row)
    result = {}
    for name,group in by.items():
        stats = {"n":len(group),"decisions":sum(r["total"] for r in group),
                 "eligible":sum(r["eligible"] for r in group)}
        for scope in GROUPS:
            records = {k:np.array([r["data"][scope][k] for r in group]) for k in RULES}
            s,m = records["steer"][:,1],records["matched"][:,1]
            ratios = {k:dict(sum_cost=float(v[:,0].sum()),sum_gain=float(v[:,1].sum()),
                          median_gain=float(np.median(v[:,1])),
                          mean_cost=float(v[:,0].mean()),max_cost=float(v[:,0].max())) for k,v in records.items()}
            stats[scope] = dict(by_method=ratios,count=sum(r["counts"][scope] for r in group),
                relative=float(s.sum()/m.sum()-1.) if m.sum()>1.e-10 else None,
                mean_extra=float((s-m).mean()),win=int((s>m+1.e-9).sum()),loss=int((s<m-1.e-9).sum()))
        stats["ms"]={k:sum(r["ms_per_decision"].get(k,0.)*r["total"] for r in group)/stats["decisions"]
                     for k in (*RULES,"projection","history")}
        result[name]=stats
    return result


def run(stage,tok):
    project=Projection(tok)
    jobs={v['id']:v for v in read(S49/"questions.jsonl")}
    manifest=json.loads((S49/("audit_"+stage+".json")).read_text())
    folder=S49/"evidence"/stage
    for name,expected in manifest["files"].items():
        if digest((folder/name).read_bytes())!=expected:
            raise ValueError("source mismatch")
    rows=[]
    for stem in STAGES[stage]:
        for row in read(folder/(stem+".jsonl")):
            check_text(tok,row,jobs[row["id"]])
            with np.load(folder/row["file"],allow_pickle=False) as data:
                history=verify_rows(data,row)
            r=analyse(project,history)
            r.update(id=row["id"],model=row["model"])
            rows.append(r)
            print(row["file"],r["eligible"],[round(r["data"]["all"][k][1],4) for k in RULES],flush=True)
    stats=summary(rows)
    out={"stage":stage,"fields":["cost","gain","tangent"],"summary":stats,"records":rows}
    (HERE/(stage+".json")).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for group,record in stats.items():
        print(group,record['all']['by_method']['steer'],record['all']['relative'],record['repeated']['relative'])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=STAGES)
    cli.add_argument("tok",type=Path)
    opt=cli.parse_args()
    run(opt.stage,vocabulary(opt.tok))
