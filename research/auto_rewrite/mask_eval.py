"""S24b. Score each edit alone, then recheck jointly admissible pairs."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from .drafts import HERE,load,dump
from .internal import compact,material
from .judge import Judge,lexical
from .masked import availability_table
from .evaluate import compare,blind,stats


def identity(p):
    return p["loc"],p["replacement"]


def stage_filter(docs,judge,k):
    total = []
    for doc in docs:
        for slot in doc["slots"]:
            if k==1:
                slot["eligible"] = []
            valid = {identity(e["edits"][0]) for e in slot["eligible"] if e["keep"]}
            for j,item in enumerate(slot["choices"]):
                if len(item["edits"])!=k:
                    continue
                if k==2 and not all(identity(p) in valid for p in item["edits"]):
                    continue
                opt,reason = lexical(slot,dict(complete=True,text=item["body"]))
                if reason:
                    continue
                new = dict(sample=j,edits=item["edits"],**opt)
                x = slot["body"]+slot["terminator"]
                y = item["body"]+slot["terminator"]
                assert new["edit"]==k and new["body"]==item["body"]
                total.append((x,y,new))
                slot["eligible"].append(new)
    for i in range(0,len(total),8):
        batch = total[i:i+8]
        data = [z for x,y,_ in batch for z in ((x,y),(y,x))]
        arr = judge.scores(data).reshape(len(batch),2,3)
        for (_,_,opt),row in zip(batch,arr,strict=True):
            ent = float(np.min(row[:,1]))
            contra = float(np.max(row[:,0]))
            opt.update(entail=ent,contra=contra,keep=ent>=.95 and contra<=.02)
        if i%128==0:
            print("NLI",k,i,len(total),round(time.process_time(),2),flush=True)
    return dict(pairs=len(total),passed=sum(item[-1]["keep"] for item in total))


def judge_grid(docs,model):
    start,cpu = time.monotonic(),time.process_time()
    judge = Judge(model)
    phases = [stage_filter(docs,judge,k) for k in (1,2)]
    for doc in docs:
        for slot in doc["slots"]:
            slot.pop("choices")
    return dict(cpu=time.process_time()-cpu,wall=time.monotonic()-start,phases=phases)


def check(folder,model):
    before = load(folder/"mask-counts.json")
    if before["above"]<2:
        raise ValueError("first gate failed")
    docs = material(folder/"mask.jsonl")
    info = judge_grid(docs,model)
    print(info,flush=True)
    compact(HERE/"masked.jsonl",docs)
    after = availability_table(docs,field="eligible")
    dump(HERE/"masked_counts.json",dict(before=before,nli=info,after=after))


def evaluate(folder):
    docs = material(HERE/"masked.jsonl")
    rows,targets = compare(docs,methods=("S24",))
    compact(HERE/"masked_results.jsonl",rows)
    summary = stats(rows,methods=("S24",))
    dump(HERE/"masked_report.json",summary)
    blind(docs,targets,folder/"mask-audit")
    for r in summary:
        if r["model"]=="all" and r["alpha"]==.001:
            print(r["method"],r["b"],r["pass_count"],r.get("mean_ms"),r.get("lower"),
                  r.get("upper"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--model",type=Path)
    args = p.parse_args()
    if args.model is not None:
        check(args.folder,args.model)
    else:
        evaluate(args.folder)
