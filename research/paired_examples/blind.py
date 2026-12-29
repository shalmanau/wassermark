"""Blind S16-G packets: no factual template, message, p-value or label in a packet."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .workload import HERE, QUESTIONS, parameters, script, task, ARMS

READ_ARMS = ("plain","direct","local16","joined","joinedplain")
MODELS = ("ar","fast")
ORDER = [(m,c) for m in MODELS for c in READ_ARMS]
EXPECTED = "90d719a0b3d598a5998649e6dd27a389843c8aeedc36ab1e6630b39b3e33fe9b"


def permutation(i):
    return [ORDER[j] for j in np.random.default_rng(631807+i).permutation(len(ORDER))]


def load(root):
    assert sha256((HERE/"gpu_input.jsonl").read_bytes()).hexdigest()==EXPECTED
    run = json.loads((root/"run.json").read_bytes())
    assert run["experiment"]=="S16-G" and run["data"]==EXPECTED
    assert (run["limit"],run["temp"])==(224,.45)
    rows={}
    for model in MODELS:
        for line in (root/(model+".jsonl")).read_text().splitlines():
            r=json.loads(line)
            i,arm=r["source"],r["arm"]
            assert arm in ARMS and type(i) is int and i in range(len(QUESTIONS))
            assert r["model"]==model and 0<=len(r["ids"])==r["tokens"]<=224
            assert (r["tokens"]==224)==r["capped"]
            for k,v in task(i,arm).items():
                assert k in ("prompt","system") or r[k]==v
            assert (i,model,arm) not in rows
            rows[i,model,arm]=r
    if len(rows) != len(MODELS)*len(ARMS)*len(QUESTIONS):
        raise ValueError("Incomplete run")
    return rows,run


def text(rows,i,model,arm):
    if arm not in ("joined","joinedplain"):
        return rows[i,model,arm]["text"]
    lead=rows[i,model,"lead"]["text"]
    d,k,value,pair,control=parameters(i)
    return (lead+" "+script(d, pair if arm=="joined" else control)).strip()


def ratings(folder,ids):
    result={}
    for i in ids:
        path=folder/f"r{i+1:02}.txt"
        labels=path.read_text().split()
        if len(labels)!=10 or any(len(x)!=4 or set(x)-set("01") for x in labels):
            raise ValueError(f"{path} expected 10 groups of 4 binary grades")
        for (m,a),v in zip(permutation(i),labels,strict=True):
            result[i,m,a]=v
    return result


def pack(root,out):
    rows,run=load(root)
    out.mkdir(exist_ok=True,parents=True)
    for i,question in enumerate(QUESTIONS):
        lines=[question]
        for j,(m,a) in enumerate(permutation(i),1):
            lines.append(str(j)+" "+" ".join(text(rows,i,m,a).split()))
        (out/f"{i+1:02}.txt").write_text("\n".join(lines)+"\n")
    print(len(rows),len(QUESTIONS)*len(ORDER),run["elapsed_s"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--check",type=int,nargs="+")
    a=p.parse_args()
    if a.check:
        print(len(ratings(a.out,[i-1 for i in a.check])))
    else:
        pack(a.root,a.out)
