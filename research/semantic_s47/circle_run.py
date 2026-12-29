"""Finite choices of authorized drafts. No token watermark, prompts, or private keys."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from time import process_time

import numpy as np

from .circle import (length, phases, addresses, Sweep, edited_lower_bound, merge_scores,
                     PERIOD, TAU)
from .circle_null import ALPHAS
from .focus_vectors import from_wmt

HERE = Path(__file__).resolve().parent
SEEDS = (2027,2039,2053)
TRIALS = 4096
EDITS = {0: (4,"about","roughly"), 1: (4,"lower","smaller"),
         12: (3,"about","roughly"), 13: (1,"sunny","bright")}


def cuts(source=HERE/"circle_null.json"):
    data = json.loads(source.read_text())
    return {int(n): np.asarray([row[str(a)]["radius"] for a in ALPHAS])
            for n,row in data["thresholds"].items()}


def original_questions(path=HERE/"edit_mt.json"):
    data = json.loads(path.read_text())
    out = defaultdict(list)
    for r in data["pairs"]:
        a = r["a"]
        b = r["b"] if r["grade"]=="111" else a
        if r["segment"]!=len(out[r["id"]]):
            raise ValueError("Source order mismatch")
        out[r["id"]].append([[t, data["translations"][t]] for t in (a,b)])
    return {id:np.asarray(out[id]) for id in sorted(out)}


def word_change(texts, spec):
    pos, word, new = spec
    changed = []
    for phrase in texts[pos,:,0]:
        edited, n = re.subn(r"\b"+word+r"\b",new,phrase,flags=re.I)
        if n!=1:
            raise ValueError("The fixed modification must be unique in both versions")
        changed.append(length(edited))
    return pos, np.array(changed)


def metrics(phi, shifts, pick, thresholds, sizes=None, edit=None):
    n = shifts.shape[1]
    where = (np.arange(n),pick)
    v = np.exp(1j*(phi[where]-shifts[:,:,None]))
    resultant = v.sum(axis=1)
    radius = np.abs(resultant)
    c = thresholds[n]
    en = radius[:,0,None] >= c
    de = radius[:,1,None] >= c
    out = dict(en=en.mean(axis=0), de=de.mean(axis=0), both=(en&de).mean(axis=0))
    if sizes is not None:
        out["certified"] = (edited_lower_bound(v[:,:,0])[:,None] >= c).mean(axis=0)
        if edit is not None:
            pos, changed = edit
            replaced = resultant[:,0]-v[:,pos,0]+np.exp(1j*(phases(changed[pick[:,pos]])-shifts[:,pos]))
            new = abs(replaced)[:,None]>=c
            out["sub"] = new.mean(axis=0)
            out["clean_and_sub"] = (en & new).mean(axis=0)
        for tag, nearest in (("merge",True),("sequential",False)):
            merged = merge_scores(sizes[where][:,:,0],shifts,nearest=nearest)
            accepted = merged[:,:,None]>=thresholds[n-1]
            out[tag+"_avg"] = accepted.mean(axis=(0,1))
            out[tag+"_all"] = accepted.all(axis=1).mean(axis=0)
            out[tag+"_joint"] = (en[:,None,:]&accepted).mean(axis=(0,1))
            out[tag+"_joint_all"] = (en & accepted.all(axis=1)).mean(axis=0)
    return {k:v.tolist() for k,v in out.items()}


def assess(texts, group, id, n, thresholds, edit=None):
    txt = np.asarray(texts[:n])
    sizes = np.vectorize(length,otypes=[int])(txt)
    wc = np.vectorize(lambda s:length(s,True),otypes=[int])(txt)
    if np.min(sizes)<1 or np.min(wc)<1:
        return dict(group=group,id=id,n=n,refusal="letterless segment")
    phi = phases(sizes)
    scenarios = dict(circle=phi,half=phases(sizes,PERIOD/2),wide=phases(sizes,PERIOD*1.5),
                     words=phases(wc))
    for k in (2,3):
        scenarios[f"synthetic{k}"] = phi[:,:1,:]+TAU*np.arange(k)[None,:,None]/k
    plans = {label:Sweep(x[:,:,0]) for label,x in scenarios.items()}
    stats = defaultdict(list)
    substitution = None if edit is None else word_change(txt,edit)
    for seed in SEEDS:
        rng = np.random.default_rng([47003,group,id,n,seed])
        shifts = addresses(rng,TRIALS,n)
        for label,x in scenarios.items():
            pick = plans[label].best(shifts)
            if np.min(plans[label].evaluate(shifts,pick)) < plans[label].floor-1e-8:
                raise ArithmeticError("Radius below the guaranteed minimum")
            primary = label=="circle"
            stats[label].append(metrics(x,shifts,pick,thresholds,
                                        sizes if primary else None, substitution if primary else None))
        stats["fixed"].append(metrics(phi,shifts,plans["circle"].choose_fixed(shifts),thresholds))
        stats["neutral"].append(metrics(phi,shifts,rng.integers(0,sizes.shape[1],size=shifts.shape),thresholds))
    spans = sizes[:,:,0].max(axis=1)/sizes[:,:,0].min(axis=1)
    mt = phi[:,:,1]-phi[:,:,0]
    return dict(group=group,id=id,n=n,refusal=None,avg_ratio=float(np.mean(spans)),
                median_ratio=float(np.median(spans)),nonuniform=int(np.sum(spans>1.)),
                mt_concentration=float(np.abs(np.exp(1j*mt).mean())),
                floors={k:float(p.floor) for k,p in plans.items()},series=dict(stats))


def aggregate(rows):
    succeeded = [r for r in rows if not r["refusal"]]
    total = len(rows)
    if not succeeded:
        return dict(n=total,readable=0)
    base = succeeded[0]
    answer = {}
    for method,s in base["series"].items():
        answer[method] = {}
        for score in s[0]:
            observations = [trial[score] for r in succeeded for trial in r["series"][method]]
            answer[method][score] = (np.sum(observations,axis=0)/(len(SEEDS)*total)).tolist()
    return dict(n=total,readable=len(succeeded),mean=answer)


def run(wmt_cache):
    thresholds = cuts()
    questions = original_questions()
    wmt = from_wmt(wmt_cache)
    rows = []
    for id,doc in questions.items():
        for n in (6,len(doc)):
            rows.append(assess(doc,0,id,n,thresholds,EDITS[id]))
    for id,doc in enumerate(wmt):
        for n in (6,9,12):
            rows.append(assess(doc,1,id,n,thresholds))
    summary = {}
    for name,g,n in (("edits6",0,6),("edits",0,0),("wmt6",1,6),("wmt9",1,9),("wmt12",1,12)):
        chosen = [r for r in rows if r["group"]==g and (r["n"]==n if n else r["n"]>6)]
        summary[name] = aggregate(chosen)
        if name=="edits":
            for ss in ("ar","fast"):
                summary[ss] = aggregate([r for r in chosen if (r["id"]<12)==(ss=="ar")])
    for name,s in summary.items():
        print(name,"readable",s["readable"],{k:round(100*t["both"][0],3) for k,t in s["mean"].items()})
    return dict(seeds=SEEDS,trials_per_seed=TRIALS,period=PERIOD,alphas=ALPHAS,summary=summary,
                trials=rows,edit_sha256=hashlib.sha256((HERE/"edit_mt.json").read_bytes()).hexdigest())


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wmt",type=Path)
    cli.add_argument("--out",type=Path,default=HERE/"circle_scores.json")
    args = cli.parse_args()
    t = process_time()
    table = run(args.wmt)
    args.out.write_text(json.dumps(table,ensure_ascii=False,separators=(",",":"))+"\n")
    print("CPU",round(process_time()-t,3))
