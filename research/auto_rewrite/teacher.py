"""S24c. Join registered substitutions and teacher outputs without retraining."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path

import numpy as np

from .drafts import HERE,dump,load,fingerprint
from .internal import compact,material
from .evaluate import compare,blind,stats
from .mask_eval import identity
from .search import choices
from .teacher_pack import entries


def merge_scores(raw,inputs,*,letters):
    rows = {}
    if len(letters)!=2 or letters[0]==letters[1]:
        raise ValueError("invalid answer IDs")
    for item in raw:
        i,t = item["id"],item["reversed"]
        if type(t) is not bool or not 0<=i<len(inputs) or (i,t) in rows:
            raise ValueError("duplicate or invalid answer")
        expected = (item["A"]-item["B"])*(-1 if t else 1)
        if not math.isclose(item["margin"],expected,abs_tol=1e-6):
            raise ValueError("inconsistent decision margin")
        rows[i,t] = item
    result = []
    for i,req in enumerate(inputs):
        obs = [rows[i,t] for t in (False,True)]
        margins = [r["margin"] for r in obs]
        masses = [r["p_A"]+r["p_B"] for r in obs]
        mean = sum(margins)/2
        keep = mean>=1 and min(margins)>=-1 and min(masses)>=.5
        row = dict(id=i,margins=margins,mean=mean,ab=masses,
                   both_top=all(r["top"] in letters for r in obs),
                   agree=(margins[0]>=0)==(margins[1]>=0),keep=keep)
        if "control" in req:
            row.update(expected=req["control"],correct=keep==req["control"])
        result.append(row)
    return result


def analyzed(stem,folder):
    inp = HERE/f"teacher_{stem}.jsonl"
    jobs = material(inp)
    data = load(folder/"run.json")
    if (fingerprint(inp)!=data["digest"] or data["completed"]!=2*len(jobs)
            or data["n"]!=len(jobs)):
        raise ValueError("wrong or incomplete teacher run")
    raw = material(folder/"scores.jsonl")
    decisions = merge_scores(raw,jobs,letters=data["letters"])
    summary = dict(n=data["n"],tokens=data["tokens"],drift=data["drift"],
                   time=data["inference_s"],devices=data["devices"],
                   agree=sum(d["agree"] for d in decisions),
                   accept=sum(d["keep"] for d in decisions if "expected" not in d),
                   both_top=sum(d["both_top"] for d in decisions),
                   minimum_ab_mass=min(min(d["ab"]) for d in decisions),
                   median_ab_mass=float(np.median([d["ab"] for d in decisions])),
                   controls=sum(d.get("correct",False) for d in decisions))
    return jobs,decisions,summary


def audit(jobs,decisions,grades):
    report = []
    for name in ("raw","NLI","teacher","joint"):
        chosen = []
        for g in grades:
            k = g["teacher"]
            nli,t = g["keep"],decisions[k]["keep"]
            yes = {"raw":True,"NLI":nli,"teacher":t,"joint":t and nli}[name]
            if yes:
                chosen.append({**g,"doc":jobs[k]["doc"]})
        good = [g for g in chosen if g["same"] and g["natural"]]
        counts = {}
        for j in range(6):
            rows = [g for g in chosen if g["doc"]%6==j]
            counts[j] = [sum(g["same"] and g["natural"] for g in rows),len(rows)]
        report.append(dict(filter=name,n=len(chosen),same=sum(g["same"] for g in chosen),
                           natural=sum(g["natural"] for g in chosen),both=len(good),
                           distinct=len({g["doc"] for g in chosen}),counts=counts))
    return report


def authorize(source,jobs,decisions):
    docs = deepcopy(source)
    singles = entries(docs)
    if singles!=jobs[:len(singles)] or not all("control" in r for r in jobs[len(singles):]):
        raise ValueError("different available singles")
    by_id = {(r["doc"],r["slot"],r["idx"]):decisions[r["id"]] for r in singles}
    summary = {"one":0,"two":0}
    for doc in docs:
        for i,s in enumerate(doc["slots"]):
            yes = {}
            for opt in s["eligible"]:
                changes = opt["edits"]
                if len(changes)!=1:
                    continue
                verdict = by_id[doc["id"],i,opt["sample"]]
                if opt["keep"] and verdict["keep"]:
                    yes[identity(changes[0])] = verdict["mean"]
            for opt in s["eligible"]:
                labs = [identity(p) for p in opt["edits"]]
                opt["keep"] = opt["keep"] and all(z in yes for z in labs)
                if opt["keep"]:
                    risk = sum(float(np.logaddexp(0.,-yes[z])) for z in labs)
                    opt["penalty"] = math.ceil(40*risk)
                    summary["one" if len(labs)==1 else "two"] += 1
    return docs,summary


def weighted(doc,mode):
    result = []
    for base,s in zip(choices(doc,mode),doc["slots"],strict=True):
        extra = [0]+[v["penalty"] for v in s["eligible"] if v["keep"]]
        result.append(tuple(replace(a,cost=a.cost+c) for a,c in zip(base,extra,strict=True)))
    return tuple(result)


def gate(table,summary,balanced):
    q = table[-1]
    core = {r["b"]:r["pass_count"] for r in balanced if r["model"]=="all" and r["alpha"]==.001}
    return dict(control=summary["controls"]>=12,labels=q["n"]>=12,
                precision=5*q["both"]>=4*q["n"],presence=core[0]>=6,payload=core[8]>=1)


def run(folder,blind_folder):
    stem = "internal"
    jobs,decisions,summary = analyzed(stem,folder)
    docs,counts = authorize(material(HERE/"masked.jsonl"),jobs,decisions)
    table = audit(jobs,decisions,load(HERE/"word_reviews.json"))
    print(summary,counts,table,flush=True)
    compact(HERE/"teacher_scores.jsonl",material(folder/"scores.jsonl"))
    dump(HERE/"teacher_run.json",load(folder/"run.json"))
    records,targets = compare(docs,methods=("S24",),chooser=weighted)
    summary_main = stats(records,methods=("S24",))
    compact(HERE/"teacher_results.jsonl",records)
    alternate,_ = compare(docs,methods=("S24",))
    summary_base = stats(alternate,methods=("S24",))
    compact(HERE/"teacher_base.jsonl",alternate)
    checks = gate(table,summary,summary_main)
    result = dict(eligibility=summary,counts=counts,audit=table,
                  checks=checks,passed=all(checks.values()),
                  weighted=summary_main,base=summary_base)
    dump(HERE/"teacher_report.json",result)
    blind(docs,targets,blind_folder)
    print(checks,[(r["b"],r["pass_count"]) for r in summary_main
                 if r["model"]=="all" and r["alpha"]==.001])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("blind_folder",type=Path)
    run(**vars(p.parse_args()))
