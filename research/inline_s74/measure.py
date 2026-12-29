"""Audit the recorded choice, counterfactual oracle and finite candidate ceiling."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from math import prod
from pathlib import Path
from statistics import mean

from research.phrase_s65.engine import Q,R
from .catalog import load,save,ORIGIN,sort_order

RULES = ("R","fill","AB","ABE","ABED","gate","both")
COMPARE = ("R","fill","AB","ABE")


def choose(candidates, method):
    if method=="R":
        return 0
    if method=="fill":
        return max(range(len(candidates)),key=lambda i:candidates[i]["ll"])
    criteria = "ABED" if method in {"gate","both"} else method
    assert criteria in {"AB","ABE","ABED"}
    # Adding rounded values as integers gives an unambiguous exact tie.
    best = min(range(len(candidates)),key=lambda i:
               sum(round(1e7*candidates[i][key]) for key in criteria))
    if method in {"gate","both"}:
        item = candidates[best]
        if (item["A"]>.50 or item["B"]>.24 or item["E"]>.50 or item["D"]>.60
                or (method=="both" and not (item["forward"] and item["backward"]))):
            return None
    return best


def freeze(table, scores):
    decisions = []
    for r,s in zip(table,scores,strict=True):
        assert [x["word"] for x in r["choices"]]==[x["word"] for x in s["choices"]]
        decisions.append({key:choose(s["choices"],key) for key in RULES})
    return decisions


def summary(table,scores,grades):
    choices = freeze(table,scores)
    idx = {i for i,r in enumerate(table) if r["review"]}
    assert len(idx)==42
    labels = {g["index"]:g["scores"] for g in grades}
    assert set(labels)==idx
    assert all(len(table[i]["choices"])==len(labels[i]) for i in labels)

    def label(i,method):
        k = choices[i][method]
        return labels[i][k] if k is not None else "---"

    def stats(subset,method):
        observed = [label(i,method) for i in subset if label(i,method)!="---"]
        return dict(total=len(subset), issued=len(observed), strict=observed.count("111"),
                    meaning=sum(g[0]=="1" for g in observed),
                    grammar=sum(g[1]=="1" for g in observed),
                    style=sum(g[2]=="1" for g in observed))

    multi = {i for i in idx if len(labels[i])>1}
    dom = {i for i in idx if any(c["forward"] and c["backward"] for c in scores[i]["choices"])}
    subsets = {"review":idx,"multi":multi,"has_both":dom}
    criteria = {name:{k:stats(positions,k) for k in RULES} for name,positions in subsets.items()}
    paired = {}
    for base in COMPARE:
        pair = Counter((label(i,"ABED")=="111",label(i,base)=="111") for i in idx)
        paired[base] = dict(win=pair[True,False],loss=pair[False,True],
                            both=pair[True,True],neither=pair[False,False])
    all_candidates = [c for s in scores for c in s["choices"]]
    inspected = [c for i in idx for c in scores[i]["choices"]]
    meta = {}
    for name,pool in (("all",all_candidates),("review",inspected)):
        meta[name] = dict(candidates=len(pool),
                          forward=sum(bool(c["forward"]) for c in pool),
                          backward=sum(bool(c["backward"]) for c in pool),
                          bilateral=sum(bool(c["forward"] and c["backward"]) for c in pool))
    d = load("new.json",ORIGIN)
    docs = []
    for record in d:
        modes = record["R"]["interventions"]
        wid = sorted((p for p in modes if p[3]=="word"),key=lambda p:sort_order(record["id"],p))
        group = [i for i,r in enumerate(table) if r["doc"]==record["id"]]
        for j,(i,p) in enumerate(zip(group,wid,strict=True)):
            row = table[i]
            assert ((row["sentence"],row["position"],row["original"],row["choices"][0]["word"])
                    == (p[0],p[1],p[4],p[5]))
            assert (i in idx) == (j<7)
        positions = [i for i in group if i in idx]
        fixed = len(modes)-len(group)
        observed = sum("111" in labels[i] for i in positions)
        avail = [labels[i].count("111") if i in idx else len(table[i]["choices"]) for i in group]
        oracle = fixed+sum(n>0 for n in avail)
        # Only gated positions count; count unreviewed as successful if issued.
        gate = fixed+sum(choices[i]["gate"] is not None and
                         (i not in idx or label(i,"gate")=="111") for i in group)
        docs.append(dict(doc=record["id"], words=record["words"], base=len(modes),
                         fixed=fixed, lexical=len(group), inspected=len(positions),
                         inspected_oracle=observed, oracle_upper=oracle,
                         meaning_oracle=sum(any(g[0]=="1" for g in labels[i]) for i in positions),
                         gate_upper=gate, binary_upper=2**oracle, gate_count=2**gate,
                         mixed_upper=(2**fixed)*prod(1+n for n in avail),
                         passed={key:stats(positions,key) for key in RULES}))
    def bounds(name):
        return {key:mean(min(1,d[name]*Q[key]/R) for d in docs) for key in ("one","bytes")}
    return dict(coverage=meta, choices=criteria, paired=paired, documents=docs,
                limits={key:bounds(key) for key in ("binary_upper","mixed_upper","gate_count")})


def export(path,table,scores,grades):
    choices = freeze(table,scores)
    labels = {g["index"]:g["scores"] for g in grades}
    with path.open("w",encoding="utf-8",newline="") as fp:
        out = csv.writer(fp,lineterminator="\n")
        out.writerow(["doc","sentence","token","original","candidate","grade","l","A","B","E",
                      "D","forward","backward",*RULES])
        for i,(r,s,selected) in enumerate(zip(table,scores,choices,strict=True)):
            for k,c in enumerate(s["choices"]):
                out.writerow([r["doc"],r["sentence"],r["position"],r["original"],c["word"],
                              labels[i][k] if i in labels else "",c["ll"],c["A"],c["B"],
                              c["E"],c["D"],len(c["forward"]),len(c["backward"]),
                              *(int(selected[m]==k) for m in RULES)])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    p.add_argument("--freeze",action="store_true")
    args = p.parse_args()
    table = load("catalog.json")
    scores = load("scores.json")
    if args.freeze:
        save(args.out,freeze(table,scores))
    else:
        grades = load("grades.json")
        assert freeze(table,scores)==load("decisions.json")
        res = summary(table,scores,grades)
        if args.out:
            save(args.out/"summary.json",res)
            export(args.out/"review.csv",table,scores,grades)
        else:
            assert res==load("summary.json")
        for key in ("coverage","paired","limits"):
            print(key,res[key])
        print("review",res["choices"]["review"])
        for d in res["documents"]:
            print({k:v for k,v in d.items() if k!="passed"})
