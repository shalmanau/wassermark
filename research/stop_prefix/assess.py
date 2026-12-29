"""Rejoin masked S45-B assessments only after completing all questions."""
import argparse
import json
from pathlib import Path
import re
from .blind import packets, HERE, write_once


def read_packets(root):
    ratings = {}
    for role, q, items in packets():
        a = (root / role / f"r{q:02}.txt").read_text().split()
        if len(a) != len(items) or not all(re.fullmatch(r"[01]{3}", grade) for grade in a):
            raise ValueError(f"{role} {q} expected {len(items)} triples")
        ratings[str(q)] = a
    assert sum(map(len,ratings.values())) == 40
    return ratings


def measures(grade, worst):
    strict = grade == "111"
    return dict(content=grade[0]=="1",language=grade[1]=="1",finish=grade[2]=="1",
                strict=strict,cert=worst<=.01,joint=strict and worst<=.01)


def summary(subset):
    out = dict(n=len(subset))
    for k in subset[0]["before"]:
        a = [r["before"][k] for r in subset]
        b = [r["after"][k] for r in subset]
        gain = [r["id"] for r,i,j in zip(subset,a,b,strict=True) if j and not i]
        loss = [r["id"] for r,i,j in zip(subset,a,b,strict=True) if i and not j]
        assert sum(a) + len(gain) == sum(b) + len(loss)
        out[k] = dict(before=sum(a),after=sum(b),gain=gain,loss=loss)
    return out


def evaluate(ratings):
    labels = {}
    for _,q,items in packets():
        for (_,uses),grade in zip(items,ratings[str(q)],strict=True):
            for m,stage in uses:
                assert (q,m,stage) not in labels
                labels[q,m,stage] = grade
    assert len(labels) == 48
    data = json.loads((HERE / "results.json").read_bytes())["rows"]
    rows = []
    for r in data:
        q,m = r["question"],r["model"]
        a,b = (labels[q,m,t] for t in ("before","after"))
        assert r["changed"] or a==b
        rows.append(dict(id=f"{m}-{q:02}",model=m,changed=r["changed"],grades=[a,b],
                         before=measures(a,r["before"]["worst"]),
                         after=measures(b,r["after"]["worst"])))
    groups = {}
    for model in ("ar","fast","both"):
        subset = [r for r in rows if model in ("both",r["model"])]
        groups[model] = summary(subset)
        groups[model+"_changed"] = summary([r for r in subset if r["changed"]])
    ok = not any(groups["both"][k]["loss"] for k in ("joint","strict"))
    return dict(groups=groups,gate=ok,rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect",type=Path)
    p.add_argument("--out",type=Path,default=HERE/"quality.json")
    args = p.parse_args()
    saved = HERE/"ratings.json"
    if args.collect:
        scores = read_packets(args.collect)
        write_once(saved, json.dumps(scores,indent=2)+"\n")
    else:
        results = evaluate(json.loads(saved.read_bytes()))
        write_once(args.out,json.dumps(results,indent=2)+"\n")
        for model in ("ar","fast","both","both_changed"):
            print(model,results["groups"][model])
        print("gate",results["gate"])
