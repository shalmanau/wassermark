"""Audit the recorded comparisons without model weights or unpublished text."""
from __future__ import annotations

from collections import Counter
import csv
import json
from statistics import mean

from research.phrase_s65.engine import R, RAW, shift, read
from research.prose_model.syntax import distance
from wassermark.wordcode import words

from .review import cases
from .run import HERE, MODES, PROFILES, KEYS


def load(name):
    return json.loads((HERE/name).read_text())


def report():
    results = load("new.json")
    original = {d["id"]:d["text"] for d in load("source.json")}
    grades = load("grades.json")
    ratings = {}
    for item in grades:
        for i,k in item["links"]:
            if (i,k) in ratings:
                raise ValueError("two grades for one case")
            ratings[i,k]=item["grade"]
    scheduled = {(x["id"],k) for x in results for k,v in cases(x) if v!=original[x["id"]]}
    assert set(ratings)==scheduled
    print("trials",len(ratings),"unique",len(grades))
    total = sum(d["words"] for d in results)
    print("words",total,[d["words"] for d in results])
    print("parsed",sum(p["parsed"] for d in results for p in d["initial"]),
          "of",sum(len(d["initial"]) for d in results))
    for label in ("raw","licensed"):
        print(label,[sum(p[label]["intervals"] for p in d["initial"]) for d in results],
              [sum(p[label]["disjoint"] for p in d["initial"]) for d in results])
    for mode in MODES:
        baseline = [d[mode] for d in results]
        grades_by_doc = [ratings.get((d["id"],mode),"---") for d in results]
        density = sum(row["slots"] for row in baseline)
        quality = sum(row["slots"] for row,g in zip(baseline,grades_by_doc,strict=True) if g=="111")
        print(mode,"slots",[row["slots"] for row in baseline],"grades",grades_by_doc)
        print("  density",round(100*density/total,3),"joint",round(100*quality/total,3))
        print("  singles",[sum(p["singles"]["intervals"] for p in row["sentences"]) for row in baseline],
              [sum(p["singles"]["disjoint"] for p in row["sentences"]) for row in baseline])
        print("  uncapped_budget",[sum(p["independent"] for p in row["sentences"]) for row in baseline])
        print("  families",dict(Counter(p[3] for row in baseline for p in row["interventions"])))
        print("  eligible subsets",sum(sum(p["passing_subsets"].values()) for row in baseline
                                        for p in row["sentences"]))
        print("  lost multi",dict(sum((Counter(p["rejected_subsets"]) for row in baseline
                                       for p in row["sentences"]),Counter())))
    for mode in (*MODES,"M5","T","family-one","family-agreed"):
        evaluated = [c for (i,k),c in ratings.items() if k==mode]
        print(mode,len(evaluated)," ".join(str(sum(int(c[j]) for c in evaluated)) for j in range(3)),
              evaluated.count("111"))
    for mode in (*MODES,"T","family"):
        channels = [d[mode]["channel"] for d in results]
        print(mode,"paths",[c["formal"] for c in channels])
        for p in PROFILES:
            values = [c[p] for c in channels]
            hits = [sum(t["target"] for t in v["trials"]) for v in values]
            print(" ",p,round(100*mean(v["mass"] for v in values)/R,5),hits)
            for record,out in zip(results,values,strict=True):
                assert [v["seed"] for v in out["trials"]]==list(KEYS)
                for t in out["trials"]:
                    if t.get("text"):
                        text = t["text"]
                        assert read(text,shift(t["seed"]),p)==(16,RAW)
                        assert distance(words(original[record["id"]]),words(text))<=t["edits"]
    for mode in ("M5","M6"):
        print(mode,[(x[mode]["lower"],x[mode]["upper"],x[mode]["unpriced"]) for x in results])
    with (HERE/"ledger.csv").open("w",newline="") as out:
        f=csv.writer(out,lineterminator="\n")
        f.writerow(["source","mode","n","slots","formal","edits","grade","profile","seed",
                    "target","shifts","modulus","technical_grade"])
        for d in results:
            i,n = d["id"],d["words"]
            assert n==len(words(original[i]))
            for mode in (*MODES,"T","family","M5","M6"):
                row = d[mode]
                common = [i,mode,n,row.get("slots",""),row.get("channel",{}).get("formal",""),
                          row.get("stress_changes",""),ratings.get((i,mode),"")]
                if "channel" not in row:
                    f.writerow(common+[""]*6)
                    continue
                for p in PROFILES:
                    channel = row["channel"][p]
                    for t in channel["trials"]:
                        grade = ""
                        if mode=="family" and t["seed"]==KEYS[0]:
                            grade = ratings.get((i,"family-"+p),"")
                        f.writerow(common+[p,t["seed"],int(t["target"]),channel["mass"],R,grade])


if __name__=="__main__":
    report()
