"""Recompute the aggregate table; never use grades for choosing a version."""
from __future__ import annotations

from collections import Counter
import json
from statistics import median

from .engine import PROFILES, SEEDS, M, RAW, R, read, shift
from .run import read as load


def group(items, grades):
    out = {}
    labels = {tuple(key):g["grade"] for g in grades for key in g["links"]}
    assert len(labels) == sum(len(g["links"]) for g in grades)
    used = set()
    for arm in ("auto","editor"):
        rows = [r for r in items if r["arm"]==arm]
        assert [x["id"] for x in rows] == list(range(1,7))
        ans = {}
        for profile in PROFILES:
            runs = [(r["id"],t) for r in rows for t in r["all"][profile]["trials"]]
            assert len(runs) == 6*len(SEEDS)
            hit = [(i,t) for i,t in runs if t["target"]]
            result = {"covered_shifts":sum(r["all"][profile]["shifts"] for r in rows),
                      "total_shifts":len(rows)*R, "attempts":len(runs),"hits":len(hit)}
            if profile in ("one","tenth","agreed"):
                result.update(available=sum(t["letters"] for _,t in runs), alphabet=len(runs)*M)
            if hit:
                for k in ("steps","edits","patches","sentences"):
                    values = [t[k] for _,t in hit]
                    result[k] = [min(values),median(values),max(values)]
            if profile in ("one","agreed"):
                codes, ix, seeds = Counter(), Counter(), Counter()
                for i,t in hit:
                    assert read(t["text"],shift(t["seed"]),profile)==(16,RAW)
                    key = (i,arm,profile,t["seed"])
                    used.add(key)
                    grade = labels[key]
                    codes[grade] += 1
                    if grade == "111":
                        ix[i] += 1
                        seeds[t["seed"]] += 1
                result.update(grade=codes, strict_by_id=[ix[i] for i in range(1,7)],
                              strict_by_seed=[seeds[s] for s in SEEDS])
                result["passes"] = (codes["111"]>=12 and len(ix)>=4
                                    and sum(codes[c] for c in codes if c[:2]!="11")==0
                                    and 10*codes["111"]>=9*len(hit))
            ans[profile] = result
        ans["one_per_sentence"] = sum(x["single"]["one"]["shifts"] for x in rows)
        ans["tight"] = sum(x["all"]["tight_successes"] for x in rows)
        ans["gain_pp"] = 100*(ans["one"]["covered_shifts"]-ans["one_per_sentence"])/(len(rows)*R)
        out[arm] = ans
    assert used==set(labels)
    return out


if __name__=="__main__":
    print(json.dumps(group(load("results.json"),load("grades.json")),indent=2))
