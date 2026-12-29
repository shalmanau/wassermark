"""Recount independently from the published S65-C ledger and emitted texts."""
from __future__ import annotations

from collections import Counter
import json
from statistics import median

from .engine import RAW, R, SEEDS, PROFILES, shift, read
from .c_run import KEYS
from .run import read as load


def grouped(runs, grades):
    labels = {tuple(key):g["grade"] for g in grades for key in g["links"]}
    assert len(labels)==sum(len(g["links"]) for g in grades)
    used = set()
    out = {}
    for arm in ("B0","C","T0","T"):
        rows = [r for r in runs if r["arm"]==arm]
        assert [x["id"] for x in rows]==list(range(1,7))
        def aggregate(key):
            totals = Counter()
            shifts = Counter()
            for item in rows:
                t = item["all"]
                if key:
                    t = t[key]
                    shifts.update(t["shifts"])
                else:
                    shifts.update({k:t[k]["shifts"] for k in PROFILES})
                    shifts["wide_other"] += t["rare_shifts"]
                for obs in t["observed"]:
                    totals.update({k:v for k,v in obs.items() if k!="seed"})
            return {"available":dict(totals),"p_pct":{k:100*n/(6*R) for k,n in shifts.items()}}
        x = out[arm] = {"limit":aggregate(None)}
        if arm in ("B0","C"):
            x["full"] = aggregate("complete")
        x["formal"] = [r["all"]["formal"] for r in rows]
        x["removed"] = dict(sum((Counter(r["all"]["discarded"]) for r in rows),Counter()))
        for profile in PROFILES:
            trials = [(r["id"],t) for r in rows for t in r["all"][profile]["trials"]]
            assert len(trials)==6*len(KEYS)
            good = [(i,t) for i,t in trials if t["target"]]
            measures = {"hits":len(good)}
            for k in ("steps","edits","patches","sentences"):
                if good:
                    values = [t[k] for _,t in good]
                    measures[k] = [min(values),median(values),max(values)]
            x[profile] = measures
            if arm not in ("T","C") or profile not in ("one","agreed"):
                continue
            grammar = []
            ix = Counter()
            for i,t in good:
                if arm=="T" and t["seed"]!=KEYS[0]:
                    continue
                assert read(t["text"],shift(t["seed"]),profile)==(16,RAW)
                lookup = i,arm,profile,t["seed"]
                used.add(lookup)
                grade = labels[lookup]
                grammar.append(grade)
                if grade=="111":
                    ix[i] += 1
            g = Counter(grammar)
            measures.update(grades=g,criteria=[sum(t[i]=="1" for t in grammar) for i in range(3)],
                            strict=[ix[i] for i in range(1,7)])
            if arm=="C":
                measures["passes"] = (g["111"]>=12 and len(ix)>=4 and all(t[:2]=="11" for t in grammar)
                                      and 10*g["111"]>=9*len(grammar))
            else:
                measures["passes"] = (g["111"]>=4 and g["111"]==len(grammar)
                                      and sum(t["all"][profile]["shifts"] for t in rows)>=4*R)
        if arm=="C":
            count = [r["all"]["early"] for r in rows]
            x["expected_attempts"] = sum(e["trials_sum"] for e in count)/(6*R)
            x["expected_given_success"] = sum(e["success_trials_sum"] for e in count)/sum(e["shifts"] for e in count)
    assert used==set(labels)
    return out


if __name__=="__main__":
    print(json.dumps(grouped(load("c_results.json"),load("c_grades.json")),indent=2))
