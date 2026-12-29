"""S24d. Use only internal lower-third thresholds, learned before any external use."""
from __future__ import annotations

import argparse
from copy import deepcopy
import math
from pathlib import Path

from .drafts import HERE,dump,load
from .internal import compact,material
from .mask_eval import identity
from .teacher import weighted,audit
from .teacher_pack import entries
from .evaluate import compare,stats,blind


def pair_id(r):
    return r["doc"],r["slot"],r["idx"]


def measures(scores):
    by_row = {}
    for lang in ("de","ru"):
        for item in scores[lang]["items"]:
            i = pair_id(item)
            v = by_row.setdefault(i,{})
            if lang in v:
                raise ValueError("duplicate translated position")
            v[lang] = item["risk"]
            v["zero"] = v.get("zero",False) or item["zero"]
            v["changed"] = v.get("changed",0)+item["disagree"]
            v["bound"] = v.get("bound",0)+item["lower"]
    for row in by_row.values():
        row["sum"] = row["de"]+row["ru"]
        if not math.isfinite(row["sum"]):
            raise ValueError("invalid translation likelihood")
    return by_row


def thresholds(v):
    if len(v)!=1041:
        raise ValueError("internal pivot cohort differs from registration")
    return {f:sorted(row[f] for row in v.values())[346] for f in ("de","ru","sum","bound")}


def allow(row,what,limits):
    if not row or row["zero"]:
        return False
    if what=="same":
        return row["changed"]==0
    return row[what]<=limits[what]


def apply(docs,features,limits):
    result = deepcopy(docs)
    counts = [0,0]
    seen = set()
    for doc in result:
        for i,s in enumerate(doc["slots"]):
            risk = {}
            for v in s["eligible"]:
                changes = v["edits"]
                if len(changes)!=1 or not v["keep"]:
                    continue
                key = (doc["id"],i,v["sample"])
                row = features[key]
                seen.add(key)
                if allow(row,"sum",limits):
                    risk[identity(changes[0])] = row["sum"]
            for v in s["eligible"]:
                edits = [identity(a) for a in v["edits"]]
                if v["keep"] and all(e in risk for e in edits):
                    v["penalty"] = math.ceil(20*sum(risk[e] for e in edits)/max(limits["sum"],1e-8))
                    counts[len(edits)-1] += 1
                else:
                    v["keep"] = False
    if seen!=set(features):
        raise ValueError("inconsistent score set")
    return result,counts


def run(folder):
    scores = load(HERE/"pivot_scores.json")
    if scores["cpu"]>900:
        raise TimeoutError("registered CPU allowance exhausted")
    source = material(HERE/"masked.jsonl")
    features = measures(scores)
    limits = thresholds(features)
    jobs = entries(source)
    grades = load(HERE/"word_reviews.json")
    reviews = {}
    for method in ("same","de","ru","sum","bound"):
        decisions = [dict(keep=allow(features.get(pair_id(row)),method,limits)) for row in jobs]
        reviews[method] = audit(jobs,decisions,grades)[-1]
    core = reviews["sum"]
    quality = core["n"]>=12 and 5*core["both"]>=4*core["n"]
    docs,counts = apply(source,features,limits)
    print("review",reviews,"kept",counts,flush=True)
    records,targets = compare(docs,methods=("S24",),chooser=weighted,
                              bits=None if quality else (0,8),alphas=(.001,))
    compact(HERE/"pivot_results.jsonl",records)
    summary = stats(records,methods=("S24",))
    accepted = {r["b"]:r["pass_count"] for r in summary if r["model"]=="all"}
    passed = quality and accepted[0]>=6 and accepted[8]>=1
    if passed:
        blind(docs,targets,folder)
    dump(HERE/"pivot_report.json",dict(limits=limits,counts=counts,quality=quality,
                                        reviews=reviews,summary=summary,passed=passed))
    print("gate",accepted,passed,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    run(**vars(p.parse_args()))
