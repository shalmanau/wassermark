"""Reproduce the S38 tables from compact, text-free per-answer records."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import itertools
import json
from pathlib import Path
import statistics

from research.payload_boundary.reader import MODES, ALPHAS, known
from research.payload_boundary.negative import HERE
from wassermark.prose_payload import select
from wassermark.walsh_clock import Decoding, WEIGHTS

WIDTHS = ("8","16")
FORCED = tuple("forced_"+str(i) for i in (10,30,50,70,90))
EDITS = ("clean","natural","forced")


def decode(a):
    guess, p, tied, units = a
    return Decoding(guess,p,tied,units,units)


def attempts(row, view, method):
    v = row["obs"][view]
    a,b = v[1+MODES.index(method)]
    return {0:decode(v[0]), 8:decode(a), 16:decode(b)}


def label(row, view, m, level):
    if view not in row["obs"]:
        return "missing"
    z = select(attempts(row,view,m),alpha=level)
    r = row["info"]
    if not z.detected:
        return "abstain"
    if r["arm"]=="plain":
        return "false"
    if (str(z.bits) if z.bits else "presence") != r["arm"]:
        return "wrong_width"
    return "right" if r["truth"]==z.value else "wrong_number"


def views_of(view):
    return FORCED if view=="forced" else (view,)


def counts(rows, m, level, view):
    c = Counter()
    for row in rows:
        accepted = label(row,"clean",m,level)=="right"
        views = views_of(view)
        every = True
        c["answers"] += 1
        for v in views:
            verdict = label(row,v,m,level)
            r = row["info"]
            c["n"] += 1
            c[verdict] += 1
            c["already"] += int(accepted)
            every &= verdict=="right"
            if verdict=="right":
                c["preserved"] += int(accepted)
                c["strict_right"] += int(bool(r["strict"]))
            if r["arm"] in WIDTHS and v in row["obs"]:
                b = int(r["arm"])
                d = attempts(row,v,m)[b]
                raw = d.tied==1 and d.units and d.guess==r["truth"]
                passed = known(d)<=level
                c["raw_right"] += int(raw)
                c["known_right"] += int(raw and passed)
                c["known_wrong"] += int(not raw and passed)
                c["known_lost"] += int(raw and passed and verdict!="right")
                c["ties"] += int(d.tied!=1)
        c["every"] += int(every)
        c["every_and_original"] += int(accepted and every)
    return c


def blocks(rows, m, level, view):
    deltas = Counter()
    c = Counter()
    per_model = Counter()
    for row in rows:
        q = row["info"]["question"]
        family = "gfusion" if row["info"]["group"].startswith("D4d") else "qwen"
        old = label(row,view,"A",level)
        new = label(row,view,m,level)
        d = int(new=="right")-int(old=="right")
        deltas[q] += d
        per_model[family] += d
        c["gains"] += int(d==1)
        c["losses"] += int(d==-1)
        c["new_wrong"] += int(new.startswith("wrong") and not old.startswith("wrong"))
    ds = [deltas[i] for i in sorted(deltas)]
    totals = [sum(x*t for x,t in zip(signs,ds,strict=True))
              for signs in itertools.product((-1,1), repeat=len(ds))]
    p = sum(t>=sum(ds) for t in totals)/len(totals)
    gate = sum(ds)>=4 and not c["new_wrong"] and min(per_model.values())>=0
    return dict(blocks=ds,by_family=per_model,p=p,p2=min(1.,p*2),gate=gate,**c)


def signal(rows):
    a = [r["info"]["signal"] for r in rows if r["info"]["signal"] is not None]
    h = sum(z["heads"] for z in a)
    n = sum(z["total"] for z in a)
    u = sum(z["sum_head"] for z in a)
    t = sum(z["sum_all"] for z in a)
    base = float(WEIGHTS.mean())
    spread = float(WEIGHTS.std())
    def std(z, w):
        all_n, h_n = z["total"],z["heads"]
        return ((z["sum_head"]+w*(z["sum_all"]-z["sum_head"])-
                 base*(h_n+w*(all_n-h_n))) / (spread*(h_n+w*w*(all_n-h_n))**.5))
    return dict(n=len(a),heads=h,total=n,head_excess=u/h-base,
                inner_excess=(t-u)/(n-h)-base,criterion=(u/h-base)/(1+(n/h)**.5),
                mean_z={method:statistics.mean(std(z,w) for z in a) for method,w in
                        (("A",1.),("H",0.),("D",.5))})


def calibration(rows, neg):
    out = {}
    for alpha in ALPHAS:
        cuts = {(z["key"],z["method"]):z["strict_cut"] for z in neg["observations"]
                if z["alpha"]==alpha}
        results = out[str(alpha)] = {}
        for j,m in enumerate(MODES):
            results[m] = {}
            for name in ("clean","natural"):
                c = Counter()
                for r in rows:
                    c["n"] += 1
                    if name not in r["known160"]:
                        c["missing"] += 1
                        continue
                    d = decode(r["known160"][name][j])
                    cut = cuts[r["info"]["seed"],m]
                    verdict = "right" if d.guess==r["info"]["truth"] else "wrong"
                    if known(d)<=alpha:
                        c["raw_"+verdict] += 1
                        if known(d)<cut:
                            c["guard_"+verdict] += 1
                results[m][name] = c
    return out


def group(rows):
    info = dict(n=len(rows),strict=sum(bool(r["info"]["strict"]) for r in rows),
                median_words=statistics.median(r["info"]["wc"] for r in rows))
    for alpha in ALPHAS:
        info[str(alpha)] = {m:{name:counts(rows,m,alpha,name) for name in EDITS
                              if name!="natural" or any(name in r["obs"] for r in rows)}
                            for m in MODES}
    return info


def summarize(rows, neg):
    if (len(rows)!=288 or len({(r["info"]["group"],r["info"]["arm"],r["info"]["question"])
                                for r in rows}) != len(rows)):
        raise ValueError("unexpected archive size or duplicate ID")
    stats = {}
    for lang in ("ru","en"):
        subset = [r for r in rows if r["info"]["ru"]==(lang=="ru")]
        payload = [r for r in subset if r["info"]["arm"] in WIDTHS]
        checks = {}
        series = {}
        for who in sorted({r["info"]["group"] for r in subset}):
            scope = [r for r in subset if r["info"]["group"]==who]
            series[who] = {arm:group([r for r in scope if r["info"]["arm"]==arm])
                           for arm in sorted({r["info"]["arm"] for r in scope})}
        if lang=="ru":
            if len(payload)!=36:
                raise ValueError("primary set must have 36 messages")
            for m in ("H","D"):
                tests = {view:blocks(payload,m,.01,view) for view in ("clean","natural")}
                checks[m] = dict(tests=tests,advance=all(v["gate"] for v in tests.values()))
            checks["known8_160"] = calibration([r for r in payload if r["info"]["arm"]=="8"],neg)
        stats[lang] = dict(payload=group(payload),plain=group(
            [r for r in subset if r["info"]["arm"]=="plain"]),presence=group(
            [r for r in subset if r["info"]["arm"]=="presence"]),checks=checks,
            signal=signal(payload),by_series=series)
    return stats


def crosscheck(stats):
    old_r4 = json.loads((HERE.parent/"ordinary_prose/evaluation.json").read_bytes())
    for record in old_r4["groups"]:
        lang, model = ("ru","R4-Qwen") if record["model"]=="ar4" else ("en","R4-Fast")
        new = stats[lang]["by_series"][model][record["arm"]]
        for alpha in ALPHAS:
            old = record["tests"]["S5/"+str(alpha)]
            for name, result in new[str(alpha)]["A"].items():
                for k in ("n","right","false","strict_right"):
                    if old[name].get(k,0) != result[k]:
                        raise ValueError(f"baseline R4 {model} {name} {k} mismatch")
    old_d = json.loads((HERE.parent/"gfusion/cross_result.json").read_bytes())
    for profile, arms in old_d["groups"].items():
        for arm, record in arms.items():
            new = stats["ru"]["by_series"]["D4d-"+profile][arm]
            for alpha in ALPHAS:
                old = record["levels"][str(alpha)]
                for name, result in new[str(alpha)]["A"].items():
                    prior = old["editor" if name=="natural" else name]
                    for lhs,rhs in (("n","n"),("correct","right"),("false","false"),
                                    ("strict_correct","strict_right")):
                        if prior.get(lhs,0) != result[rhs]:
                            raise ValueError(f"baseline D4d {profile} {arm} {name} {lhs} mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","negatives","output"):
        parser.add_argument(name, type=Path)
    opt = parser.parse_args()
    rows = json.loads(gzip.decompress(opt.archive.read_bytes()))
    stats = summarize(rows, json.loads(opt.negatives.read_bytes()))
    crosscheck(stats)
    opt.output.write_text(json.dumps(stats,indent=2)+"\n")
    for lang, data in stats.items():
        p = data["payload"]["0.01"]
        print(lang, "right at 1%", {m:{v:c["right"] for v,c in group.items()}
                                    for m,group in p.items()})
    print("S38 baseline reconciled")


if __name__=="__main__":
    main()
