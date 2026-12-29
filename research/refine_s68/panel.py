"""Summarize S68-B from CPU counts. Keep all keys, including inflated alarms."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import binomtest

from research.transfer_s66.analyze import compare, summary as aggregate
from .edits import RULE_NAMES
from .graphs import HERE, save
from .public import ALPHAS, FRESH, KEYS, REFERENCE, levels, validate
from .replay import summary


def collect(folder, panel):
    data = {}
    for lang in ("ru", "en"):
        runs = json.loads((folder/f"{panel}_{lang}.json").read_bytes())
        expected = list({"keys":KEYS[lang], "reference":REFERENCE, "fresh":FRESH}[panel])
        if runs["meta"]["keys"] != expected or runs["meta"]["lang"] != lang:
            raise ValueError("wrong planned keys")
        validate(runs,lang,expected)
        data[lang] = runs
    return data


def csv_rows(data, destination):
    with open(destination,"w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow("lang key source n rule alpha threshold raw rank".split())
        for lang,d in data.items():
            runs = d["scores"]
            for name,table in sorted(runs.items()):
                if name.startswith("fit_"):
                    continue
                n = d["cost"][name]["n"]
                for key in d["meta"]["keys"]:
                    for mode in RULE_NAMES:
                        cuts = levels(runs,key,mode)
                        for a in map(str,ALPHAS):
                            counts = table[str(key)][mode][a]
                            if not 0 <= counts["adjusted"] <= counts["raw"] <= n:
                                raise ArithmeticError("invalid trial")
                            writer.writerow((lang,key,name,n,mode,a,cuts[a],counts["raw"],counts["adjusted"]))


def compute_thresholds(data):
    return {lang:{rule:{str(k):levels(d["scores"],k,rule) for k in KEYS[lang]} for rule in RULE_NAMES}
            for lang,d in data.items()}


def known(data):
    counts, warnings = {}, []
    for lang,d in data.items():
        for name,table in d["scores"].items():
            if name.startswith("fit_"):
                continue
            n = d["cost"][name]["n"]
            scores = {rule:{} for rule in RULE_NAMES}
            for rule in RULE_NAMES:
                for a in map(str,ALPHAS):
                    vals = {}
                    for kind in ("raw","adjusted"):
                        by = {k:table[k][rule][a][kind] for k in table}
                        vals[kind] = max(by.values())
                        for key, hits in by.items():
                            prob = float(binomtest(hits,n,float(a),alternative="greater").pvalue)
                            if prob < .05/324:
                                warnings.append(dict(source=name,lang=lang,n=n,rule=rule,key=key,
                                                     alpha=a,mode=kind,hits=hits,p=prob))
                    scores[rule][a] = vals
            counts[f"{lang}-{name}"] = dict(n=n,maxima=scores)
    if len(counts) != 9:
        raise ValueError("need nine original panels")
    return dict(maxima=counts,warnings=warnings)


def rank_statistics(root):
    after = json.loads((root/"adjusted.json").read_bytes())
    before = json.loads((root/"replay.json").read_bytes())
    if after["summary"] != summary(after["rows"]) or len(after["rows"])!=96:
        raise ValueError("incomplete replay")
    refs = {tag:json.loads((HERE.parent/"conditional_pivot_s62"/"beta"/(tag+".json")).read_bytes())
            for tag in ("cpu","ar4","paired","fastcpu")}
    known_rows = {(tag,r["model"],r["id"]):r["values"] for tag,part in refs.items() for r in part["rows"]}
    for a,b in zip(before["rows"],after["rows"],strict=True):
        if any(a[k]!=b[k] for k in ("id","stage","model","words")):
            raise ValueError("different trials")
        reference = known_rows[b["stage"],b["model"],b["id"]]
        for rule in RULE_NAMES:
            old = {k:v for k,v in b["values"][rule].items() if k != "adjusted"}
            if a["values"][rule]!=old:
                raise ValueError("conditional raw comparison changed")
            if rule in ("H","mask") and b["values"][rule]["adjusted"]!=reference[rule]["adjusted"]:
                raise ValueError("prior calibrated baseline changed")
    result = {}
    for rule in RULE_NAMES:
        out = {}
        for a in map(str,ALPHAS):
            values = {}
            for name,p in after["summary"].items():
                values[name] = p["methods"][rule][a]["rank"]
            avg = {term:mean(v[term] for v in values.values()) for term in ("clean","worst","del","sub","ins")}
            out[a] = dict(by=values,average=avg)
        result[rule] = out
    report = {"conditional":result}
    def primary(rule):
        return result[rule]["0.01"]["by"]["cpu-ar4-ru-existing"]["worst"]
    report["criterion"] = {"delta":primary("split")-primary("H"),
                            "passed":primary("split")>=primary("H")-.05}
    return report


def transfer(data, panel):
    seeds, bs = (REFERENCE,660607) if panel=="reference" else (FRESH,680607)
    boot = np.random.default_rng(bs).integers(0,len(seeds),size=(4096,len(seeds)))
    sources = {}
    old = json.loads((HERE.parent/"transfer_s66"/"summary.json").read_bytes())["sources"]
    for lang,d in data.items():
        for name,table in d["scores"].items():
            if name.startswith("fit_"):
                continue
            n = d["cost"][name]["n"]
            if n != 4096:
                raise ValueError("unexpected transfer size")
            out = {}
            for a in map(str,ALPHAS):
                out[a] = {}
                for kind in ("raw","adjusted"):
                    rates = {rule:np.array([table[str(k)][rule][a][kind] for k in seeds])/n
                             for rule in RULE_NAMES}
                    report = {r:aggregate(v,float(a)) for r,v in rates.items()}
                    report["comparisons"] = {r:compare(rates["H"],v,boot) for r,v in rates.items() if r!="H"}
                    if panel=="reference":
                        same = old[name]["summary"][a][kind]
                        for r in ("H","mask"):
                            if any(value!=same[r][key] for key,value in report[r].items()):
                                raise ValueError("published reference summary changed")
                        if report["comparisons"]["mask"]!=same["H_mask"]:
                            raise ValueError("unmatched bootstrap indices")
                        report["radial_old"] = same["radial"]
                    out[a][kind] = report
            sources[name] = out
    if len(sources) != 4:
        raise ValueError("all testing sources required")
    gate = {}
    for rule in RULE_NAMES[1:]:
        gate[rule] = {}
        for a,target,cap in (("0.01",.20,.02),("0.001",.10,.003)):
            delta = [out[a]["raw"]["comparisons"][rule]["reduction"] for out in sources.values()]
            upper = [out[a]["adjusted"][rule]["q95"] for out in sources.values()]
            gate[rule][a] = dict(spread=sum(d>=target for d in delta)>=3 and min(delta)>=-.1,
                                 rank=max(upper)<=cap)
    return dict(sources=sources,gates=gate)


def run(folder, dest, panel):
    data = collect(folder,"keys" if panel=="thresholds" else panel)
    if panel=="thresholds":
        save(dest/"levels.json",compute_thresholds(data))
        return
    if panel=="keys":
        if json.loads((folder/"levels.json").read_bytes()) != compute_thresholds(data):
            raise ValueError("thresholds do not match")
        report = {**known(data),**rank_statistics(folder)}
        print(report["criterion"],[v for v in report["warnings"] if v["mode"]=="adjusted"])
    else:
        report = transfer(data,panel)
        print(report["gates"]["split"])
    report["cost"] = {lang:d["cost"] for lang,d in data.items()}
    report["meta"] = {lang:d["meta"] for lang,d in data.items()}
    save(dest/(panel+".json"),report)
    csv_rows(data,dest/(panel+".csv"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("panel",choices=("keys","thresholds","reference","fresh"))
    cli.add_argument("--dest",type=Path,default=HERE)
    run(**vars(cli.parse_args()))
