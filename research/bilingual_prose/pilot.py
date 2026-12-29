"""Model-free decoding of every choice on the A, B and withheld C views."""
from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from math import sqrt
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtri
from scipy.stats import binomtest

from .optimize import at, dual, one
from .prepare import INPUTS, sha, source
from .reader import Reader, TOKEN, coordinates, normalize, split

FIXED = [2027,2039,2053]
FRESH = slice(len(FIXED),None)
LEVELS = (.001, .01)
LABELS = ("A","B","C")


def seed_list(name):
    offset = 620001 if name == "sky" else 623001
    return FIXED + list(range(offset,offset+1024))


class Project:
    def __init__(self, path, mode, name):
        self.seeds = seed_list(name)
        self.reader = Reader(path,mode)
        self.cache = {}

    def table(self, view):
        scores = []
        for j, variants in enumerate(view):
            rows = []
            for sentence in variants:
                out = np.zeros(len(self.seeds))
                for token,w in self.reader.vector(sentence).items():
                    if (j,token) not in self.cache:
                        self.cache[j,token] = coordinates(j,token,self.seeds)
                    out += w*self.cache[j,token]
                rows.append(out)
            scores.append(np.stack(rows))
        return scores


def render(view, idx):
    return " ".join(row[k] for row,k in zip(view,idx,strict=True))


def simple_boundaries(view):
    return all(len(split(s)) == 1 and normalize(s).strip().endswith((".","?","!","…"))
               for group in view for s in group)


def fractions(scores):
    thresholds = {alpha:ndtri(1-alpha) for alpha in LEVELS}
    out = {}
    conditions = {}
    for alpha,lim in thresholds.items():
        seen = {key:z[FRESH] >= lim for key,z in scores.items()}
        seen["AB"] = seen["A"] & seen["B"]
        seen["ABC"] = seen["AB"] & seen["C"]
        conditions[alpha] = seen
        out[alpha] = {key:int(v.sum()) for key,v in seen.items()}
        if alpha == LEVELS[0]:
            out["key_intervals"] = {
                k:list(binomtest(int(seen[k].sum()),len(seen[k])).proportion_ci())
                for k in ("AB","ABC")
            }
    out["mean_z"] = {key:float(v[FRESH].mean()) for key,v in scores.items()}
    out["fixed_z"] = {seed:{k:float(v[i]) for k,v in scores.items()} for i,seed in enumerate(FIXED)}
    return out, conditions


def report_cost(view, idx):
    words = [np.array([len(TOKEN.findall(normalize(s))) for s in g]) for g in view]
    totals = sum(w[k] for w,k in zip(words,idx))
    return dict(mean_words=float(totals[FRESH].mean()), min_words=int(totals[FRESH].min()),
                max_words=int(totals[FRESH].max()),
                mean_sentences_edited=float((idx[:,FRESH]>0).sum(axis=0).mean()))


def examine(path, mode, corpus, name):
    seeds = seed_list(name)
    compare = mode == "soft" or (mode == "hard" and name != "sky")
    tick = time.process_time()
    project = Project(path, mode, name)
    stamp = time.process_time()
    a, b = [project.table(corpus[k]) for k in ("A","B")]
    st1 = time.process_time()
    bounds = dual(a,b)
    st2 = time.process_time()
    choices = {"dual": bounds.choices}
    if compare:
        choices.update(A=one(a),B=one(b),half=one([x+y for x,y in zip(a,b)]),
                       plain=np.zeros_like(bounds.choices))
    # C only enters once all decisions are fixed.
    c = project.table(corpus["C"])
    projections = dict(zip(LABELS,(a,b,c)))
    stable = {k:simple_boundaries(corpus[k]) for k in LABELS}
    stats = {}
    tests = {}
    cpu = []
    for label,idx in choices.items():
        addressed = {
            k:at(projections[k],idx).sum(axis=0)/sqrt(len(idx)) for k in LABELS
        }
        seen = {}
        for k in LABELS:
            if stable[k]:
                seen[k] = addressed[k]
            else:
                seen[k] = np.array([
                    project.reader.score(render(corpus[k],idx[:,i]),seed)
                    for i,seed in enumerate(seeds)
                ])
            # Verify the scalar blind path separately from batch arithmetic.
            for i,seed in enumerate(seeds[:10]):
                text = render(corpus[k],idx[:,i])
                start = time.process_time()
                check = project.reader.score(text,seed)
                cpu.append((time.process_time()-start)*1e3)
                if not np.isclose(check,seen[k][i],atol=1e-10):
                    raise AssertionError((k,label,seed,check,seen[k][i]))
        row, events = fractions(seen)
        row["length"] = report_cost(corpus["A"],idx)
        if not all(stable.values()):
            row["addressed"] = fractions(addressed)[0]
        stats[label] = row
        tests[label] = events
    gap = bounds.upper-bounds.lower
    threshold = ndtri(1-LEVELS[0])
    diagnostic = {
        "upper_mean":float(bounds.upper[FRESH].mean()),
        "lower_mean":float(bounds.lower[FRESH].mean()),
        "mean_gap":float(gap[FRESH].mean()),
        "max_gap":float(gap[FRESH].max()),
        "median_weight":float(np.median(bounds.weight[FRESH])),
        "cert_upper":int((bounds.upper[FRESH]>=threshold).sum()),
        "cert_lower":int((bounds.lower[FRESH]>=threshold).sum()),
        "multi_transition":int((bounds.transitions[FRESH]>1).sum())
    }
    parameters = dict(
        stable=stable, setup_cpu_s=stamp-tick, prepare_scores_cpu_s=st1-stamp, optimize_cpu_s=st2-st1,
        median_reader_ms=float(np.median(cpu[1:])), coordinates=len(project.cache),
        bounds=diagnostic, results=stats)
    if compare:
        comparison = {}
        for label in ("A","B","half"):
            for key in ("AB","ABC"):
                yes, other = (tests[x][.001][key] for x in ("dual",label))
                comparison[f"{key}/dual-{label}"] = dict(
                    dual_only=int((yes&~other).sum()),other_only=int((other&~yes).sum()),
                    both=int((yes&other).sum()),neither=int((~yes&~other).sum()))
        parameters["paired"] = comparison
        result = stats["dual"][.001]
        n = len(seeds[FRESH])
        parameters["gate"] = dict(
            ab=result["AB"]/n >= .3, abc=result["ABC"]/n >= .1,
            improvement=(result["AB"]-stats["A"][.001]["AB"])/n >= .05,
            comparison=(result["ABC"]-stats["half"][.001]["ABC"])/n >= -.03
        )
        # Local unlabelled text caches are separate from the published result.
        local = {str(seed): {k:render(corpus[k],bounds.choices[:,p]) for k in LABELS}
                 for p,seed in enumerate(seeds[:10])}
        (path / (f"{name}-texts.json" if mode == "soft" else f"{name}-{mode}-texts.json")).write_text(json.dumps(local,ensure_ascii=False,indent=2))
    return parameters


def run(path, name):
    start = time.process_time()
    report = json.loads((path/f"{name}-manifest.json").read_text())
    views = path / f"{name}-C.json"
    if sha(views) != report["C"]["data_digest"]:
        raise ValueError("Cache hash mismatch")
    data = json.loads(views.read_text())
    if data["A"] != source(name)[0]:
        raise ValueError("Source changed")
    result = {
        "manifest":report,
        "distinct":{k:sum(len(set(row)) for row in view) for k, view in data.items()},
        "versions":{v:version(v) for v in ("numpy","scipy","pymorphy3","pymorphy3-dicts-ru")},
        "n_fresh":len(seed_list(name)[FRESH]), "n_sentences":len(data["A"])
    }
    for mode in ("soft","word","hard"):
        res = examine(path, mode, data, name)
        result[mode] = res
        print(mode,res["bounds"],flush=True)
        for label,row in res["results"].items():
            print(label,row[.001],flush=True)
    result["cpu_s"] = time.process_time() - start
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("name", choices=INPUTS)
    args = ap.parse_args()
    record = run(args.cache,args.name)
    (Path(__file__).parent/f"{args.name}.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(record["soft"]["gate"])
