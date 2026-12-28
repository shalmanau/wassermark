"""P9b. Count every abstention and bootstrap independent source groups only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research.payload_tail.real import (
    LANG, EDIT, METHODS, VIEWS, GROUPS, FIXED, FRESH, MISS, REFUSED, TIE, NA,
)
from research.payload_tail.readers import A

COUNTS = ("correct", "accepted", "ambiguous", "wrong", "refused",
          "null_accepted", "null_ambiguous", "null_refused", "trials")


def load_groups(directory, name):
    choices, timing, truth = [], [], []
    for group in range(GROUPS):
        with np.load(directory / f"{name}-{group}.npz", allow_pickle=False) as data:
            choices.append(data["decisions"])
            timing.append(data["timing"])
            truth.append(int(data["target"]))
    d = np.stack(choices)
    if d.shape != (GROUPS, FRESH+len(FIXED), len(LANG), len(EDIT), 2, len(METHODS), len(A)):
        raise ValueError("unexpected decision shape")
    assert np.all((d >= 0) & (d <= NA))
    assert np.all(d[:,:,:,EDIT.index("add"),:,1,:] == NA)
    assert np.count_nonzero(d == NA) == d.size//(len(EDIT)*len(METHODS))
    return d, np.stack(timing), np.array(truth)


def counts(z, truth):
    # Axes of z are source, book, null/marked.
    null, marked = z.transpose(2,0,1)
    correct = (marked == truth[:,None])
    result = np.stack([correct, (marked < MISS) | (marked == TIE), marked == TIE,
                      (marked < MISS) & ~correct, marked == REFUSED,
                      (null < MISS) | (null == TIE), null == TIE, null == REFUSED,
                      np.ones_like(correct)],axis=0).sum(axis=(1,2))
    if result[1] != result[0]+result[2]+result[3]:
        raise ArithmeticError("wrong acceptance count")
    return result.tolist()


def summaries(d, truth):
    groups = {"fresh": slice(len(FIXED),None), "fixed": slice(0,len(FIXED))}
    groups.update({str(seed): slice(i,i+1) for i,seed in enumerate(FIXED)})
    rows = []
    for j, lang in enumerate(LANG):
        for k, edit in enumerate(EDIT):
            for m, method in enumerate(METHODS):
                if edit=="add" and method=="rank17":
                    continue
                for a, alpha in enumerate(A):
                    values = {label:counts(d[:,s,j,k,:,m,a],truth) for label,s in groups.items()}
                    rows.append({"language":lang, "edit":edit, "method":method, "alpha":alpha, **values})
    return rows


def primary(d, truth, cpu):
    # Per source × book × method for DE after deletion at total level 1%.
    item = d[:,:,LANG.index("de"),EDIT.index("delete"),:,:,0]
    correct = (item[:,:,1] == truth[:,None,None])
    fp = (item[:,:,0]<MISS) | (item[:,:,0]==TIE)
    fp = fp[:,len(FIXED):].mean(axis=(0,1))
    fresh = correct[:,len(FIXED):].mean(axis=1)
    fixed = correct[:,:len(FIXED)].mean(axis=1)
    boot = np.random.default_rng(62431).integers(GROUPS, size=(10000,GROUPS))
    report = {}
    for i in (METHODS.index("Q"), METHODS.index("D")):
        passed = bool(cpu < 100 and fp[i] <= .02)
        comparisons = {}
        for j in (METHODS.index("live"), METHODS.index("rank17")):
            diff = fresh[:,i] - fresh[:,j]
            lower, upper = np.quantile(diff[boot].mean(axis=1), [.00625,.99375])
            fixed_diff = (fixed[:,i]-fixed[:,j]).mean()
            passed = passed and bool(diff.mean() >= .03 and lower > 0 and fixed_diff >= -1.e-12)
            comparisons[METHODS[j]] = dict(fresh=float(diff.mean()),fixed=float(fixed_diff),
                low98_75=float(lower),high98_75=float(upper),
                wins=int((diff>0).sum()),losses=int((diff<0).sum()))
        report[METHODS[i]] = dict(passed=passed,fp_rate=float(fp[i]),contrasts=comparisons)
    return report


def cpu_report(times):
    a, q, r = (times[...,i] for i in range(3))
    def describe(x):
        return dict(median=float(np.nanmedian(x)),p95=float(np.nanquantile(x,.95)))
    return {k:describe(v) for k,v in (("app",a),("Q_D",q),("rank17",r),("app_Q_D",a+q))}


def run(cache, out):
    info = json.loads((cache/"run.json").read_text())
    info.update(fields=COUNTS, fixed_seeds=FIXED, fresh=FRESH, groups=GROUPS, views={})
    for name in VIEWS:
        d, timing, truth = load_groups(cache,name)
        cpu = cpu_report(timing)
        rows = summaries(d,truth)
        info["views"][name] = dict(timing_ms=cpu, table=rows)
        if name == "C":
            info["primary"] = primary(d,truth,cpu["app_Q_D"]["median"])
            print(info["primary"])
            for row in rows:
                if row["language"]=="de" and row["edit"]=="delete":
                    print(row["method"], row["alpha"], row["fresh"], row["fixed"])
    out.write_text(json.dumps(info,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
