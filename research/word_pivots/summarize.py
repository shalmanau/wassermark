"""Conditional estimates by source, exact sign tests, question-cluster resampling."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).parent
AXES = (("0.01","clean"),("0.01","worst"),("0.001","clean"),("0.001","worst"))


def summaries(path,comparisons):
    data = json.loads(path.read_bytes())
    grouped = defaultdict(list)
    for row in data["rows"]:
        lang,key,style = row["id"].split("-")
        grouped[row["model"]+"-"+lang+"-"+style].append(row)
    result = {}
    for group,rows in grouped.items():
        if len(rows)!=len({r["id"] for r in rows}):
            raise ValueError("Duplicated question")
        for length in ("full","48","80"):
            use = [r["probabilities"][length] for r in rows if length in r["probabilities"]]
            if not use:
                continue
            n = len(use)
            chosen = list(use[0])
            probs = {k:np.array([[v[k][a][metric] for a,metric in AXES] for v in use],
                                dtype=float)/data["repeats"] for k in chosen}
            means = {k:(100*x.mean(0)).tolist() for k,x in probs.items()}
            seed = int.from_bytes(hashlib.sha256((group+length).encode()).digest()[:8],"big")
            rng = np.random.default_rng([501247,seed])
            picks = rng.integers(n,size=(20000,n))
            diffs = {}
            for left,right in comparisons:
                d = 100*(probs[left]-probs[right])
                lo,hi = np.percentile(d[picks].mean(axis=1),[2.5,97.5],axis=0)
                wins = (d>0).sum(axis=0)
                loss = (d<0).sum(axis=0)
                p = [binomtest(int(w),int(w+l)).pvalue if w+l else 1.
                     for w,l in zip(wins,loss,strict=True)]
                diffs[left+"-"+right] = dict(diff=d.mean(0).tolist(),low=lo.tolist(),
                        high=hi.tolist(),positive=wins.tolist(),negative=loss.tolist(),p_sign=p)
            result[group+"/"+length] = dict(n=n,means=means,contrasts=diffs)
    return dict(stage=data["stage"],repetitions=data["repeats"],axes=AXES,groups=result)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["cpu","fastcpu","ar4","paired"])
    cli.add_argument("--robust",action="store_true")
    args = cli.parse_args()
    if args.robust:
        root = HERE.parent/"robust_pivot"
        filename = "results_"
        pairs = (("B","L"),("B","F"),("B","G"))
    else:
        root = HERE
        filename = "conditional_"
        pairs = (("W","S"),("H","S"),("W","H"),("W","E"),("W","R"))
    report = summaries(root/(filename+args.stage+".json"),pairs)
    for group,entry in report["groups"].items():
        print(group,entry["n"]," | ".join(k+" "+" ".join(f"{v:.1f}" for v in vals)
                                          for k,vals in entry["means"].items()))
    (root/("summary_"+args.stage+".json")).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
