"""Measure masked and original readers on matched disjoint calibration/test slices."""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
from scipy.stats import beta, binomtest

from research.word_pivots.controls import KEYS, HALF, calibrated

from .corpus import apply_mask, restore
from .variance import ALPHAS, moments

RULES = ("H","mask")


def rejection_level(refs,alpha):
    """Largest representable p with upper ranks no greater than alpha in all sources."""
    accepted = alpha
    for v in refs:
        h = math.floor(alpha*(len(v)+1))
        if not h:
            return -1.
        threshold = np.partition(v,h-1)[h-1]
        accepted = min(accepted,math.nextafter(float(threshold),-math.inf))
    return accepted


def measure(frames,lang):
    quarter = HALF[lang]//2
    checks = []
    levels = {}
    for i,rule in enumerate(RULES):
        levels[rule] = {}
        for j,key in enumerate(KEYS[lang]):
            refs = [u[i][:quarter,j] for u in frames.values()]
            cuts = {str(a):rejection_level(refs,a) for a in ALPHAS}
            levels[rule][str(key)] = cuts
            for source,mat in frames.items():
                values = mat[i][quarter:,j]
                if len(values)!=HALF[lang]:
                    raise ValueError("unexpected control size")
                adjusted = calibrated(values,refs)
                for alpha in ALPHAS:
                    if not np.array_equal(adjusted<=alpha,values<=cuts[str(alpha)]):
                        raise ValueError("incorrect rank threshold")
                    for kind,p in [("raw",values),("calibrated",adjusted)]:
                        n = len(p)
                        hits = int((p<=alpha).sum())
                        pval = float(binomtest(hits,n,alpha,alternative="greater").pvalue)
                        high = 1. if hits==n else float(beta.ppf(.95,hits+1,n-hits))
                        checks.append(dict(lang=lang,reader=rule,key=key,source=source,mode=kind,
                                           n=n,alpha=alpha,hits=hits,upper95=high,p_excess=pval,
                                           flag=pval<.05/60))
    return levels,checks


def run(folder,lang,out):
    summary,frames = {},{}
    for name in (("chat","wiki","human") if lang=="ru" else ("chat","human")):
        matrix,hide,plain,masked,stats = restore(folder/f"{lang}_{name}.npz")
        frames[name] = plain,masked
        report = {"fit":stats}
        for mode in RULES:
            x = matrix if mode=="H" else apply_mask(matrix,hide)
            start = time.process_time()
            row = moments(x)
            report[mode] = row
            sec = time.process_time()-start
            print(lang,name,mode,row["n"],row["size"],row["most_documents"],row["different_triples"],
                  [(round(r["sd"],7),round(r["first_order_fraction"],4)) for r in row["laws"]],
                  round(sec,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
            del x
            gc.collect()
        summary[name] = report
        del matrix
    limits,tests = measure(frames,lang)
    for t in tests:
        if t["flag"]:
            print("excess",lang,t["source"],t["reader"],t["key"],t["mode"],t["alpha"],t["hits"])
    result = dict(summary=summary,levels=limits,checks=tests)
    out.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("lang",choices=("ru","en"))
    cli.add_argument("out",type=Path)
    opt = cli.parse_args()
    run(opt.folder,opt.lang,opt.out)
