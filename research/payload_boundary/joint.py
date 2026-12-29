"""One fixed key per held-out document. Confirm simultaneous false alarms at 0/8/16."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from scipy.stats import binomtest

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.gpu_negative import KEYS
from research.payload_boundary.negative import GROUPS, N, LIMIT, read_group
from research.payload_boundary.reader import ALPHAS, secret
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import ProsePayload, select
from wassermark.wordcode import words


def schedule(group):
    return np.random.default_rng([381901,int(group=="wiki")]).permutation(np.arange(N)%12)


def evaluate(tok,source,group):
    rows = read_group(source/f"{group}.json",group)[N:]
    book = {k:dict(A=ProsePayload(tok,secret(k)),H=BoundaryPayload(tok,secret(k))) for k in KEYS}
    comparisons = {a:Counter() for a in ALPHAS}
    alarms = {(a,m):Counter() for a in ALPHAS for m in "AH"}
    times = {m:[] for m in "AH"}
    for i,((_,body),key_id) in enumerate(zip(rows,schedule(group),strict=True)):
        canonical = " ".join(words(body)[:LIMIT])
        profile = book[KEYS[int(key_id)]]
        panels = {}
        for m in ("AH" if i%2==0 else "HA"):
            reader = profile[m]
            start = time.process_time_ns()
            v = reader.candidates(canonical)
            elapsed = time.process_time_ns()-start
            if i>=100:
                times[m].append(elapsed/1.e6)
            panels[m] = v
        for a in ALPHAS:
            accepted = ""
            for m in "AH":
                hit = select(panels[m],alpha=a)
                if hit.detected:
                    accepted += m
                    alarms[a,m][str(hit.bits)] += 1
            comparisons[a][accepted or "neither"] += 1
        if (i+1)%1000==0:
            print(group,i+1,flush=True)
    stats = []
    for (a,m),counts in alarms.items():
        n = counts.total()
        ci = binomtest(n,N).proportion_ci()
        p = binomtest(n,N,p=a,alternative="greater").pvalue
        stats.append(dict(method=m,alpha=a,count=n,formats=counts,
                          n=N,ci=list(ci),p=float(p),p12=min(1.,float(12*p))))
    return dict(observed=stats,overlap=comparisons,
                median_ms={m:statistics.median(v) for m,v in times.items()})


def run(vocab,source,dest):
    tok = vocabulary(vocab)
    records = {g:evaluate(tok,source,g) for g in GROUPS}
    dest.write_text(json.dumps(records,indent=2)+"\n")
    for g,r in records.items():
        print(g,[(z["method"],z["alpha"],z["count"]) for z in r["observed"]])


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]))
