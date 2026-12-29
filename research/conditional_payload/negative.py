"""S22h. Independent HC3 controls plus a conditional null under biased low bits."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import time

import numpy as np

from research.combined.negative import groups
from research.competitor_rank.archive import derive
from research.visible_race.stop import check
from wassermark.conditional_payload import ConditionalReader, ConditionalLaw
from wassermark.local_race import LocalRace
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import ProsePayload
from wassermark.score_powers import PowerLaw
from wassermark.walsh_clock import WEIGHTS


KEYS = (22791,22793,22797)
LEVELS = (.001,.01)
SIZE = 500


def exact_tail(kernels):
    """Integer polynomial product. No simulation or floating summation in counts."""
    mass = [1]
    total = 1
    for ker in kernels:
        w = Counter(map(int,ker))
        up = [0]*(len(mass)+max(w))
        for i,c in w.items():
            for j,m in enumerate(mass):
                up[i+j] += c*m
        mass = up
        total *= len(ker)
    check(sum(mass)==total,"incorrect polynomial mass")
    tail = [0]*(len(mass)+1)
    for k in range(len(mass)-1,-1,-1):
        tail[k] = tail[k+1]+mass[k]
    return tail,total


def critical(tail,total,num):
    return next(i for i,v in enumerate(tail) if v*num<=total)


def synthetic(depth):
    n,draws = 64,131072
    ids = [9,11,7,9]*16
    addr = LocalRace.addresses(ids)
    check(len(set(addr))==n,"reused address")
    law = ConditionalLaw(depth)
    j = law.groups
    unconditional = exact_tail([law.w.ravel()]*n)
    out = {}
    for trial,(label,low) in enumerate((
        ("all_last",np.full(n,j-1)),("all_first",np.zeros(n,dtype=int)),
        ("alternating",np.arange(n)%j),("skew",np.where(np.arange(n)%5,j-1,0)))):
        hist = np.bincount(low,minlength=j)
        tail,total = exact_tail(law.w[low])
        # Assume the entire active tape is known, including every low bit.
        # Fix Y_true=31 at every site and compare to a message differing in bit zero.
        # The column of A corresponding to that bit is still an independent 5-bit draw.
        rng = np.random.default_rng([228701,depth,trial])
        F = np.zeros(len(tail),dtype=np.int64)
        for _ in range(draws//2048):
            x = rng.integers(0,32,size=(2048,n),dtype=np.uint8)^31
            s = law.w[low,x].sum(axis=1)
            F += np.bincount(s,minlength=len(tail))
        empirical = F[::-1].cumsum()[::-1]/draws
        dist = float(np.max(np.abs(empirical-np.array([v/total for v in tail]))))
        check(dist<.012,"conditional null discrepant")
        entry = out[label] = dict(n=n,draws=draws,ks=dist,cutoffs={})
        for den in (100,1000,3000*256,3000*65536):
            k = critical(tail,total,den)
            wrong = critical(*unconditional,den)
            for s in (k-1,k):
                lo,hi = law.bounds(hist,s)
                check(Fraction.from_float(lo)<=Fraction(tail[s],total)<=Fraction.from_float(hi),
                      "floating bound does not enclose exact probability")
            entry["cutoffs"][str(den)] = dict(k=k,p=tail[k]/total,empirical=float(empirical[k]),
                                              naive_k=wrong,naive_p=tail[wrong]/total)
    return out


def sweep(folder,tokpath,out):
    tok = vocabulary(tokpath)
    laws = {0:PowerLaw(WEIGHTS),2:ConditionalLaw(2),4:ConditionalLaw(4)}
    result = dict(size=SIZE,keys=KEYS,
                  exact={str(d):synthetic(d) for d in (2,4)},groups=[])
    print("synthetic verified",flush=True)
    for name,pairs in groups(folder):
        cases = [x[1] for x in pairs[:SIZE]]
        check(len(cases)==SIZE,"incomplete HC3 controls")
        for seed in KEYS:
            key = derive(seed)
            s = dict(key=seed,group=name,methods={})
            for d,law in laws.items():
                reader = (ProsePayload(tok,key,score_law=law) if d==0 else
                          ConditionalReader(tok,key,law=law))
                counts = {str(a):Counter() for a in LEVELS}
                elapsed = []
                for text in cases:
                    start = time.process_time_ns()
                    hit = reader.detect(text,alpha=.01)
                    elapsed.append((time.process_time_ns()-start)/1.e6)
                    for a in LEVELS:
                        if hit.detected and hit.p<=a:
                            counts[str(a)][str(hit.bits)] += 1
                            counts[str(a)]["issued"] += 1
                s["methods"][str(d)] = dict(counts=counts,ms=float(np.median(elapsed)))
            result["groups"].append(s)
            tmp = out.with_suffix(".partial")
            tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
            tmp.replace(out)
            print(name,seed,[v["counts"]["0.01"]["issued"] for v in s["methods"].values()],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","tokpath","out"):
        p.add_argument(name,type=Path)
    opt = p.parse_args()
    sweep(**vars(opt))
