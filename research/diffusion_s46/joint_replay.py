"""One adaptive threshold query on S49. Earlier positions receive oracle lookahead."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from wassermark.word_tracks import M, cutoffs, tail
from wassermark.word_track_race import TrackRace
from wassermark.wordcode import MIN_WORDS, words
from .archive import prior
from .joint import previous, success
from .reader import ALPHAS, layout
from .trace import REPEATS, QwenProjector, documents, draw, project, steps
from .train import tokenizer

NAMES = ("EXP","S15","J","J-H","upper")
TARGETS = (44,45,46,47,48)


@lru_cache(maxsize=256)
def cutoff(n,alpha):
    if n<1:
        raise ValueError("one observation required")
    lo,hi = 0,n*len(cutoffs(3))+1
    while lo+1<hi:
        mid = (lo+hi)//2
        if tail(n,mid)<=alpha:
            hi=mid
        else:
            lo=mid
    return hi


def beta(missing):
    """Probability that the 52-bit S36 geometric score is below the positive target."""
    if missing<=0:
        return F(0)
    thresholds = cutoffs(3)
    return F(thresholds[missing-1],M) if missing<=len(thresholds) else F(1)


def required(a,m,k):
    """0 already passes, -1 impossible. The other integer is a target."""
    if not 0<=m<=a:
        raise ValueError("invalid partial scores")
    return (k-a,-1) if a<k else (0,max(0,k+m-a))


def chances(race,trial,token,d):
    """Conditional probability under all writers, for an aligned cell or a missed projection."""
    if d<=0:
        return np.full(len(NAMES),float(d==0))
    p = trial.probs
    b = float(beta(d))
    if b==1:
        return np.zeros(len(NAMES))
    if token != trial.target:
        if token not in p:
            return np.full(len(NAMES),1-b)
        # Competitor. Conditional on the winning class, its flag can be
        # required to fail or left unobserved, but never required to pass.
        w = p[token]
        q_rest = sum(x for t,x in p.items() if t!=token)
        if q_rest<=0:
            raise ArithmeticError("singleton tagged as competitor")
        # If w is close to 1, use long doubles for the cancellation.
        r = np.longdouble(w)
        null = (1.-np.longdouble(b))
        estimate = float((null + r*np.expm1(np.log(np.longdouble(b))/r))/q_rest)
        return np.array([np.clip(estimate,0.,1.-b),0.,0.,0.,1.-b])
    q = np.asarray(list(p.values()),dtype=float)
    i = list(p).index(token)
    w = q[i]
    if w<1.e-10:
        raise ArithmeticError("chosen class too small for float comparison")
    mask = np.array([race.starts(t) for t in p])
    if not mask[i]:
        raise ArithmeticError("target should be a word head")
    exp = -math.expm1(math.log(b)/w)
    old = previous(q,b)[i]/w
    whole = success(q,b)[i]/w
    heads = success(q,b,mask)[i]/w
    values = np.asarray([exp,old,whole,heads,heads])
    if values.min() < -1.e-7 or values.max()>1.+1.e-7 or min(whole,heads)<exp-1.e-7:
        raise ArithmeticError("unstable conditional rank")
    return np.clip(values,0.,1.)


def one(race,table,row,seq):
    trials,_ = project(seq,row["ids"],QwenProjector(race))
    rng = np.random.default_rng([46,int.from_bytes(hashlib.sha256(row["file"].encode()).digest()[:8],"big")])
    full = layout(race,table,row["text"])
    sample = draw(full,trials,rng,REPEATS)
    x = layout(race,table,row["text"],48)
    grid = np.searchsorted(cutoffs(3),np.floor(sample[0][:x.n]*M),side="right")
    total = grid.sum(axis=0)
    maximum = grid.max(axis=0) if x.n else np.zeros(REPEATS)
    out = dict(file=row["file"],words=full.wc,group=row["model"]+"-"+row["id"][:2]+"-"+row["id"].split("-")[-1])
    points = {}
    for number in TARGETS:
        j = number-3
        trial = None
        status = "short"
        if x.wc==48:
            addr,token = x.cells[j]
            trial = trials.get(addr)
            status = "unused"
            if trial is not None:
                prefix = race.tok.decode(row["ids"][:trial.slot],skip_special_tokens=False)
                earlier = layout(race,table,prefix)
                if len(words(prefix))!=number-1 or "\ufffd" in prefix:
                    trial = None
                    status = "ineligible"
                elif earlier.cells[:earlier.n] != x.cells[:j]:
                    raise ArithmeticError("earlier rows changed, no online bound")
                elif trial.target!=token:
                    status = "competitor" if token in trial.probs else "untouched"
                else:
                    status = "winner"
        point = dict(status=status)
        for level in ALPHAS:
            k = cutoff(x.n,level) if x.wc>=MIN_WORDS else 10**9
            clean,robust = total>=k,total-maximum>=k
            counts = np.asarray([clean.sum(),robust.sum()],float)
            if trial is None:
                values = np.tile(counts,(len(NAMES),1))
                pending = np.zeros(2,dtype=int)
            else:
                others = np.delete(grid,j,axis=0)
                required_scores = [required(int(a),int(m),k)
                                   for a,m in zip(others.sum(0),others.max(0),strict=True)]
                values = np.zeros((len(NAMES),2))
                pending = np.zeros(2,dtype=int)
                cache = {}
                for s in (0,1):
                    for d,freq in Counter(v[s] for v in required_scores).items():
                        if d>0:
                            pending[s]+=freq
                        if d not in cache:
                            cache[d] = chances(race,trial,token,d)
                        values[:,s] += cache[d]*freq
            point[str(level)] = dict(mc=(counts/REPEATS).tolist(),pending=pending.tolist(),
                                     rates=(values/REPEATS).round(10).tolist())
        points[number] = point
    out["points"] = points
    return out


def summarize(rows):
    summaries = {}
    for g in sorted({r["group"] for r in rows}):
        rr = [r for r in rows if r["group"]==g]
        output = {"n":len(rr)}
        for number in TARGETS:
            points = [r["points"][number] for r in rr]
            entry = {"status":dict(Counter(p["status"] for p in points))}
            for level in ALPHAS:
                info = [r[str(level)] for r in points]
                values = np.asarray([x["rates"] for x in info])
                avg = values.mean(axis=0)
                loss = values[:,1]-values[:,0]
                pending = np.asarray([x["pending"] for x in info])
                entry[str(level)] = dict(
                    rates={name:v.tolist() for name,v in zip(NAMES,avg.round(8),strict=True)},
                    delta={name:v.tolist() for name,v in zip(NAMES,(avg-avg[0]).round(8),strict=True)},
                    s15_loss=(loss< -1.e-8).sum(axis=0).tolist(),
                    pending=(pending.sum(axis=0)/(len(rr)*REPEATS)).round(6).tolist())
            output[number] = entry
        summaries[g] = output
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer",type=Path)
    parser.add_argument("table",type=Path)
    parser.add_argument("directory",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    race = TrackRace(tokenizer(args.tokenizer),bytes(32))
    table = prior(args.table)
    results = [one(race,table,row,steps(path,row)) for row,path in documents(args.directory)]
    summary = summarize(results)
    args.output.write_text(json.dumps(dict(profile="S46-J",methods=NAMES,repeats=REPEATS,
                                          summary=summary,rows=results),allow_nan=False,indent=1)+"\n")
    for group,metrics in summary.items():
        print(group,metrics[48]["status"],metrics[48]["0.01"]["delta"])


if __name__=="__main__":
    main()
