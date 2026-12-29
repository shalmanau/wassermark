"""Known finite synthetic editor, unrelated to the Qwen outputs."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtri

from .conditional import decision,marginal,paired_tail,picked,subspace

SEED = 625212
DRAWS = 131072


def setup(rng):
    # Every topic and source uses the same slot coordinates in R^17.
    problems = []
    for n in (3,4):
        views = []
        for view in range(2):
            rows = []
            for j in range(n):
                base = np.zeros((4,17))
                theta = rng.uniform(-np.pi,np.pi,size=4)
                base[:,4*j] = .8
                base[:,4*j+1] = .6*np.cos(theta)
                base[:,4*j+2] = .6*np.sin(theta)
                if j == 1:
                    base[-1] = base[1]
                rows.append(base)
            views.append(rows)
        problems.append(views)
    return problems


def simulate(total=DRAWS):
    start = time.process_time()
    rng = np.random.default_rng(SEED)
    problems = setup(rng)
    active = subspace(problems)
    c = float(-ndtri(.01))
    stats = {k:np.zeros(3) for k in ("A","B","Y","AB","AY")}
    max_gap = 0.
    mismatch = 0
    for first in range(0,total,4096):
        keys = rng.normal(size=(min(total-first,4096),17))
        seen = active.project(keys)
        ids = []
        for task in problems:
            raw = decision(task,keys)
            projected = decision(task,seen)
            for name in ("dual","A","half"):
                mismatch += int((raw[name] != projected[name]).any(axis=0).sum())
            ids.append(raw["dual"])
        a,b = [picked(table,ids[0]) for table in problems[0]]
        y = .6*picked(problems[1][0],ids[1])
        y[:,-1] = .8*np.where((ids[0][0]+ids[1][-1])%2,1.,-1.)
        vectors = np.stack([a,b,y],axis=1)
        if not np.allclose((vectors**2).sum(axis=-1),1.):
            raise ArithmeticError("Reader norm")
        rem = vectors-active.project(vectors)
        max_gap = max(max_gap,float(np.abs(rem[:,0]-rem[:,1]).max()))
        scores = np.einsum("ntd,nd->nt",vectors,keys)
        means = np.einsum("ntd,nd->nt",vectors,seen)
        cov = rem@rem.transpose(0,2,1)
        for k, members in zip(stats,[(0,),(1,),(2,),(0,1),(0,2)],strict=True):
            i = members[0]
            actual = (scores[:,members] >= c).all(axis=1)
            if len(members) == 1:
                probs = marginal(c,means[:,i],cov[:,i,i])
            else:
                j = members[1]
                probs = paired_tail(c,means[:,i],cov[:,i,i],means[:,j],cov[:,j,j],cov[:,i,j])
            stats[k] += [actual.sum(),probs.sum(),(probs*(1-probs)).sum()]
    report = {}
    for k,(obs,pred,var) in stats.items():
        if abs(obs-pred) > 6*np.sqrt(var)+1:
            raise ArithmeticError(f"Unmatched {k}")
        report[k] = dict(observed=int(obs),expected=float(pred),sd=float(np.sqrt(var)))
    if mismatch or max_gap > 1e-10:
        raise ArithmeticError(f"Non-invariance {mismatch} {max_gap}")
    return dict(seed=SEED,draws=total,rank=len(active.basis),mismatches=mismatch,
                common_residual_error=max_gap,events=report,cpu_s=time.process_time()-start)


if __name__ == "__main__":
    result = simulate()
    print(result)
    Path(__file__).with_name("conditional_sanity.json").write_text(json.dumps(result,indent=2)+"\n")
