"""Finite exact checks for per-label conditional dominance and unchanged sampling."""

from __future__ import annotations

from fractions import Fraction as F
import json
import math
from pathlib import Path
from random import Random
import time

import numpy as np

from .joint import exact_plan, previous, success

HERE = Path(__file__).parent


def hall(plan):
    p = tuple(plan.q[i] for i in plan.labels)
    return min(1-plan.beta**j+sum(p[j:]) for j in range(len(p)+1))


def cases():
    rng = np.random.default_rng(4617)
    for n in (1,2,3,7,16,32,64):
        for q in ([1]*n,[1]+[0]*(n-1),[10**36]+[1]*(n-1),
                  rng.integers(1,100,size=n).tolist(),np.exp(-rng.exponential(10.,size=n)).tolist()):
            for beta in (F(0),F(1,2**52),F(1,3),F(1,2),F(31,32),F(1)-F(1,2**52),F(1)):
                for restrict in (False,True):
                    relevant = [bool(i%2) if restrict else True for i in range(n)]
                    yield q,beta,relevant


def test_plans():
    count,timed = 0,[]
    max_error = 0.
    losses = []
    compared,unstable = 0,0
    for q,beta,relevant in cases():
        start = time.process_time_ns()
        plan = exact_plan(q,beta,relevant)
        if len(q)==64:
            timed.append((time.process_time_ns()-start)/1.e6)
        assert sum(plan.success)==hall(plan)
        real = np.asarray(list(map(float,plan.q)))
        good = np.asarray(list(map(float,plan.success)))
        approx = success(real,float(beta),relevant)
        max_error = max(max_error,float(np.max(abs(approx-good))))
        if 0<beta<1:
            ids = np.asarray(relevant)&(real>0)
            exp = -np.expm1(math.log(float(beta))/real[ids])
            assert np.all(good[ids]/real[ids]+5.e-13>=exp)
            if np.all(ids):
                try:
                    old = previous(real,float(beta))
                    if abs(old.sum()-good.sum())>5.e-12:
                        raise ArithmeticError("S15 aggregate mismatch")
                except (ArithmeticError,IndexError):
                    unstable+=1
                else:
                    compared+=1
                    keep = real>1.e-8
                    loss = float(np.max(exp[keep]-old[keep]/real[keep]))
                    losses.append(loss)
        count+=1
    print("n=64 mixed synthetic times ms",np.percentile(timed,[25,50,95,100]))
    return dict(cases=count,max_float_mass_error=max_error,compared_old=compared,
                unsupported_old=unstable,old_lower_by_1e_6=sum(d>1.e-6 for d in losses),
                largest_old_shortfall=max(losses))


def counterexample():
    plan = exact_plan([3,2],F(1,2))
    q = np.array([.6,.4])
    newer = np.asarray(list(map(float,plan.success)))
    return dict(prob=q.tolist(),beta=.5,
                exp=(1.-.5**(1/q)).tolist(),
                old=(previous(q,.5)/q).tolist(),
                new=(newer/q).tolist(),new_total=float(newer.sum()))


def sample(plan,n=24000):
    rng = Random(4605)
    counts,passing = np.zeros(len(plan.q),int),np.zeros(len(plan.q),int)
    for _ in range(n):
        flags = [rng.randrange(plan.beta.denominator)>=plan.beta.numerator for _ in plan.q]
        i = plan.choose(flags,rng)
        counts[i]+=1
        passing[i]+=int(i in plan.labels and flags[i])
    return dict(n=n,q=list(map(float,plan.q)),labels=list(plan.labels),
                success=list(map(float,plan.success)),freq=counts.tolist(),passed=passing.tolist())


def run():
    data = dict(masses=test_plans(),example=counterexample(),
                draws=[sample(exact_plan([3,2],F(1,2))),
                       sample(exact_plan([4,3,2,1],F(3,4),[True,False,True,True]))])
    (HERE/"joint_check.json").write_text(json.dumps(data,indent=2)+"\n")
    print(data)


if __name__=="__main__":
    run()
