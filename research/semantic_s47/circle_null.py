"""Rayleigh tails via Kluyver + explicit bounds on exact-arithmetic discretization."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
from scipy.special import j0,j1,roots_legendre
from scipy.optimize import brentq

ALPHAS = (.01,.001)
COUNTS = 262144
HERE = Path(__file__).resolve().parent


class Tail:
    def __init__(self, n, order=22, h=.5, cutoff=None):
        if not 5<=n<=12:
            raise ValueError("The study covers 5 to 12 segments")
        self.n = n
        self.order = order
        self.T = cutoff or {5:4096,6:1024,7:512,8:256}.get(n,128)
        nodes, weights = roots_legendre(order)
        grid = np.arange(0., self.T, h)
        if not math.isclose(len(grid)*h, self.T, rel_tol=1e-12):
            raise ValueError("Cutoff must be a multiple of the panel width")
        self.x = (grid[:,None] + .5*h*(nodes+1)).reshape(-1)
        self.w = np.tile(.5*h*weights,len(grid))*j0(self.x)**n
        self.err = (self.T*math.factorial(order)**4 /
                    ((2*order+1)*math.factorial(2*order)**3))*h**(2*order)
        self.guard = 1e-10  # roundoff precaution, not a certified interval bound

    def tail_bound(self,r):
        n = self.n
        a = 1.-3./(4*(r*self.T)**2)
        if r<=0 or a<=0:
            raise ValueError("r too small for this estimate")
        return (math.sqrt(r/a) * (2/math.pi)**((n+1)/2)
                * self.T**(-(n-1)/2) * 2/(n-1))

    def raw(self,r):
        return 1. - r*(j1(r*self.x) @ self.w)

    def gl_bound(self,r):
        return r*self.err*(r+self.n)**(2*self.order)

    def high(self,r):
        return self.raw(r)+self.tail_bound(r)+self.gl_bound(r)+self.guard

    def critical(self,alpha):
        root = brentq(lambda r:self.high(r)-alpha,self.n/3,self.n,xtol=1e-12)
        r = min(self.n,root+1e-8)
        if self.high(r)>alpha:
            raise ArithmeticError("Threshold rounding direction")
        return dict(radius=r, raw=self.raw(r), tail_error=self.tail_bound(r),
                    gl_error=self.gl_bound(r), guard=self.guard)


def calibration(sizes=range(5,13), draws=COUNTS):
    rng = np.random.default_rng(470030)
    results = {}
    for n in sizes:
        cost = Tail(n)
        row = {str(a):cost.critical(a) for a in ALPHAS}
        check = Tail(n, order=24, h=.5, cutoff=2*cost.T)
        for entry in row.values():
            entry["backup"] = check.raw(entry["radius"])
            delta = abs(entry["raw"]-entry["backup"])
            if delta > 2*(entry["gl_error"]+entry["tail_error"]+entry["guard"]):
                raise ArithmeticError("Instability in numerical integration")
        samples = []
        for pos in range(0,draws,8192):
            z = rng.uniform(0., 2*math.pi, (min(8192,draws-pos),n))
            samples.append(np.hypot(np.cos(z).sum(axis=1),np.sin(z).sum(axis=1)))
        r = np.concatenate(samples)
        for a in ALPHAS:
            entry = row[str(a)]
            k = int((r>=entry["radius"]).sum())
            entry["null_above"] = k
            entry["simulation_z"] = (k-a*draws)/math.sqrt(a*(1-a)*draws)
            if abs(entry["simulation_z"]) > 5:
                raise ArithmeticError("Investigate mismatch with an independent null")
        print(n,[(round(e["radius"],5),e["null_above"]) for e in row.values()],flush=True)
        results[str(n)] = row
    return dict(n_trials=draws,seed=470030,thresholds=results)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path, default=HERE/"circle_null.json")
    args = cli.parse_args()
    args.out.write_text(json.dumps(calibration(),indent=2)+"\n")
