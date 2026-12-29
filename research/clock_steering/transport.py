"""S54. Local gradients and entropy-regularized transport of active head masses.

The proposal has no access to the realized random table. All prior exposures
are to the mass distribution actually used for that previous decision. A
counterfactual replay must therefore record p, not its one-step alternative q.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import brentq

from wassermark.pivot_sampling import pools

K = np.arange(1., 33.)
CAP = .02


def score(p, history):
    return float((history*p[:,None] / (K*(1.+p[:,None]*K))).sum())


def gradient(p, history):
    return (history/(K * (1.+p[:,None]*K)**2)).sum(axis=1)


def divergence(p, q):
    """Generalized KL, stable near equality, for positive masses only."""
    t = (q-p)/p
    return max(0., float(np.dot(p, (1+t)*np.log1p(t)-t)))


def normalized(p, v):
    """Project onto preserved mass with componentwise likelihood ratio bounds."""
    shift = float(p.sum() / np.dot(p,v))
    y = v*shift
    if y.min()>=.5 and y.max()<=2.:
        return p*y
    # The dual variable is expressed on the log scale for very tiny p.
    logv = np.log(v)
    def ratio(a):
        return np.exp(np.clip(logv+a, -math.log(2.), math.log(2.)))
    total = p.sum()
    def f(a):
        return np.dot(p, ratio(a))-total
    a = brentq(f,-1.-float(logv.max()),1.-float(logv.min()),xtol=5.e-15)
    return p*ratio(a)


def proposal(p, direction, budget, eta=.25):
    """Capped exponential tilt with a hard KL limit."""
    if len(p)<2 or budget<=1e-14 or np.ptp(direction)<=1.e-14:
        return p.copy()
    if not ((p>0).all() and np.isfinite(p).all() and np.isfinite(direction).all()):
        raise ValueError("invalid active masses or gains")
    d = direction - direction.max()
    def at(x):
        return normalized(p,np.exp(np.maximum(-700.,x*d)))
    q = at(eta)
    if divergence(p,q)>budget:
        step = brentq(lambda x: divergence(p,at(x))-budget,0,eta,xtol=5.e-15)
        q = at(step)
    if abs(q.sum()-p.sum())>2.e-12 or not np.all((q>=p*(.5-1e-12)) & (q<=p*(2.+1e-12))):
        raise ArithmeticError("tilt bounds")
    if divergence(p,q)>budget+2.e-12:
        raise ArithmeticError("paid too much")
    return q


@dataclass
class Active:
    features: tuple
    p: np.ndarray
    history: np.ndarray
    groups: tuple
    repeat: np.ndarray

    def change(self, q, prob):
        out = np.asarray(prob,dtype=float).copy()
        for ids, ratio in zip(self.groups,q/self.p,strict=True):
            out[ids] *= ratio
        return out

    def evaluate(self, q):
        d = divergence(self.p, q)
        upper = float(gradient(self.p,self.history)@(q-self.p))
        gain = score(q,self.history)-score(self.p,self.history)
        if not upper-d-1.e-10<=gain<=upper+1.e-10:
            raise ArithmeticError("score sandwich")
        return np.asarray([d,gain,upper])


class Memory:
    def __init__(self):
        self.past = {}
        self.retired = set()

    def active(self, events, prob):
        groups, masses = pools(events, prob, self.retired)
        heads = tuple(k for k in groups if k is not None and len(k[1])==1)
        p = np.asarray([masses[k] for k in heads])
        hist = np.ones((len(heads),len(K)))
        prev = np.zeros(len(heads),dtype=bool)
        for i,k in enumerate(heads):
            if k in self.past:
                hist[i] = self.past[k]
                prev[i] = True
        return Active(heads,p,hist,tuple(groups[k] for k in heads),prev)

    def visit(self, row, chosen, masses):
        if chosen is not None:
            self.retired.add(chosen)
            self.past.pop(chosen,None)
        for k,r,p in zip(row.features,row.history,masses,strict=True):
            if k!=chosen:
                self.past[k]=r/(1.+K*p)


def strategy(active, budget, name):
    p, history = active.p, active.history
    limit = min(budget, CAP*float(p.sum()))
    if name=="steer":
        return proposal(p,gradient(p,history),limit)
    if name=="fresh":
        return proposal(p,gradient(p,np.ones_like(history)),limit)
    if name in ("temp","matched"):
        # In the matched comparison, flatten as far as the uniform proposal.
        # If a uniform proposal cannot spend the whole allowance, report the gap.
        return proposal(p,-np.log(p),limit,eta=.2 if name=="temp" else 1.)
    raise ValueError("unknown strategy")
