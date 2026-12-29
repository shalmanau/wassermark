"""S15. Numerical controls for fresh iid uniform candidate scores."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.special import digamma

TAUS = (1.6,2.,2.3)
CONTINUOUS_LIMIT = .01425777


def distribution(q):
    p = np.asarray(q,dtype=float)
    if p.ndim!=1 or not p.size or np.any(~np.isfinite(p)) or np.any(p<=0):
        raise ValueError("use a nonempty vector of positive finite group masses")
    if not math.isclose(p.sum(),1.,rel_tol=1.e-10):
        raise ValueError("group law must be normalized")
    return p/p.sum()


def _deficiency(sorted_q,beta):
    # S_k + beta**k - 1 = beta**k - sum_{j>k} q_j
    tail = np.r_[np.cumsum(sorted_q[::-1])[-2::-1],0.]
    k = np.arange(1,len(sorted_q)+1)
    return (beta[...,None]**k - tail).max(axis=-1)


def tails(q,beta):
    """Standard and optimal tail probabilities for each threshold."""
    p = distribution(q)
    beta = np.asarray(beta,dtype=float)
    if np.any(~np.isfinite(beta)) or np.any((beta<=0)|(beta>=1)):
        raise ValueError("thresholds must be strictly between zero and one")
    standard = -np.expm1(np.log(beta)[...,None]/p) @ p
    best = 1.-_deficiency(np.sort(p)[::-1],beta)
    return standard,best


def extremal(n,beta):
    """Exact maximizer for alphabet size n at a fixed beta."""
    if type(n) is not int or n<1 or not 0<beta<1:
        raise ValueError("invalid alphabet size or threshold")
    q = (1.-beta)*beta**np.arange(n)
    q[0] += beta**n
    return q


@dataclass(frozen=True)
class Plan:
    beta: float
    h: int
    probability: float
    masses: np.ndarray
    positions: np.ndarray
    swaps: tuple[tuple[int,int,float],...]

    def expected(self):
        """Propagate means only. This is a check, never used for selecting."""
        v = self.masses.copy()
        for i,j,keep in self.swaps:
            a,b = v[i],v[j]
            v[i] = keep*a+(1-keep)*b
            v[j] = (1-keep)*a+keep*b
        return v[self.positions]

    def assign(self,rng):
        """Sample rank -> class, independently of the uniforms."""
        indices = np.arange(len(self.positions))
        for i,j,keep in self.swaps:
            if rng.random() >= keep:
                indices[i],indices[j] = indices[j],indices[i]
        result = np.empty_like(indices)
        result[indices[self.positions]] = np.arange(len(indices))
        return result

    def choose(self,uniforms,rng):
        order = self.assign(rng)
        for j in range(self.h-1):
            if uniforms[order[j]] > self.beta:
                return order[j]
        if uniforms[order[self.h-1]] > self.beta and rng.random()<self.probability:
            return order[self.h-1]
        return order[0]


def threshold_plan(q,beta):
    """Hardy-Littlewood-Pólya reduction. The simple list version costs O(n²)."""
    if not 0<beta<1:
        raise ValueError("invalid threshold")
    q = distribution(q)
    n = len(q)
    order = np.argsort(-q,kind="stable")
    d = _deficiency(q[order],np.asarray(beta)).item()
    powers = beta**np.arange(n+1)
    h = int(np.flatnonzero(powers[1:]<=d)[0])+1
    r = np.zeros(n)
    if h==1:
        r[0],last = 1.,1.
    else:
        r[:h-1] = (1.-beta)*powers[:h-1]
        r[0] += d
        r[h-1] = powers[h-1]-d
        last = np.clip(r[h-1]/((1-beta)*powers[h-1]),0.,1.).item()
    positions,swaps = np.empty(n,dtype=int),[]
    pool = list(zip(r,range(n),strict=True))
    for label in order:
        v = q[label]
        j = next((k for k,(a,_) in enumerate(pool) if a<=v),len(pool)-1)
        if j==0 or abs(pool[j][0]-v)<1.e-15:
            mass,i = pool.pop(j)
            if abs(mass-v)>2.e-13:
                raise ArithmeticError("lost majorization due to finite precision")
            positions[label]=i
        else:
            a,i = pool[j-1]
            b,k = pool[j]
            keep = float(np.clip((v-b)/(a-b),0.,1.))
            swaps.append((i,k,keep))
            positions[label]=i
            pool[j-1:j+1] = [(a+b-v,k)]
    plan = Plan(beta,h,last,r,positions,tuple(swaps))
    if not np.allclose(plan.expected(),q,rtol=0.,atol=3.e-13):
        raise ArithmeticError("sampler would not preserve the requested law")
    return plan


@lru_cache(maxsize=256)
def _gauss(n):
    x,w = np.polynomial.legendre.leggauss((n+1)//2)
    return (x+1.)/2,w/2


def gumbel_mean(q):
    p = distribution(q)
    return np.euler_gamma + np.dot(p,digamma(1.+1./p))


def fisher_dual(q,log_c):
    """Mean upper bound and exact polynomial integral of the selection probabilities."""
    p = distribution(q)
    x,w = _gauss(len(p))
    log_c = np.asarray(log_c,dtype=float)
    if p.shape!=log_c.shape or not np.isfinite(log_c).all():
        raise ValueError("expected one finite intercept per class")
    log_c = log_c-log_c.max()
    c = np.exp(log_c)
    log_full = np.log1p(-np.outer(x,c))
    log_prod = log_full.sum(axis=1)
    mean = -np.dot(w,np.expm1(log_prod)/x) - p @ log_c
    chosen = c*(w @ np.exp(log_prod[:,None]-log_full))
    return float(mean),chosen


def discrete_dual(q,table,shifts):
    """Exact finite-support maximum at proposed intercepts, up to float arithmetic."""
    q = distribution(q)
    table = np.sort(np.asarray(table,dtype=float))
    shifts = np.asarray(shifts,dtype=float)
    if shifts.shape!=q.shape or table.ndim!=1 or not len(table):
        raise ValueError("invalid table and shifts")
    size = len(table)
    # Starting with a count of one for each variable, accumulate the log
    # increments log(k)-log(k-1). The CDF stays zero until all counts >=1.
    values = (table[None,:]+shifts[:,None]).ravel()
    order = np.argsort(values,kind="stable")
    increments = np.r_[0.,np.diff(np.log(np.arange(1,size+1)))]
    log_cdf = np.cumsum(increments[order%size])-len(q)*np.log(size)
    xs = values[order]
    start = np.searchsorted(xs,table[0]+shifts.max(),side="left")
    # Ties have zero width. The last of a tied block has the right CDF.
    expected = xs[-1] - np.diff(xs[start:]) @ np.exp(log_cdf[start:-1])
    return float(expected-q@shifts)


def slot(q,table):
    """Components for the predeclared average over group laws."""
    p = distribution(q)
    table = np.asarray(table,dtype=float)
    if np.any(np.diff(table)<0) or table.std()<=0:
        raise ValueError("use a nonconstant increasing table")
    n = len(table)
    beta = np.arange(1,n)/n
    gt,ot = tails(p,beta)
    sure = np.r_[1.,gt,0.]
    g_pmf = -np.diff(sure)
    envelope = np.diff(np.r_[0.,ot[::-1],1.])
    mean = gumbel_mean(p)
    g_disc = float(g_pmf@table)
    best_disc = float(table[0]+ot@np.diff(table))
    best_cont = mean+CONTINUOUS_LIMIT
    for tau in TAUS:
        v = np.log(-np.expm1(-tau*p))
        best_cont = min(best_cont,fisher_dual(p,v)[0])
        shifts = np.maximum(16.*(v-v.max()),table[0]-table[-1])
        best_disc = min(best_disc,discrete_dual(p,table,shifts))
    if best_disc < g_disc-1.e-9 or best_cont < mean-1.e-9:
        raise ArithmeticError("a dual bound is below a feasible value")
    return dict(n=len(p),a=float(p.max()),continuous=mean-1.,
                continuous_extra=max(0.,best_cont-mean),g_pmf=g_pmf,envelope=envelope,
                g_tail=gt,opt_tail=ot,
                discrete=(g_disc-table.mean())/table.std(),
                discrete_extra=max(0.,best_disc-g_disc)/table.std())
