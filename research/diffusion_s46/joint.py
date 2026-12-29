"""S46-J. A finite-rank sampler with per-outcome dominance at one threshold."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, localcontext
from fractions import Fraction as F
import math
from random import Random

import numpy as np

from research.optimal_local.coupling import threshold_plan


def _chance(rng: Random, p: F):
    if not 0 <= p <= 1:
        raise ArithmeticError("invalid probability")
    return p == 1 or (p > 0 and rng.randrange(p.denominator)<p.numerator)


def _upper_bound(q: F, beta: F, precision: int) -> F:
    """Rational upper enclosure of q*(1-beta**(1/q))."""
    if beta == 0:
        return q
    if beta == 1:
        return F(0)
    if q.numerator==1 and q.denominator<=64:
        return q*(1-beta**q.denominator)
    # Downward division with a negative numerator and positive denominator.
    # Decimal ln and exp themselves round to nearest, hence the extra steps.
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUND_FLOOR
        b = Decimal(beta.numerator)/Decimal(beta.denominator)
        p = Decimal(q.numerator)/Decimal(q.denominator)
        logpower = b.ln().next_minus()/p
        if logpower < -4*precision:
            return q
        lower = max(Decimal(0),logpower.exp().next_minus())
        return q*(1-F(lower))


def _prefix(values):
    total = F(0)
    for x in values:
        total += x
        yield total


def _fill(lo,hi,target):
    """Raise a common clipped level, starting at the lower bounds."""
    remaining = target-sum(lo)
    if remaining < 0:
        raise ArithmeticError("infeasible target")
    if remaining==0:
        return tuple(lo)
    events = sorted([(a,1) for a in lo]+[(b,-1) for b in hi])
    depth = 0
    prev = F(0)
    for level,delta in events:
        if depth and (level-prev)*depth >= remaining:
            level = prev+remaining/depth
            return tuple(min(b,max(level,a)) for a,b in zip(lo,hi,strict=True))
        remaining -= depth*(level-prev)
        depth += delta
        prev = level
    raise ArithmeticError("target exceeds available mass")


def _transport(masses, target):
    """Hardy-Littlewood-Pólya swaps. Arrays of rank and label weights sorted downward."""
    slots, swaps = [],[]
    pool = list(zip(masses,range(len(masses)),strict=True))
    for value in target:
        j = next((h for h,(v,_) in enumerate(pool) if v <= value),None)
        if j is None or j==0 and pool[j][0]!=value:
            raise ArithmeticError("not majorized")
        if pool[j][0]==value:
            slots.append(pool.pop(j)[1])
        else:
            a,i = pool[j-1]
            b,k = pool[j]
            swaps.append((i,k,(value-b)/(a-b)))
            slots.append(i)
            pool[j-1:j+1] = [(a+b-value,k)]
    return tuple(slots),tuple(swaps)


@dataclass(frozen=True)
class Plan:
    q: tuple
    beta: F
    labels: tuple
    success: tuple
    masses: tuple
    acceptance: tuple
    slots: tuple
    swaps: tuple

    def audit(self):
        """Check exact marginal probabilities and the positions with fallback mass."""
        values = list(self.masses)
        residual = [q-s for q,s in zip(self.q,self.success,strict=True)]
        first_partial = next((i for i,p in enumerate(self.acceptance) if p<1),len(values))
        # Track the chance of being assigned a partial or discarded slot.
        unseen = [F(i>=first_partial) for i in range(len(values))]
        for i,j,p in self.swaps:
            for vec in (values,unseen):
                a,b = vec[i],vec[j]
                vec[i],vec[j] = p*a+(1-p)*b,(1-p)*a+p*b
        for label,slot in zip(self.labels,self.slots,strict=True):
            if values[slot] != self.success[label]:
                raise ArithmeticError("wrong class success mass")
            if residual[label] and self.beta<1 and unseen[slot]:
                raise ArithmeticError("fallback could yield an uncounted success")
        if sum(residual)+sum(self.masses)!=1 or min(residual)<0:
            raise ArithmeticError("wrong fallback mass")

    def assign(self,rng):
        slots = list(range(len(self.labels)))
        for i,j,p in self.swaps:
            if not _chance(rng,p):
                slots[i],slots[j] = slots[j],slots[i]
        order = [None]*len(slots)
        for label,slot in zip(self.labels,self.slots,strict=True):
            order[slots[slot]] = label
        return order

    def choose(self,passes,rng):
        """passes[i] are independent Bernoulli(1-beta), not logit-dependent."""
        if len(passes)!=len(self.q):
            raise ValueError("one flag per class required")
        for label,accept in zip(self.assign(rng),self.acceptance,strict=True):
            if passes[label] and _chance(rng,accept):
                return label
        leftover = 1-sum(self.masses)
        if not leftover:
            raise ValueError("impossible flags at this threshold")
        for i,(q,s) in enumerate(zip(self.q,self.success,strict=True)):
            if _chance(rng,(q-s)/leftover):
                return i
            leftover -= q-s
        raise ArithmeticError("residual did not sum to one")


def exact_plan(q, beta, relevant=None):
    """Normalize input masses exactly. Threshold is the probability of failing a flag."""
    def rational(x):
        return F(x.item()) if isinstance(x,np.generic) else F(x)
    raw = tuple(rational(x) for x in q)
    beta = rational(beta)
    if not raw or min(raw)<0 or not sum(raw)>0 or not 0<=beta<=1:
        raise ValueError("invalid input")
    total = sum(raw)
    q = tuple(v/total for v in raw)
    mask = tuple(relevant) if relevant is not None else (True,)*len(q)
    if len(mask)!=len(q):
        raise ValueError("one mask per class required")
    labels = tuple(sorted((i for i,s in enumerate(mask) if s and q[i]),key=lambda i:-q[i]))
    weights = tuple(q[i] for i in labels)
    limits = tuple(1-beta**(i+1) for i in range(len(labels)))
    deficit = max([F(0)]+[p-f for p,f in zip(_prefix(weights),limits,strict=True)])
    target = sum(weights)-deficit
    # The upper enclosure converges to the exact EXP success mass. A proper
    # prefix is slack for positive beta<1. The full uniform case is rational.
    for precision in (36,72,144,288,576,1152):
        lo = [_upper_bound(p,beta,precision) for p in weights]
        for j in range(len(lo)-2,-1,-1):
            lo[j] = max(lo[j],lo[j+1])
        if sum(lo)<=target and all(t<=s for t,s in zip(_prefix(lo),limits,strict=True)):
            break
    else:
        raise ArithmeticError("could not certify power at the configured precision")
    selected = _fill(lo,weights,target)
    success = [F(0)]*len(q)
    for i,v in zip(labels,selected,strict=True):
        success[i] = v
    masses, acceptance = [],[]
    prior = F(0)
    for limit in limits:
        mass = min(limit,target)-min(prior,target)
        masses.append(mass)
        acceptance.append(mass/(limit-prior) if limit>prior else F(0))
        prior = limit
    slots,swaps = _transport(masses,selected)
    plan = Plan(q,beta,labels,tuple(success),tuple(masses),tuple(acceptance),slots,swaps)
    plan.audit()
    return plan


def _fill_float(lo,hi,target):
    changes = np.concatenate((lo,hi))
    order = np.argsort(changes,kind="stable")
    levels = changes[order]
    depth = np.cumsum(np.where(order<len(lo),1.,-1.))
    spent = np.cumsum(depth[:-1]*np.diff(levels))
    amount = max(0.,float(target-lo.sum()))
    if amount==0.:
        return lo.copy()
    i = int(np.searchsorted(spent,amount))
    if i==len(spent):
        return hi.copy()
    if depth[i]<1:
        raise ArithmeticError("numerical interpolation failed")
    level = levels[i]+(amount-(spent[i-1] if i>0 else 0.))/depth[i]
    return np.clip(level,lo,hi)


def success(q,beta,relevant=None):
    """Fast floating approximation for diagnostics. Use exact_plan for a writer."""
    q = np.asarray(q,dtype=float)
    if q.ndim!=1 or not q.size or not np.isfinite(q).all() or q.min()<0 or q.sum()<=0 or not 0<=beta<=1:
        raise ValueError("invalid input")
    q = q/q.sum()
    mask = np.ones_like(q,dtype=bool) if relevant is None else np.asarray(relevant,dtype=bool)
    if mask.shape!=q.shape:
        raise ValueError("one mask per class required")
    order = np.flatnonzero(mask & (q>0))
    order = order[np.argsort(-q[order],kind="stable")]
    p = q[order]
    if not p.size or beta==1:
        return np.zeros_like(q)
    if beta==0:
        return q*mask
    logb = math.log(beta)
    with np.errstate(over="ignore"):
        lo = p*(-np.expm1(logb/p))
    tails = np.r_[np.cumsum(p[::-1])[::-1],0.]
    target = float(np.min(tails-np.expm1(logb*np.arange(1+len(p)))))
    out = np.zeros_like(q)
    out[order] = _fill_float(lo,p,target)
    return out


def previous(q,beta):
    """Class-specific success probabilities (joint masses) of the original S15."""
    p = threshold_plan(q,beta)
    first = np.zeros(len(q))
    first[0] = 1.
    for i,j,keep in p.swaps:
        a,b = first[i],first[j]
        first[i],first[j] = keep*a+(1-keep)*b,(1-keep)*a+keep*b
    # In S15 a failed trial always chooses rank zero. Its failure probability
    # is independent of the random permutation because all flags are iid.
    loss = p.masses[0]-(1.-beta)
    return p.expected()-loss*first[p.positions]
