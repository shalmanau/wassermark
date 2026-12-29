"""S24-T. Mixed-alphabet volumes and two deterministic translation profiles."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from fractions import Fraction
from itertools import product, permutations
from math import prod
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from .drafts import HERE, dump


def volume(q,t=1):
    if t<0 or any(v<1 for v in q):
        raise ValueError("the alphabets must be nonempty")
    coeff = [1]+[0]*t
    for v in q:
        for i in range(t,0,-1):
            coeff[i] += (v-1)*coeff[i-1]
    return sum(coeff)


def matching(edges):
    """Return original row indices of one maximum matching, keeping parallel edges."""
    by_left = defaultdict(list)
    for i,(l,r) in enumerate(edges):
        by_left[l].append((r,i))
    owners = {}
    def augment(l,seen):
        for r,i in by_left[l]:
            if r in seen:
                continue
            seen.add(r)
            if r not in owners or augment(owners[r][0],seen):
                owners[r] = (l,i)
                return True
        return False
    for l in by_left:
        augment(l,set())
    return sorted(j for _,j in owners.values())


def capacity(q):
    """Special case of (3) at level 0.1%, where the greedy bound suffices."""
    v = volume(q)
    if volume(q,2)>1000*v:
        raise ValueError("the exact integer packing might constrain this case")
    size = prod(q)
    return dict(q=q,Q=size,V=v,mean=size/(1000*v),
                success={b:min(1.,size/(1000*v*(1<<b))) for b in (0,4,8)})


def direct_lp(sets,family):
    """Full fractional packing by independent enumeration of all input/output pairs."""
    inputs = list(product(*(range(len(os)) for os in sets)))
    outputs = product(*(sorted(set().union(*os)) for os in sets))
    rows = []
    for y in outputs:
        rows.append([sum(1<<i for i,z in enumerate(x) if y[i] not in sets[i][z]) in family
                     for x in inputs])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected",category=OptimizeWarning)
        res = linprog(-np.ones(len(inputs)),A_ub=np.asarray(rows),b_ub=np.ones(len(rows)),
                      method="highs",options={"threads":1})
    if not res.success:
        raise ArithmeticError(res.message)
    return -float(res.fun)


def size(sets,t):
    """Maximal code by recursive clique search on tiny examples."""
    vertices = list(product(*sets))
    edges = [sum(1<<j for j,y in enumerate(vertices) if
                 sum(a.isdisjoint(b) for a,b in zip(x,y,strict=True))>2*t)
             for x in vertices]
    @lru_cache(maxsize=None)
    def recurse(mask):
        best = 0
        while mask.bit_count()>best:
            chosen = mask&-mask
            mask ^= chosen
            best = max(best,1+recurse(mask&edges[chosen.bit_length()-1]))
        return best
    return recurse((1<<len(edges))-1)


def check_mixture():
    """Exhaust code-size choice, matching words' permutations and message assignments."""
    q = (2,3,2)
    alpha = Fraction(2,3)
    words = list(product(*(range(b) for b in q)))
    k = size([[{j} for j in range(a)] for a in q],1)
    assert k==2
    target = min(Fraction(k),alpha*prod(q)/volume(q))
    assert target==Fraction(8,5)
    freq = defaultdict(Fraction)
    success = [Fraction(),Fraction()]
    for length,p in ((1,2-target),(2,target-1)):
        assignment = list(permutations(range(2),length))
        permutes = list(product(*(permutations(range(a)) for a in q)))
        for permute in permutes:
            for labels in assignment:
                weight = p/(len(assignment)*len(permutes))
                centers = [tuple(s[i] for s in permute) for i in range(length)]
                for label in labels:
                    success[label] += weight
                for y in words:
                    hit = [j for j,x in enumerate(centers) if
                           sum(a!=b for a,b in zip(x,y,strict=True))<=1]
                    assert len(hit)<=1
                    freq[y] += len(hit)*weight
    assert set(freq.values())=={alpha} and sum(success)==target and success[0]==success[1]
    return dict(letters=q,A=k,mean=str(target),worst=str(max(freq.values())),each=str(success[0]))


def verify():
    rng = np.random.default_rng(624557)
    errors = []
    cases = 0
    families = ({0},{0,1,2,4},{0,1,2,3,4},{0,1,4,5},{0,1,2,3,4,5,6,7})
    for _ in range(12):
        def relation():
            rows = []
            for _ in range(3):
                mask = int(rng.integers(1,8))
                rows.append({j for j in range(3) if mask>>j&1})
            return rows
        sets = [relation() for _ in range(3)]
        theta = [direct_lp([v],{0}) for v in sets]
        for family in families:
            denom = sum(prod(t-1 for i,t in enumerate(theta) if s>>i&1) for s in family)
            errors.append(abs(prod(theta)/denom-direct_lp(sets,family)))
    assert max(errors)<1e-8
    for _ in range(32):
        rows = [rng.integers(3,size=(3,2)).tolist() for _ in range(3)]
        preimages = [[{x,3+y,6+i} for i,(x,y) in enumerate(edges)] for edges in rows]
        simple = [[{i} for i in matching(edges)] for edges in rows]
        for t in (0,1):
            assert size(preimages,t)==size(simple,t)
            cases += 1
    result = dict(linear=len(errors),max_error=max(errors),integer=cases,mixture=check_mixture())
    dump(HERE/"t_checks.json",result)
    return result


if __name__=="__main__":
    print(verify())
