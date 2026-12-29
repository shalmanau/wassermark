"""Finite check of S23b block separation, without the text pipeline or its keys."""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations, permutations, product
import json
from math import comb, factorial, perm
from pathlib import Path

Q = 161
ALPHA = Fraction(1,1000)
P = (0,0,79,53,37,31,23,23,23)
K = (0,0,3,5,7,9,11,13,16)
THRESHOLD = (0,0,4,*K[3:])
INITIAL = {
    2:("01","01"),
    3:("120","201"),
    4:("1032","1023"),
    5:("42310","12043"),
    6:("041235","342510"),
    7:("1462053","0132645"),
    8:("72143506","12560437"),
}

BLOCKS = {
    2:("01","01"),
    3:("120","201"),
    4:("0123","0123"),
    5:("24013","13240"),
    6:("031452","540132"),
    7:("4615320","6205314"),
    8:("64752103","34702156"),
}


def size(n):
    return sum(256**j for j in range(n+1))


def width(n,j,a):
    # n=8: extended RS [24,16] over F23 in systematic form.
    return 18 if n == 8 and 3*j+a < K[8] else P[n]


def intervals(n, order=BLOCKS):
    sigma = [tuple(range(n))] + [tuple(map(int,s)) for s in order[n]]
    result = [[None]*3 for _ in range(n)]
    for a,ranks in enumerate(sigma):
        assert sorted(ranks) == list(range(n))
        start = 0
        for r in range(n):
            j = ranks.index(r)
            end = start+width(n,j,a)
            result[j][a] = frozenset(range(start,end))
            start = end
        assert start <= Q
    return result


def weight(x,y):
    return sum(not left.isdisjoint(right) for left,right in zip(x,y,strict=True))


def overlap(n,m, order=BLOCKS):
    """Enumerate all embeddings and retain max weight of every r<=n rows."""
    assert n < m
    matrix = [[weight(a,b) for b in intervals(m,order)] for a in intervals(n,order)]
    best = [0]*(n+1)
    for assignment in permutations(range(m),n):
        matches = sorted((matrix[i][j] for i,j in enumerate(assignment)),reverse=True)
        s = 0
        for r,x in enumerate(matches,1):
            s += x
            best[r] = max(best[r],s)
    return best


def reproduce_search():
    """The original exploratory search used length 19 blocks at n=8 only."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    rng = np.random.default_rng(625219)
    prev = {2:np.tile(np.arange(2),(3,1))}
    attempts = {}
    for m in range(3,9):
        pm = 19 if m == 8 else P[m]
        for it in range(1,5001):
            candidate = np.array([np.arange(m),rng.permutation(m),rng.permutation(m)])
            for n,old in prev.items():
                pn = P[n]
                starts = np.maximum(np.arange(n)[:,None]*pn,np.arange(m)[None,:]*pm)
                ends = np.minimum((1+np.arange(n)[:,None])*pn,(1+np.arange(m)[None,:])*pm)
                common = starts < ends
                w = sum(common[u[:,None],v].astype(int) for u,v in zip(old,candidate,strict=True))
                score = int(w[linear_sum_assignment(w,maximize=True)].sum())
                if score >= THRESHOLD[m]:
                    break
            else:
                break
        else:
            raise ArithmeticError("No compatible order")
        assert tuple("".join(map(str,row)) for row in candidate[1:]) == INITIAL[m]
        attempts[m] = it
        prev[m] = candidate
    return attempts

def max_common(n,m):
    """Sufficient profile-independent common-cell cut under errors and losses."""
    if THRESHOLD[m] > 3*n:
        return 3*n
    if n == 2 and m == 3:
        return 4
    return (K[n]+K[m]-1)//2


def reproduce_stronger():
    """Search via maximum assignment, checked separately by enumeration."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    def bounds(n, order):
        blocks = intervals(n, order)
        lo = np.array([[min(v) for v in group] for group in blocks])
        hi = np.array([[max(v)+1 for v in group] for group in blocks])
        return lo,hi

    rng = np.random.default_rng(625220)
    prev = {n:bounds(n,BLOCKS) for n in (2,3)}
    iterations = {}
    for m in range(4,9):
        for it in range(1,50001):
            s = tuple("".join(map(str,rng.permutation(m))) for _ in range(2))
            u,v = bounds(m,{m:s})
            for n,(x,y) in prev.items():
                lo,hi = np.maximum(x[:,None,:],u[None,:,:]),np.minimum(y[:,None,:],v[None,:,:])
                w = (lo < hi).sum(axis=-1)
                if int(w[linear_sum_assignment(w,maximize=True)].sum()) > max_common(n,m):
                    break
            else:
                break
        else:
            raise ArithmeticError("No compatible order")
        assert BLOCKS[m] == s
        iterations[m] = it
        prev[m] = u,v
    return iterations



def risk(n,s,errors):
    """All n! assignments, all message lengths, and all t-subsets of s observations."""
    t = s-errors
    u,v = divmod(t,n)
    return Fraction(factorial(n)*size(n)*comb(s,t),perm(Q,n)**u*perm(Q,v))


def menu(r,s,overlaps):
    """Maximum sum of sufficient radii, with all sizes kept and no post-key selection."""
    choices = [n for n in BLOCKS if n >= r and THRESHOLD[n] <= s <= 3*n]
    if not choices:
        return None
    caps = {n:min((s-K[n])//2,s-THRESHOLD[n]) for n in choices}
    for n in choices:
        while caps[n] and risk(n,s,caps[n]) > ALPHA:
            caps[n] -= 1
        assert risk(n,s,caps[n]) <= ALPHA
    allowed = []
    for counts in product(*(range(caps[n]+1) for n in choices)):
        x = dict(zip(choices,counts,strict=True))
        if any(s-x[n]-x[m] <= overlaps[n,m][r] for n,m in combinations(choices,2)):
            continue
        p = sum(risk(n,s,x[n]) for n in choices)
        if p <= ALPHA:
            allowed.append((counts,p))
    assert allowed and any(sum(row)==0 for row,_ in allowed)
    def preference(choice):
        row,_ = choice
        deficit = max(caps[n]-e for n,e in zip(choices,row,strict=True))
        return sum(row),-deficit,row
    winner,total = max(allowed,key=preference)
    best = [max(row[i] for row,_ in allowed) for i in range(len(choices))]
    return dict(observed_rows=r,observed_cells=s,n=choices,fixed=list(caps.values()),
                individual=best,auto=list(winner),total=float(total),
                loss_only=float(sum(risk(n,s,0) for n in choices)))


def determinant_histogram(finite):
    """Count Vandermonde determinants mod 23 for all finite coordinate subsets."""
    hist = [0]*23
    def visit(selected, first, det):
        if len(selected) == finite:
            hist[det] += 1
            return
        for z in range(first,23-(finite-len(selected))+1):
            v = det
            for y in selected:
                v = v*(z-y)%23
            visit((*selected,z),z+1,v)
    visit((),0,1)
    assert sum(hist) == comb(23,finite) and hist[0] == 0
    return hist


def run():
    attempts = reproduce_search()
    for n in BLOCKS:
        assert 3*n <= P[n] + int(n==8)
        assert size(n) <= (18 if n==8 else P[n])**K[n]
    stronger_attempts = reproduce_stronger()
    def verify(order):
        overlaps = {(n,m):overlap(n,m,order) for n,m in combinations(order,2)}
        assert all(v[-1] < THRESHOLD[m] for (_,m),v in overlaps.items())
        menus = [plan for r in range(2,9) for s in range(max(4,r),3*r+1)
                 if (plan:=menu(r,s,overlaps)) is not None]
        if order == BLOCKS:
            assert all(v[-1] <= max_common(n,m) for (n,m),v in overlaps.items())
            for row in menus:
                expected = list(row["fixed"])
                if row["observed_rows"] == 2 and row["observed_cells"] == 5:
                    expected[0] = 0
                assert row["auto"] == expected
        return dict(start8=[[min(v) for v in group] for group in intervals(8,order)],
                    overlap={f"{n}/{m}":row[1:] for (n,m),row in overlaps.items()},
                    max_risk=max(x["total"] for x in menus),
                    max_loss_only=max(x["loss_only"] for x in menus),menus=menus)
    fixed = {n:float(risk(n,THRESHOLD[n],0)) for n in BLOCKS}
    return dict(search_attempts=attempts, improvement_attempts=stronger_attempts,
                determinants8={n:determinant_histogram(n) for n in (15,16)},
                threshold=THRESHOLD[2:],single=fixed,initial=verify(INITIAL),**verify(BLOCKS))


if __name__ == "__main__":
    data = run()
    Path(__file__).with_name("blocks_proof.json").write_text(json.dumps(data,indent=2)+"\n")
    print(data["search_attempts"],data["max_risk"],data["max_loss_only"])
    for row in data["menus"]:
        print(row["observed_rows"],row["observed_cells"],row["n"],row["fixed"],row["auto"])
