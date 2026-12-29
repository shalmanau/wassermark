"""Independent check of S32. Rebuild all observations without using the suffix recurrence.

Each slot is (head ID ∈ {0,1}, indicator that the word is a single token).
A new head may also be 2, standing for every absent type. Its own contribution
is relaxed to zero. A non-whole new word attains the largest possible length.
"""
from functools import lru_cache
from itertools import product
from math import comb, inf, nextafter
from fractions import Fraction
from pathlib import Path
import json

import numpy as np

from wassermark.word_heads import Certificate, Head, HeadReader


@lru_cache(maxsize=None)
def tail(n, s):
    if s <= 0 or n <= 0:
        return 1.
    v = Fraction(sum(comb(n+s-1,i) for i in range(n)), 1 << (n+s-1))
    return min(1.,nextafter(float(v), inf))


class Probe(HeadReader):
    def __init__(self,seed):
        self.table = (np.random.default_rng(seed).geometric(.34,size=(3,11,5))-1).tolist()

    def z(self,h,shift=0):
        if h.next is None:
            return 0
        assert h.count+shift>=0
        return self.table[h.token][h.count+shift][h.next]

    def rows(self,a):
        used=[0,0,0]
        r=[]
        for i,(k,one) in enumerate(a):
            successor = (a[i+1][0] if i+1<len(a) else None) if one else k+3
            r.append(Head(k,used[k],successor,one))
            used[k]+=1
        return len(a)+1,r


def direct(table, seq, added=-2, bridges=False):
    """No prefix/suffix bookkeeping. Reconstruct token IDs and count occurrences."""
    used=[0,0,0]
    value=0
    for i,(k,one) in enumerate(seq):
        if i!=added and not (one and (i+1==len(seq) or (i+1==added and not bridges))):
            successor=seq[i+1][0] if one else k+3
            value+=table[k][used[k]][successor]
        used[k]+=1
    return len(seq)-int(seq[-1][1]),value


def enumerate_all(reader,x,bridges=False):
    table=reader.table
    n,s=direct(table,x)
    clean=tail(n,s)
    # true edits at the first (headless) word duplicate the first gap,
    # first removal or unchanged sequence. No additional slots needed.
    deletion=substitution=insertion=clean
    for i in range(len(x)+1):
        a,b=x[:i],x[i:]
        if b:
            deletion=max(deletion,1. if len(x)==7 else tail(*direct(table,a+b[1:])))
        for k in range(3):
            z=a+((k,False),)
            insertion=max(insertion,tail(*direct(table,z+b,i,bridges)))
            if b:
                substitution=max(substitution,tail(*direct(table,z+b[1:],i,bridges)))
    return Certificate(len(x)+1,n,s,clean,deletion,substitution,insertion)


def run():
    report=[]
    for seed in (634911,634921):
        h=Probe(seed)
        for extend in (False,True):
            n=0
            for y in product(((0,False),(1,False),(0,True),(1,True)),repeat=7):
                x=y+(y[:1] if extend else ())
                direct_bound=enumerate_all(h,x)
                fast=h.certify(x)
                if fast!=direct_bound:
                    raise ValueError((seed,x,direct_bound,fast))
                n+=1
            r=dict(seed=seed,words=8+int(extend),tested=n,errors=0)
            report.append(r)
            print(r,flush=True)
    Path(__file__).with_name("relaxation.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    run()
