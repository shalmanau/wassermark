"""Independent direct reconstruction for the S33 certificate, without suffix state."""
from functools import lru_cache
from fractions import Fraction
from itertools import product
from math import comb,inf,nextafter
from pathlib import Path
import json

import numpy as np

from wassermark.word_tracks import M,TrackReader,cutoffs
from wassermark.word_heads import Certificate

# Words with the same head but different inner chains are intentionally common.
WORDS={chr(97+i): (3+h,)+(7+h,)*(n-1)
       for i,(h,n) in enumerate(product((0,1),(1,2,3,5)))}
WORDS["z"]=(5,8,7,8,7)
# The unknown (inserted) word can have an arbitrary tail, even when its
# head is copied. A five-token representative maximizes all four size rules.
NEW=("d","h","z")


class Cells:
    def __init__(self):
        self.table=np.random.default_rng(635131).integers(
            M,size=(6,12,5,9),dtype=np.uint64).tolist()

    def starts(self,x):
        return x<6

    def ids(self,text):
        return [8]+[t for word in text.split()[1:] for t in WORDS[word]]

    def uniform(self,address,x):
        h,k,d=address
        assert 0<=k<12
        return (self.table[h][k][d][x]+.5)/M


class Toy(TrackReader):
    # Synthetic abstract rows only. Actual preprocessing is tested separately.
    def __init__(self,race,mode,scale):
        self.race=race
        self.rim=mode.startswith("rim")
        self.cap=int(mode[-1])
        self.scale=scale
        self.thresholds=cutoffs(scale)


@lru_cache(maxsize=16384)
def score(value,scale):
    # Compute each score by testing its defining inequality directly.
    q=1<<scale
    s=0
    left,right=M-value,M
    while left*q<=right*(q-1):
        left*=q
        right*=q-1
        s+=1
    return s


@lru_cache(maxsize=65536)
def direct_tail(n,s,scale):
    if n==0 or s==0:
        return 1.
    d=1<<scale
    N=n+s-1
    tail=Fraction(sum(comb(N,i)*(d-1)**(N-i) for i in range(n)),d**N)
    return min(nextafter(float(tail),inf),1.)


def observe(table,x,mode,scale,unknown=-1):
    """Retokenize the row sequence and its selected cells from scratch."""
    counts=[0]*6
    value=n=0
    for i,word in enumerate(x):
        row=WORDS[word]
        h=row[0]
        k=counts[h]
        counts[h]+=1
        # Construct all target tokens first. Derive the selected offsets
        # without calling TrackReader.rows or relying on any size formula.
        out=list(row[1:])
        if i+1<len(x):
            out.append(WORDS[x[i+1]][0])
        for d,t in enumerate(out):
            end=(t<6)
            if mode=="rim1" and not end:
                continue
            if mode=="rim3" and d>=2 and not end:
                continue
            if mode=="first1" and d:
                continue
            if mode=="first3" and d>=3:
                continue
            n+=1
            if i==unknown or (end and i+1==unknown):
                continue
            value+=score(table[h][k][d][t],scale)
    return n,value,direct_tail(n,value,scale)


def direct(reader,x,mode):
    table=reader.race.table
    scale=reader.scale
    n,s,p=observe(table,x,mode,scale)
    dels=ins=sub=p
    for i in range(len(x)+1):
        a,b=x[:i],x[i:]
        if b:
            dels=max(dels,1. if len(x)==7 else observe(table,a+b[1:],mode,scale)[2])
        for word in NEW:
            at=a+(word,)
            ins=max(ins,observe(table,at+b,mode,scale,i)[2])
            if b:
                sub=max(sub,observe(table,at+b[1:],mode,scale,i)[2])
    return Certificate(len(x)+1,n,s,p,dels,sub,ins)


def run():
    table=Cells()
    report=[]
    for mode,scale in product(("rim1","rim3","first1","first3"),(1,3)):
        u=Toy(table,mode,scale)
        nseq=nmods=0
        for pair in product("abcdefgh",repeat=2):
            for core in ("bffac","aefhag"):
                for x in (pair+tuple(core),tuple(core)+pair):
                    text="a "+" ".join(x)
                    ref=direct(u,x,mode)
                    obs=u.certify(text)
                    if obs!=ref or ref.clean!=u.detect(text):
                        raise ArithmeticError((x,mode,scale,ref,obs))
                    nseq+=1
                    nmods+=len(x)+3*(2*len(x)+1)
        report.append(dict(mode=mode,scale=scale,sequences=nseq,edits=nmods,errors=0))
        print(report[-1],flush=True)
    file=Path(__file__).with_name("review_check.json")
    file.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    run()
