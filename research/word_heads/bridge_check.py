"""S32b. Independent exact reconstruction of edits for all short synthetic grids."""
from itertools import product
from pathlib import Path
import json

from wassermark.word_heads import Certificate
from .bridge import certify
from .check_relaxation import Probe,direct,tail


def represented(reader,x):
    table=reader.table
    n,s=direct(table,x)
    clean=tail(n,s)
    deletion=substitution=insertion=clean
    for i in range(len(x)+1):
        a,b=x[:i],x[i:]
        if b:
            deletion=max(deletion,1. if len(x)==7 else tail(*direct(table,a+b[1:])))
        # A present type on the right permits exact reconstruction of
        # the previous transition. The third type is never represented.
        for k in {v[0] for v in b}|{2}:
            z=a+((k,False),)
            insertion=max(insertion,tail(*direct(table,z+b,i,bridges=(k!=2))))
            if b:
                substitution=max(substitution,tail(*direct(table,z+b[1:],i,bridges=(k!=2))))
    return Certificate(len(x)+1,n,s,clean,deletion,substitution,insertion)


def run():
    report=[]
    for seed in (634911,634921):
        h=Probe(seed)
        for extend in (False,True):
            n=tighter=0
            for y in product(((0,False),(1,False),(0,True),(1,True)),repeat=7):
                x=y+(y[:1] if extend else ())
                direct_bound=represented(h,x)
                fast=certify(h,x)
                one=certify(h,x,1)
                old=h.certify(x)
                if fast!=direct_bound:
                    raise ValueError((seed,x,direct_bound,fast))
                assert fast.deletion==one.deletion==old.deletion
                assert fast.insertion<=one.insertion<=old.insertion
                assert fast.substitution<=one.substitution<=old.substitution
                n+=1
                tighter+=int(fast.worst<old.worst)
            r=dict(seed=seed,words=8+int(extend),tested=n,errors=0,tighter=tighter)
            report.append(r)
            print(r,flush=True)
    Path(__file__).with_name("bridge_check.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    run()
