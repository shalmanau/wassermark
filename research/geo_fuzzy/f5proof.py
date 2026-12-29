"""Check the S31-F5 cost and optimal coefficients with exact rational arithmetic."""
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from struct import pack
import sys

from wassermark import cities as c,balanced_cities as b
from . import active,balanced,exact,f5


def lower(mode):
    n,s,m,_=c.TABLES[mode]
    a,z=(2*m-1)//n,(2*m-1)//s
    missing=(2*m%(z+1)!=0)
    return min(Fraction((a+1)*(n-3),2),Fraction((z+1)*(s-3),2),
               Fraction(m-1-2*(a+z)+missing))


def costs(mode,rows):
    values=f5.unit_cost(mode,rows)
    return dict(neutral=active.display(values.ordinary),active=active.display(values.exposed),
                joint=active.display(values.joint),ratio=active.display(values.joint/values.ordinary),
                factors=[str(x) for x in values.factors])


def proof():
    result={}
    for mode,(n,s,m,_) in enumerate(c.TABLES):
        variants={}
        for name,profile in (("S29",c),("F4",b),("F4+",exact),("F5",f5)):
            variants[name]=costs(mode,[profile.positions(mode,j) for j in range(m)])
        rows,links,swaps=f5.code(mode)
        possible=set()
        digest=sha256()
        for word in rows:
            digest.update(pack("<4H",*word))
            for x,y in combinations(sorted(word),2):
                k=x*c.COUNT+y
                assert k not in possible
                possible.add(k)
        assert len(possible)==6*m
        risk=balanced.table(f5.Reader,mode)
        unit=f5.unit(mode)
        threshold=max(unit.factors)
        assert threshold==lower(mode)
        assert unit.joint/unit.ordinary<=Fraction(102,100)
        if mode:
            assert risk["same_mode"]==active.display(exact.lower(mode))
        peak=max(unit.joint/unit.ordinary*Fraction(v["ordinary"]["numerator"],v["ordinary"]["denominator"])
                 for v in risk["shapes"].values())
        assert peak<Fraction(1,1000)
        result[8*mode]=dict(costs=variants,unit_optimum=str(threshold),
                            max_exact_price=active.display(peak),
                            pairs=len(possible),sha256=digest.hexdigest(),swaps=swaps,
                            exact_worst=risk["same_mode"])
        print(8*mode,"opt",threshold,"#swaps",len(swaps),"worst",float(peak),
              "ratios",{name:entry["ratio"]["p"] for name,entry in variants.items()},flush=True)
    return result


if __name__=="__main__":
    Path(sys.argv[1]).write_text(json.dumps(proof(),indent=2,allow_nan=False)+"\n")
