"""S31-F4+. Exact optimum in the model of one public quartet and uniform name permutations.

Build the assignment once per process. No secret key data in the shared table.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
import sys
import time

from research.geo.trial import KEYS
from research.geo_fuzzy_opt import edges
from wassermark import cities as c,balanced_cities as b

from . import balanced as check
from . import balanced_check as trial


PROFILE="S31-F4+.1"
F=(0,64,4,68)
G=(0,5,64,69)


def eight(slot):
    """Two 128-vertex roles and two 64-vertex roles embedded in the full tables."""
    d,x=divmod(slot,64)
    start=c.OFFSETS[1]
    return (start+(x+F[d])%128,start+230+(x+G[d])%128,
            start+460+x,start+460+70+(x+d)%64)


@lru_cache(maxsize=3)
def code(mode):
    rows=((c.positions(0,0),) if not mode else
          tuple(eight(i) for i in range(256)) if mode==1 else tuple(edges.positions()))
    n,s,m,_=c.TABLES[mode]
    start=c.OFFSETS[mode]
    if len(rows)!=m:
        raise ValueError("Unexpected count")
    links=[[] for _ in range(n+s)]
    for slot,row in enumerate(rows):
        if not (len(set(row))==4 and all(start<=p<start+n for p in row[:2])
                and all(start+n<=p<start+n+s for p in row[2:])):
            raise ValueError("Position outside the intended group")
        for p in row:
            links[p-start].append(slot)
    return rows,tuple(map(tuple,links))


def positions(mode,slot):
    if not 0<=slot<c.TABLES[mode][2]:
        raise ValueError("Invalid slot")
    return code(mode)[0][slot]


def inverse_pair(mode,first,second):
    n,s,*_=c.TABLES[mode]
    start=c.OFFSETS[mode]
    if not (start<=first<start+n+s and start<=second<start+n+s and first!=second):
        return None
    # In either ordering the smaller adjacency list contains at most 199 rows.
    rows,links=code(mode)
    if len(links[first-start])>len(links[second-start]):
        first,second=second,first
    return next((slot for slot in links[first-start] if second in rows[slot]),None)


class ExactReader(b.BalancedReader):
    """Research-only alternative to the compact and S29 codebooks."""
    positions=staticmethod(positions)
    inverse_pair=staticmethod(inverse_pair)


def lower(mode):
    n,s,m,_=c.TABLES[mode]
    estimates=check.lower(n,s,m)
    # A non-integral number of full-degree south positions implies at least
    # one used position with strictly smaller degree, wasting one collision.
    min_degree=(2*m+s-1)//s
    if 2*m%min_degree!=0:
        estimates["low_both"]+=Fraction(12,(n-2)*(s-2)*(s-3))
    return min(estimates.values())


def proof():
    result={}
    for mode in (0,1,2):
        t=time.process_time_ns()
        rows,links=code(mode)
        elapsed=(time.process_time_ns()-t)/1e6
        full=check.table(ExactReader,mode)
        low=lower(mode) if mode else Fraction(0)
        risk=full["same_mode"]
        assert Fraction(risk["numerator"],risk["denominator"])==low
        full["original_lower"]=full.pop("same_lower",None)
        full["exact_lower"]=check.display(low)
        full["original_relative_gap"]=full.pop("relative_gap",None)
        full["exact_relative_gap"]=0
        if mode:
            alt=full["other_mode"]
            full["global_lower"]=check.display(max(low,Fraction(alt["numerator"],alt["denominator"])))
            assert full["global_lower"]==full["worst"]
            full["global_gap"]=check.display(Fraction(0))
        result[mode*8]=dict(stat=full,loaded_ms=elapsed,
                            rows=len(rows),max_degree=max(map(len,links)))
        print(mode,full["same_mode"],full["worst"],full["north"],full["south"],flush=True)
    return result


def stress(out):
    data=dict(analytic=proof(),verify=[],rows=[])
    for j in range(3):
        data["verify"].append(trial.all_pairs(j,ExactReader))
    ref=json.loads((Path(__file__).parents[1]/"geo/trial.json").read_bytes())["records"]
    for seed in KEYS:
        for j in (0,1,2):
            row=trial.stress(seed,j,ExactReader)
            reference=next(z for z in ref if z["seed"]==seed and z["width"]==row["width"])
            assert reference["counts"]==row["counts"] and not reference["failures"]
            print(seed,j,sum(row["counts"].values()),row["ms"],flush=True)
            data["rows"].append(row)
            out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    stress(Path(sys.argv[1]))
