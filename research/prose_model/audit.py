"""S56-M2 fixed controls on the predeclared synthetic support only."""
from __future__ import annotations

import json
from math import log2,prod
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from wassermark.wordcode import words
from .codec import Codec, NOMINAL, SIZE, counts, match, prepare


def audit(rows,method,with_teacher):
    filtered=method!="unfiltered"
    mode="single" if method=="single" else "pair"
    sets=[[v for v in row if (not filtered or v["accepted"]) and
           (method!="no_split" or not v["expanded"])] for row in rows]
    if not with_teacher:
        sets=[[dict(v,excess=0.) for v in row] for row in sets]
    source=" ".join(row[0]["text"] for row in sets)
    budget=len(words(source))//4
    volume=prod(map(len,sets))
    reachable=counts(sets,budget)
    output=dict(sizes=list(map(len,sets)),raw=volume,bits=log2(volume),budget=budget,
                eligible=reachable,bound=min(1.,reachable/SIZE),runs=[])
    for seed in (2027,2039,2053):
        codec=Codec(np.random.default_rng([56,seed]).bytes(32),mode)
        start=perf_counter()
        search=prepare(codec,sets,budget)
        a,b,_,trim=search
        run=dict(seed=seed,prepare=perf_counter()-start,trim=trim,
                 half=[len(a),len(b)],smaller_bound=min(1.,min(reachable,len(a)*len(b))/SIZE))
        for width,value in ((16,0x6875),(8,0x68),(0,None)):
            start=perf_counter()
            result=match(codec,sets,search,budget,width,value)
            match_time=perf_counter()-start
            if result:
                if re.findall(r"\d+",result["text"])!=re.findall(r"\d+",source):
                    raise AssertionError("digit sequence changed")
                times=[]
                for _ in range(50):
                    start=perf_counter()
                    got=codec.detect(result["text"])
                    times.append(perf_counter()-start)
                    assert got==(width,value)
                result["read_ms"]=float(1e3*np.median(times))
            run[str(width)]=dict(result=result,match_ms=match_time*1e3)
        output["runs"].append(run)
    return output


def main():
    directory=Path(__file__).parent
    data=json.loads((directory/"m2.json").read_text())
    output={"profile":"S56-M2","nominal":NOMINAL}
    for method in ("pair","unfiltered","no_split","single"):
        result=output[method]=audit(data["rows"],method,method!="unfiltered")
        print(method,result["eligible"],result["bound"],[r["half"]for r in result["runs"]],
            [sum(r[w]["result"] is not None for r in result["runs"]) for w in ("16","8","0")])
    (directory/"m2_audit.json").write_text(json.dumps(output,indent=1,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main()
