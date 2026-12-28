"""Count paths by the first check symbols; no actual selection is done here."""
from __future__ import annotations

import argparse
from math import log2, prod
import json
from pathlib import Path
import numpy as np

from research.word_payload.pilot import SEEDS
from wassermark.sentence_payload import AlignedSentencePayload
from .data import material, fingerprint, DIGEST

LENGTHS=(12,16,20,24)
METHODS=("all","strict","pair")


def make_reader(seed):
    key=np.random.default_rng([72819,seed]).bytes(39)
    return AlignedSentencePayload(key[:38], protection="one",alpha=.001)


def choices(group,reader,name):
    out=[]
    for item in group:
        row={}
        for s in item[name]:
            row.setdefault(reader.symbol(s),s)
        out.append(row)
    return out


def masses(reader,candidates):
    if len(candidates)>32 or reader.t!=1:
        raise ValueError("distinct positions and one correction required")
    total=prod(map(len,candidates))
    # Python arbitrary-precision integers if the combinatorial count might overflow.
    typ=np.int64 if total<1<<63 else object
    a=np.zeros(1<<reader.header,dtype=typ)
    a[0]=1
    x=np.arange(len(a))
    for j,row in enumerate(candidates):
        nxt=np.zeros_like(a)
        for z in row:
            nxt+=a[x^(reader.column(j,z)&reader.tag)]
        a=nxt
    assert int(a.sum())==total
    return a


def bounds(n,d,f,M):
    q=1<<(d-f)
    # First f linear functionals are independent for at least 2 positions.
    if n<2 or 5*n<d:
        return 0.,0.
    # Stable one minus product, including very small rank failure probabilities.
    bad=0.
    for j in range(f,d):
        bad+=(1.-bad)*2.**(j-5*n)
    return max(0.,M/(M+q-1)-bad),min(1.,M/q)


def run(root,out,split):
    items=material(root,split)
    result=dict(source=DIGEST[split],ids=fingerprint(items),eligible=len(items),results=[])
    print(split,len(items),result["ids"],flush=True)
    for n in LENGTHS:
        blocks=[items[i:i+n] for i in range(0,len(items)-n+1,n)]
        for method in METHODS:
            rows=[]
            for seed in SEEDS:
                r=make_reader(seed)
                for j,block in enumerate(blocks):
                    opts=choices(block,r,method)
                    count=prod(map(len,opts))
                    w=masses(r,opts)
                    M=int(w[r._offset&r.tag])
                    rows.append(dict(seed=seed,block=j,log2=log2(count),M=M,
                          mean_unique=float(np.mean(list(map(len,opts)))),
                          byte=bounds(n,r.short,r.header,M),pair=bounds(n,r.long,r.header,M),
                          full_rank=r.supports(n)))
            data=dict(n=n,method=method,blocks=len(blocks),tail=len(items)-n*len(blocks),
                mean_unique=float(np.mean([z["mean_unique"] for z in rows])),
                log2=float(np.mean([z["log2"] for z in rows])),
                byte=np.mean([z["byte"] for z in rows],axis=0).tolist(),
                pair=np.mean([z["pair"] for z in rows],axis=0).tolist(),
                full=sum(z["full_rank"] for z in rows),rows=rows)
            result["results"].append(data)
            print(n,method,len(blocks),*[round(v,5) for v in (data["mean_unique"],data["log2"],
                *data["byte"],*data["pair"])],flush=True)
    sel={z["method"]:z for z in result["results"] if z["n"]==20}
    result["gate"]=sel["all"]["pair"][0]>=.5 and sel["pair"]["pair"][1]<=.10
    print("gate",result["gate"])
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--split",choices=tuple(DIGEST),default="validation")
    run(**vars(p.parse_args()))
