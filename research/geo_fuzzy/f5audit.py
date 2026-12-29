"""Conditional replay of published translations. No generation or key selection."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

from research.geo_coordinates.cheap import label
from research.geo_editor import blind as older
from wassermark import cities as c
from . import blind as newer
from . import f5


SEEDS=(635001,635003,635009)
LEVELS=(.001,.01)


def complete(n,assignments,rng):
    """Uniform completion of a partial permutation. Check every assigned image."""
    indices=set(range(n))
    if (not assignments.keys()<=indices or not set(assignments.values())<=indices
            or len(set(assignments.values()))!=len(assignments)):
        raise ValueError("Invalid disclosed image")
    free=sorted(indices-set(assignments.values()))
    shuffled=iter(rng.permutation(free).tolist())
    return tuple(assignments[x] if x in assignments else next(shuffled) for x in range(n))


def conditioned(seed,series,item):
    """Construct the experiment before looking at edited text. No fitting."""
    rng=np.random.default_rng([seed,series,item["i"]])
    fixed={}
    if item["marked"]:
        slots=f5.positions(item["bits"]//8,item["num"] or 0)
        fixed=dict(zip(slots,item["ids"],strict=True))
    order=[]
    for n,s,*_ in c.TABLES:
        for size in (n,s):
            start=len(order)
            known={x-start:t-start for x,t in fixed.items() if start<=x<start+size}
            order.extend(start+t for t in complete(size,known,rng))
    reader=f5.Reader(c.CityKey(tuple(order)))
    if item["marked"]:
        assert reader.encode(item["bits"],item["num"])==item["ids"]
    return reader


def trial(series):
    module,tags=(newer,("to_ru","from_ru")) if series else (older,tuple(older.INSTR))
    book=module.cases()
    readers={item["i"]:[conditioned(seed,series,item) for seed in SEEDS]
             for item in book if not item["wide"]}
    _,outputs=module.load(module.HERE)
    rows=[]
    elapsed=[]
    for i,translation in sorted(outputs.items()):
        r=book[i//len(tags)]
        if r["wide"]:
            continue
        start=time.process_time_ns()
        menus=f5.menus(translation["text"])
        samples=[[hit for menu in menus for hit in reader.candidates(menu)] for reader in readers[r["i"]]]
        elapsed.append((time.process_time_ns()-start)/1e6)
        for a in LEVELS:
            row=dict(id=i,bits=r["bits"],marked=r["marked"],task=tags[i%len(tags)],
                     alpha=a,exact=menus[0].exact)
            for joint,name in ((False,"ordinary"),(True,"joint")):
                truth=r["marked"] and any(menu.mode==r["bits"]//8 and
                    menu.price(menu.volume(r["ids"]),joint)<=a for menu in menus)
                status=[label(f5.decide(hits,a,joint=joint),r["bits"],r["num"],r["marked"])
                        for hits in samples]
                assert "wrong" not in status or not truth
                assert "right" not in status or truth
                row[name]=dict(pass_true=truth,outcomes=status)
            rows.append(row)
    result={}
    for a in LEVELS:
        result[str(a)]={}
        for tag in tags:
            data=[z for z in rows if z["alpha"]==a and z["task"]==tag]
            assert len(data)==48
            count={}
            for name in ("ordinary","joint"):
                count[name]=dict(pass_true=sum(x[name]["pass_true"] for x in data),
                                 outcomes=Counter(v for x in data for v in x[name]["outcomes"]),
                                 changed_by_seed=sum(len(set(x[name]["outcomes"]))>1 for x in data))
            count["lost"]=sum(x["ordinary"]["pass_true"] and not x["joint"]["pass_true"] for x in data)
            result[str(a)][tag]=count
    return dict(summary=result,rows=rows,elapsed_ms=np.percentile(elapsed,[50,95]).round(5).tolist())


if __name__=="__main__":
    data={}
    for series,name in enumerate(("S29-E","S31-F2")):
        data[name]=trial(series)
        for a,by_task in data[name]["summary"].items():
            print(name,a, {k:(z["ordinary"]["pass_true"],z["joint"]["pass_true"],
                             dict(z["joint"]["outcomes"])) for k,z in by_task.items()},flush=True)
    Path(sys.argv[1]).write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+"\n")
