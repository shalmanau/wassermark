"""S24. Restore randomized author order after receipt of independent reviews."""
from __future__ import annotations

import argparse
from pathlib import Path
from .drafts import HERE,dump,load


def join(folder,output):
    items = load(folder/"pairs.json")
    link = load(folder.parent/(folder.name+"-link.json"))
    grades = load(folder/"grades.json")
    result = []
    for i,(pair,j,g) in enumerate(zip(items,link,grades,strict=True)):
        if not (pair["id"]==g["id"]==j["item"]==i):
            raise ValueError("review order changed")
        if not all(g[k] in (0,1) for k in ("same","A","B","shared_only")):
            raise ValueError("missing score")
        if g["shared_only"] and (g["A"] or g["B"]):
            raise ValueError("a shared defect requires both versions to be poor")
        original,edited = (g[side] for side in "AB"[::1-2*j["original"]])
        no_new = bool(edited or g["shared_only"])
        result.append(dict(**j,**{k:v for k,v in g.items() if k!="id"},
                           original_ok=original,edited_ok=edited,no_new=int(no_new),
                           admissible=int(g["same"] and no_new),
                           strict=int(g["same"] and edited)))
    summary = {k:sum(r[k] for r in result) for k in
               ("original_ok","edited_ok","same","no_new","admissible","strict")}
    summary.update(n=len(result),bytes=sum(r["b"]==8 for r in result))
    print(summary)
    dump(output,dict(summary=summary,rows=result))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    join(**vars(p.parse_args()))
