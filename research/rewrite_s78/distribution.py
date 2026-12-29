"""Public numerical checks for S78-A. Store no news, biography or user strings."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from .audit import check_nli, positions, leaders
from .source import read, save


def distribution(values):
    if not values:
        return dict(n=0)
    return dict(n=len(values),ok=sum(x["entailment"]>=.90 and x["contradiction"]<=.03 for x in values),
                **{k:np.quantile([x[k] for x in values], [0,.25,.5,.75,1]).tolist()
                   for k in ("entailment","contradiction")})


def diagnostics(base, name):
    rows = read(base/"pairs.json")
    judged = read(base/f"{name}.json")
    control = read(base/f"{name}-self.json")
    by = positions(rows)
    ok = check_nli(rows, judged)
    singles = [i for i,r in enumerate(rows) if len(r["locations"])==1]
    doubles = [i for i,r in enumerate(rows) if len(r["locations"])==2]
    fields = dict(single=singles,double=doubles)
    for arm in ("P","G"):
        slots = leaders(rows,by,ok,arm)
        fields[arm] = [i for v in slots.values() for i in v]
        fields[arm+"_first"] = [v[0] for v in slots.values()]
    metrics = {k:distribution([judged[i]["nli"] for i in ids if judged[i]["nli"] is not None])
               for k,ids in fields.items()}
    for k in ("P","G"):
        docs_with_position={(rows[i]["doc"],rows[i]["sentence"]) for i in fields[k]}
        metrics[k+"_self"]=distribution([d["nli"] for d in control
                                       if (d["doc"],d["sentence"]) in docs_with_position])
    metrics["all_self"]=distribution([d["nli"] for d in control])
    metrics["first_disagree"]=sum(a!=b for a,b in zip(fields["P_first"],fields["G_first"],strict=True))
    metrics["overlap"]=len(set(fields["P"]) & set(fields["G"]))
    metrics["times"]=read(base/f"{name}-cost.json")
    return metrics


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    folder=p.parse_args().folder
    save(folder/"diagnostics.json",{k:diagnostics(folder,k) for k in ("base","mini")})
