"""Optimistic feasibility test for replacing a visible EXP winner on its own prefix."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from scipy.special import gammainccinv

BUDGET = (.03,.06,.10)
LEVELS = (.001,.01)
VIEWS = ("clean","forced","delete")
LENGTHS = (128,256,320)


def measure(rows,alpha,view):
    best = {str(b):0 for b in BUDGET}
    accepted = wrong = 0
    deficits = []
    for length,row in rows:
        record = row["units"][str(length)][view]
        initial = record["verdict"][str(alpha)]
        n = record["info"]["units"]
        score = n+record["info"]["z"]*math.sqrt(n)
        need = float(gammainccinv(n,alpha/3.))-score
        if initial=="right":
            if need>1.e-10:
                raise ArithmeticError("the baseline could not pass")
            accepted += 1
        else:
            wrong += int(initial!="absent")
            deficits.append(max(0.,need/length))
            for b in BUDGET:
                best[str(b)] += int(need<=b*length)
    return dict(n=len(rows),right=accepted,wrong=wrong,max_gain=best,
                sorted_deficits=sorted(deficits))


def evaluate(folder,out):
    groups,hashes = {},{}
    for name in ("ar","fast","long"):
        path = folder/f"screen-0-{name}-s5.json"
        raw = path.read_bytes()
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        rows = json.loads(raw)
        if [r["repeat"] for r in rows]!=list(range(16)):
            raise ValueError("unexpected screen subset")
        for length in LENGTHS:
            groups[f"{name}-{length}"] = [(length,row) for row in rows]
    main = [r for k,rows in groups.items() if not k.endswith("-320") for r in rows]
    groups["main"] = main
    results = {str(alpha):{view:{k:measure(rows,alpha,view) for k,rows in groups.items()}
                            for view in VIEWS} for alpha in LEVELS}
    primary = results["0.001"]
    clean = primary["clean"]["main"]["max_gain"]["0.06"]
    forced = primary["forced"]["main"]["max_gain"]["0.06"]
    gate = dict(clean=clean,forced=forced,qualified=clean>=4 and forced>=8)
    package = dict(stage="local score bound",sha256=hashes,gate=gate,results=results)
    out.write_text(json.dumps(package,indent=2,allow_nan=False)+"\n")
    for condition in VIEWS:
        row = primary[condition]["main"]
        print(condition,row["right"],row["max_gain"])
    print(gate)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","out"):
        p.add_argument(name,type=Path)
    evaluate(**vars(p.parse_args()))
