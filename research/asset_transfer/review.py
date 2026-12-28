"""Recompute the reviewed S10 forecasts from stored counts, without reading ASSET."""
import hashlib
import json
from pathlib import Path
from statistics import mean

from .capacity import bounds, legacy_bounds

HERE=Path(__file__).parent


def recalculate(file):
    raw = file.read_bytes()
    data = json.loads(raw)
    result = dict(sha256=hashlib.sha256(raw).hexdigest(), rows=0, settings=[])
    for row in data["results"]:
        n,method = row["n"],row["method"]
        item = dict(n=n, method=method, rows=len(row["rows"]))
        for name,d in (("byte",29),("pair",37)):
            revised, historic, changes = [], [], []
            for x in row["rows"]:
                M = int(x["M"])
                old = legacy_bounds(n,d,10,M)
                if old != tuple(x[name]):
                    raise ArithmeticError("the stored original no longer matches")
                historic.append(old)
                revised.append(bounds(n,d,10,M,required=37,affine=method=="pair"))
                if d == 29:
                    corrected = max(0., M/(M+(1 << 19)-1) - rank_failure(5*n,10,37))
                    changes.append(abs(old[0]-corrected))
            original = list(map(mean,zip(*historic,strict=True)))
            if any(abs(a-b)>1e-14 for a,b in zip(original,row[name],strict=True)):
                raise ArithmeticError("the stored mean no longer matches")
            item[name] = dict(before=original,reviewed=list(map(mean,zip(*revised,strict=True))))
            if changes:
                item[name]["max_original_rank_effect"] = max(changes)
        result["settings"].append(item)
        result["rows"] += len(row["rows"])
    target = {x["method"]:x for x in result["settings"] if x["n"] == 20}
    result["gate_before"] = data["gate"]
    result["gate_reviewed"] = (target["all"]["pair"]["reviewed"][0] >= .5 and
                               target["pair"]["pair"]["reviewed"][1] <= .1)
    return result


def rank_failure(c,f,D):
    bad=0.
    for j in range(f,D):
        bad+=(1.-bad)*2.**(j-c)
    return bad


def run():
    report = {}
    for key, name in (("validation","pilot.json"),("test","test_capacity.json")):
        x = report[key] = recalculate(HERE/name)
        print(key, x["rows"], x["gate_before"], x["gate_reviewed"])
        for row in x["settings"]:
            if row["n"] in (12,20):
                print(row["n"],row["method"],row["byte"]["reviewed"],row["pair"]["reviewed"])
    (HERE/"reviewed.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
