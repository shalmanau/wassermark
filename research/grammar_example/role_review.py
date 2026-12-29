"""Descriptive post-hoc check of decisions on the frozen S30-H audit subset."""
from collections import Counter
import json

from .pilot import HERE


def review():
    heldout=json.loads((HERE/"hy_scores.json").read_bytes())["decisions"]
    checks=json.loads((HERE/"role_scores.json").read_bytes())
    grouped={f"{editor}-{direction}":Counter() for direction in ("en-ru","ru-en")
             for editor in ("hy","marian")}
    by_id={(r["direction"].split("-")[-1],r["id"]):r for r in heldout}
    for lang,values in checks.items():
        for r in values["records"]:
            name=r["case"]
            if name not in ("hy","marian"):
                continue
            old=by_id[lang,r["id"]]
            diag=old[name]
            if diag["primary"]!=r["state"]:
                raise ValueError("S30-H and S30-R disagree on the initial read")
            if "grade" not in diag:
                continue
            votes=grouped[name+"-"+old["direction"]]
            votes["n"]+=1
            keep=diag["grade"][:2]=="11"
            votes["meaning_kept"]+=keep
            for field in ("raw","hybrid"):
                if r[field]:
                    votes[field+("_good" if keep else "_changed")]+=1
    return grouped


if __name__=="__main__":
    groups=review()
    for title,table in groups.items():
        print(title,dict(table))
    print("Combined dependent rows",dict(sum(groups.values(),Counter())))
