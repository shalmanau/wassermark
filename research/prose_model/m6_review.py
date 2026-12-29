"""One quality assessment per distinct Latin-pair candidate, including controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from .review import GUIDE
from .agreed import Agreed
from .m5 import HERE


def pack(root,source):
    rows=json.loads(source.read_text())
    cases={}
    for row in rows:
        key=np.random.default_rng([56,row["seed"]]).bytes(32)
        if Agreed(key,"latin2").read(row["candidate"])!=b"hu":
            raise ArithmeticError("wrong independent readback")
        marker=row["document"],row["candidate"]
        case=cases.setdefault(marker,dict(document=row["document"],source=row["source"],
                                           candidate=row["candidate"],trials=[]))
        case["trials"].append([row["arm"],row["seed"]])
    items=list(cases.values())
    np.random.default_rng([56,6,3827]).shuffle(items)
    for i,r in enumerate(items,1):
        r.update(id=i)
    if not items:
        raise ValueError("no technical success")
    root.mkdir(exist_ok=True,parents=True)
    (root/"manifest.json").write_text(json.dumps(items,ensure_ascii=False,indent=1)+"\n")
    (root/"RUBRIC.md").write_text(GUIDE)
    (root/"input.json").write_text(json.dumps([{k:r[k] for k in ("id","source","candidate")}
                                                  for r in items],ensure_ascii=False,indent=1)+"\n")
    print("Different candidates:",len(items))


def score(root):
    cases=json.loads((root/"manifest.json").read_text())
    grades=json.loads((root/"grades.json").read_text())
    scores={g["id"]:g for g in grades}
    if len(cases)!=len(grades) or sorted(scores)!=sorted(r["id"] for r in cases):
        raise ValueError("ratings mismatch")
    for item in cases:
        row=scores[item["id"]]
        if len(row["grade"])!=3 or not set(row["grade"])<={"0","1"}:
            raise ValueError("invalid assessment")
        item.update(grade=row["grade"],note=row["note"])
    for arm in ("fixed","strict"):
        trials=[r["grade"] for r in cases for k,_ in r["trials"] if k==arm]
        print(arm,trials,trials.count("111"))
    (HERE/"m6_review.json").write_text(json.dumps(cases,indent=1,ensure_ascii=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--pack",type=Path)
    args=p.parse_args()
    if args.pack:
        pack(args.directory,args.pack)
    else:
        score(args.directory)
