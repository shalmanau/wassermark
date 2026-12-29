"""Assign masked synthetic M5 trials, with one assessment of exact duplicates."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from .review import GUIDE
from .m5 import HERE
from .priced import PricedReader


def pack(root,source):
    rows=json.loads(source.read_text())
    if not all(len([r for r in rows if r["arm"]==k])==6 for k in ("price","distance")):
        raise ValueError("fixed M5 results required")
    grouped=defaultdict(list)
    for r in rows:
        key=np.random.default_rng([56,r["seed"]]).bytes(32)
        if PricedReader(key).detect(r["candidate"])!=(16,0x6875):
            raise ArithmeticError("wrong independent readback")
        grouped[r["id"],r["seed"]].append(r)
    groups=defaultdict(list)
    for rr in grouped.values():
        if len(rr)!=2 or rr[0]["source"]!=rr[1]["source"]:
            raise ValueError("paired arms required")
        alternatives=defaultdict(list)
        for r in rr:
            alternatives[r["candidate"]].append(r["arm"])
        groups[len(alternatives)].append([
            dict(document=rr[0]["id"],seed=rr[0]["seed"],source=rr[0]["source"],candidate=s,arms=arms)
            for s,arms in alternatives.items()])
    assert [len(groups[t]) for t in (1,2)]==[3,3]
    rng=np.random.default_rng([56,5,3291])
    rng.shuffle(groups[1])
    rng.shuffle(groups[2])
    manifest=[]
    for person in ("coordinator","methods","semantic"):
        packet=groups[1].pop()+groups[2].pop()
        rng.shuffle(packet)
        for r in packet:
            r.update(id=1+len(manifest),group=person)
            manifest.append(r)
        folder=root/person
        folder.mkdir(exist_ok=True,parents=True)
        (folder/"RUBRIC.md").write_text(GUIDE)
        body=[{k:r[k] for k in ("id","source","candidate")} for r in packet]
        (folder/"input.json").write_text(json.dumps(body,indent=2,ensure_ascii=False)+"\n")
    (root/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=1)+"\n")


def score(root):
    cases=json.loads((root/"manifest.json").read_text())
    for user in ("coordinator","methods","semantic"):
        grades=json.loads((root/user/"grades.json").read_text())
        items={r["id"]:r for r in cases if r["group"]==user}
        if sorted(row["id"] for row in grades)!=sorted(items):
            raise ValueError("ratings mismatch")
        for r in grades:
            if len(r["grade"])!=3 or not set(r["grade"])<={"0","1"}:
                raise ValueError("invalid assessment")
            items[r["id"]].update(grade=r["grade"],note=r["note"])
    for k in ("distance","price"):
        rows=[r for r in cases if k in r["arms"]]
        print(k,[sum(r["grade"][i]=="1" for r in rows) for i in range(3)],
              sum(r["grade"]=="111" for r in rows),[r["document"] for r in rows if r["grade"]=="111"])
    (HERE/"m5_review.json").write_text(json.dumps(cases,indent=1,ensure_ascii=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--pack",type=Path)
    a=p.parse_args()
    if a.pack:
        pack(a.directory,a.pack)
    else:
        score(a.directory)
