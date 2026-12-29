"""Conceal translation model and message, export only the fixed fields."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from .hy_tasks import exercises,jobs
from .pilot import fixed_file,HERE,LANG,GROUPS

DIGEST="45d70c2c7d4cf6ccc1cafb990246dabcb03be7bd94f77c64e4e0ac66be804864"
MODELS=("hy","marian")


def export(root):
    batch=(HERE/"hy_input.jsonl").read_bytes()
    if sha256(batch).hexdigest()!=DIGEST:
        raise ValueError("Modified input")
    assert jobs(exercises())==[json.loads(t) for t in batch.splitlines()]
    run=json.loads((root/"run.json").read_bytes())
    spec=json.loads((HERE.parent/"translate_events/source.json").read_bytes())
    assert run["model"]==spec["repo"] and run["revision"]==spec["revision"]
    assert run["data"]==DIGEST and run["batch"]==12
    raw=[json.loads(t) for t in (root/"outputs.jsonl").read_bytes().splitlines()]
    wanted={r["id"] for r in jobs(exercises())}
    assert len(raw)==run["n"]==len(wanted) and wanted=={r["id"] for r in raw}
    assert all(r["limit"]==96 and 0<=r["tokens"]<=96 for r in raw)
    fields=("id","prompt","tokens","capped","text","batch")
    meta_fields=("data","model","revision","n","batch","device","peak",
                 "python","torch","transformers","elapsed_s","load_s","fetch_s")
    meta={k:run[k] for k in meta_fields}
    meta["batches"]=[{k:b[k] for k in ("batch","seconds","rows","prefix","suffix")}
                     for b in run["batches"]]
    result=[{k:r[k] for k in fields} for r in sorted(raw,key=lambda t:t["id"])]
    fixed_file(HERE/"hy_run.json",meta)
    fixed_file(HERE/"hy_outputs.json",result)


def translations():
    hyp=json.loads((HERE/"hy_outputs.json").read_bytes())
    marian=json.loads((HERE/"hy_marian.json").read_bytes())
    out=dict(hy={r["id"]:r["text"] for r in hyp},marian={int(i):s for i,s in marian.items()})
    assert set(out["hy"])==set(out["marian"])=={r["id"] for r in jobs(exercises())}
    return out


def packets():
    texts=translations()
    rows=exercises()
    files,refs={},{}
    for k,name in enumerate(GROUPS):
        selection=[]
        for n in range(3):
            eligible=[r for r in rows if r["issued"] and r["id"]%3==n]
            i=eligible[k]["id"]
            selection.extend((i,j,m) for j in range(len(LANG)) for m in MODELS)
        order=np.random.default_rng([944043,k]).permutation(len(selection))
        refs[name]=[selection[i] for i in order]
        files[name]=[dict(id=index,source=rows[i][LANG[j]],translation=texts[m][2*i+j])
                     for index,(i,j,m) in enumerate(refs[name])]
    return files,refs


def make(folder):
    files,_=packets()
    for name,file in files.items():
        p=folder/name
        p.mkdir(parents=True,exist_ok=True)
        fixed_file(p/"items.json",file)
        (p/"RUBRIC.md").write_bytes((HERE/"HY_REVIEW.md").read_bytes())
        print(name,len(file))


def freeze(folder):
    files,_=packets()
    ratings={}
    for name,expected in files.items():
        p=folder/name
        assert json.loads((p/"items.json").read_bytes())==expected
        grades=json.loads((p/"grades.json").read_bytes())
        for g,item in zip(grades,expected,strict=True):
            assert g["id"]==item["id"] and re.fullmatch(r"[01]{3}",g["grade"])
            assert set(g)=={"id","grade","note"}
            assert g["grade"]=="111" or g["note"].strip()
        ratings[name]=grades
    fixed_file(HERE/"hy_ratings.json",ratings)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--make",type=Path)
    p.add_argument("--freeze",type=Path)
    args=p.parse_args()
    if args.source:
        export(args.source)
    if args.make:
        make(args.make)
    if args.freeze:
        freeze(args.freeze)
