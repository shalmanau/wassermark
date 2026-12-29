"""Export allowlisted S30-G fields, never session metadata or device logs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import blind
from .workload import HERE,TASKS,MODELS
from .pilot import fixed_file


def export(root,models,folder):
    grades=json.loads((HERE/"gpu_ratings.json").read_bytes())
    if {int(k):v for k,v in grades.items()}!=blind.ratings(folder):
        raise ValueError("Original masked ratings changed")
    rows,run=blind.raw(root,models)
    for i in range(len(TASKS)):
        packet=folder/blind.REVIEWERS[i//4]/f"{i+1:02}.txt"
        if packet.read_text()!=blind.question(rows,i):
            raise ValueError("Inconsistent masked packet")
    selection=("source","model","arm","text","prompt_tokens","tokens",
               "capped","incomplete_utf8","seconds","forwards","sampler")
    answers=[{k:row[k] for k in selection} for row in rows.values()]
    fields=("experiment","data","counts","python","torch","transformers","numpy",
            "temp","top","threshold","subblock","limit","dtype")
    meta={k:run[k] for k in fields}
    meta["models"]={}
    for model in MODELS:
        details=run["models"][model]
        if details["name"]!=blind.WEIGHTS[model] or details["n"]!=36:
            raise ValueError("Unexpected model or incomplete run")
        visible=("name","revision","weights","parameters","n","forwards")
        info={k:details[k] for k in visible}
        if sum(r["forwards"] for r in answers if r["model"]==model)!=info["forwards"]:
            raise ValueError("Wrong number of forward calls")
        info["devices"]=[{k:d[k] for k in ("name","peak","reserved")} for d in details["devices"]]
        meta["models"][model]=info
    fixed_file(HERE/"gpu_answers.json",answers)
    fixed_file(HERE/"gpu_run.json",meta)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("root","models","ratings"):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    export(args.root,args.models,args.ratings)
