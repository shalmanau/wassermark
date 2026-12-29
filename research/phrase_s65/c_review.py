from __future__ import annotations

import argparse
from collections import defaultdict
import json
from random import Random
from pathlib import Path

from .ledger import ledger
from .review import CRITERIA
from .run import HERE, read, save


GROUPS = {"coord":(4,5), "methods":(1,6), "diffusion":(2,3)}


def pairs(runs):
    sources = {d["id"]:d["text"] for d in read("source.json")}
    keys = defaultdict(list)
    for result in runs:
        for profile in ("one","agreed"):
            for t in result["all"][profile]["trials"]:
                key = result["id"],result["arm"],profile,t["seed"]
                if "text" in t:
                    keys[result["id"],t["text"]].append(key)
    for group,ids in GROUPS.items():
        queue = [(i,v) for i,v in keys if i in ids]
        Random(653399).shuffle(queue)
        items = [dict(id=j,source=sources[i],candidate=v)
                 for j,(i,v) in enumerate(queue,start=1)]
        yield group, items, [keys[pair] for pair in queue]


def blind(root):
    name = HERE/"c_results.json" if (HERE/"c_results.json").is_file() else root.parent/"review_inputs.json"
    for group,items,_ in pairs(read(name)):
        d = root/group
        d.mkdir(parents=True,exist_ok=False)
        (d/"RUBRIC.md").write_text(CRITERIA)
        save(d/"items.json",items)
        print(group,len(items))


def join(root):
    out = []
    runs = read("c_results.json")
    for group,items,keys in pairs(runs):
        folder = root/group
        assert json.loads((folder/"items.json").read_text()) == items
        grades = json.loads((folder/"grades.json").read_text())
        for item,grade,links in zip(items,grades,keys,strict=True):
            assert grade["id"] == item["id"]
            code = grade["grade"]
            assert len(code)==3 and set(code)<=set("01")
            note = grade.get("note","")
            assert code=="111" or note.strip()
            out.append(dict(links=links,grade=code,note=note))
    save(HERE/"c_grades.json",out)
    ledger(runs,out,HERE/"c_attempts.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["blind","join"])
    cli.add_argument("directory",type=Path)
    args = cli.parse_args()
    (blind if args.action=="blind" else join)(args.directory)
