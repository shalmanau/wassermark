"""Freeze the prespecified 32 blinded judgements before opening detector output."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from research.edited_orders.blind import write
from .tasks import HERE, TARGETS, jobs, arrangement


PANELS = ("semantic", "diffusion")


def check(root):
    jobs_buf = (HERE/"gpu_input.jsonl").read_bytes()
    tasks = jobs()
    assert [json.loads(row) for row in jobs_buf.splitlines()] == tasks
    run = json.loads((root/"run.json").read_bytes())
    assert sha256(jobs_buf).hexdigest() == run["data"] and run["n"] == 160
    spec = json.loads((HERE.parent/"rewriter4"/"source.json").read_bytes())
    assert (run["model"], run["revision"]) == (spec["repo"], spec["revision"])
    raw = [json.loads(s) for s in (root/"outputs.jsonl").read_bytes().splitlines()]
    assert sorted(x["id"] for x in raw) == list(range(160))
    outputs = {x["id"]: x for x in raw}
    assert all(outputs[x["id"]]["limit"] == x["limit"] for x in tasks)
    return run, outputs, tasks


def ids(panel):
    lookup = arrangement()
    slots = []
    j = PANELS.index(panel)
    for block in range(4):
        order = np.random.default_rng([637497, block]).permutation(20)
        for t, target in enumerate(TARGETS):
            k = 4*t + 2*j
            slots.extend(lookup[20*block+int(pos), target] for pos in order[k:k+2])
    return np.random.default_rng([637499, j]).permutation(slots).tolist()


def make(root, folder):
    run, output, inputs = check(root)
    assert len(set(ids(PANELS[0])+ids(PANELS[1]))) == 32
    for name in PANELS:
        dest = folder/name
        dest.mkdir(exist_ok=True, parents=True)
        items = [dict(id=j+1, instruction=inputs[i]["instruction"], source=inputs[i]["input"],
                      answer=output[i]["text"]) for j, i in enumerate(ids(name))]
        write(dest/"RUBRIC.md", (HERE/"G_BLIND.md").read_text())
        write(dest/"items.json", json.dumps(items, ensure_ascii=False, indent=2)+"\n")
        print(name, len(items), sha256((dest/"items.json").read_bytes()).hexdigest())


def freeze(folder):
    grades = {}
    for panel in PANELS:
        vals = (folder/panel/"grades.txt").read_text().split()
        if len(vals) != 16 or not all(re.fullmatch(r"[01]{3}", v) for v in vals):
            raise ValueError(f"{panel} requires 16 binary triples")
        grades.update(dict(zip(ids(panel), vals, strict=True)))
    assert len(grades) == 32
    write(HERE/"ratings.json", json.dumps(grades, indent=2, sort_keys=True)+"\n")
    print("Fixed ratings", len(grades), sha256((HERE/"ratings.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path)
    opt = parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--make", type=Path)
    opt.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.make:
        make(args.make, args.folder)
    else:
        freeze(args.folder)
