"""Generate and validate the S36-EN masked review packets before signal scoring."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from wassermark.qwen25 import chat_text
from .workload import HERE, QUESTIONS as TASKS, jobs

MODELS=("ar","fast")
ARMS=("clockmark","kgw","plain","tracks")

DIGEST = "31df88514e57fc805e826a03ef291b273a8b335025a64508bdca599e0619f978"
ORDER = [(m, a) for m in MODELS for a in ARMS]
REVIEWERS = ("methods", "diffusion", "semantic", "coord")
WEIGHTS = {"ar":"Qwen2.5-7B-Instruct", "fast":"Fast_dLLM_v2_7B"}


def permutation(i):
    return [ORDER[j] for j in np.random.default_rng([635391,i]).permutation(len(ORDER))]


def raw(root, models):
    data = (HERE / "gpu_input.jsonl").read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Fixed packet changed")
    batch = [json.loads(line) for line in data.splitlines()]
    assert batch == list(jobs()) and len(batch) == 48
    run = json.loads((root / "run.json").read_bytes())
    assert run["experiment"] == "S36-EN" and run["data"] == DIGEST
    assert (run["limit"],run["temp"],run["top"]) == (320,.75,64)
    assert run["counts"] == dict.fromkeys(ARMS,12)
    rows = {}
    for family in MODELS:
        tok = Tokenizer.from_file(str(models / WEIGHTS[family] / "tokenizer.json"))
        for job, line in zip(batch, (root / f"{family}.jsonl").read_bytes().splitlines(), strict=True):
            r = json.loads(line)
            i, a = r["source"], r["arm"]
            assert all(r[k] == v for k,v in job.items() if k not in ("system","prompt"))
            assert r["model"] == family and (i,family,a) not in rows
            assert 0 <= r["tokens"] == len(r["ids"]) <= 320
            assert r["seconds"] > 0 and r["capped"] == (r["tokens"] == 320)
            assert tok.decode(r["ids"]).strip().rstrip("\ufffd") == r["text"]
            prefix = chat_text(job["prompt"], job["system"])
            assert r["prompt_tokens"] == len(tok.encode(prefix,add_special_tokens=False).ids)
            rows[i,family,a] = r
    assert len(rows) == 96
    return rows, run


def question(rows,i):
    out=[TASKS[i]]
    for slot,(m,a) in enumerate(permutation(i),start=1):
        out.append(f"{slot}. {rows[i,m,a]['text']}")
    return "\n\n".join(out)+"\n"


def safe_write(path, text):
    if path.exists() and path.read_text() != text:
        raise ValueError(f"Different content at {path}")
    path.write_text(text)


def make(rows, folder):
    files = []
    for i in range(len(TASKS)):
        base = folder / REVIEWERS[i//3]
        base.mkdir(parents=True, exist_ok=True)
        safe_write(base/"RUBRIC.md", (HERE/"BLIND.md").read_text())
        path = base / f"{i+1:02}.txt"
        safe_write(path, question(rows, i))
        files.append(sha256(path.read_bytes()).hexdigest())
    print(len(files),sha256("".join(files).encode()).hexdigest())
    return files


def ratings(folder, group=None):
    grades = {}
    for i in range(len(TASKS)):
        reviewer = REVIEWERS[i//3]
        if group is not None and group != reviewer:
            continue
        path = folder / reviewer / f"r{i+1:02}.txt"
        items = path.read_text().split()
        if len(items) != 8 or not all(re.fullmatch(r"[01]{2}", x) for x in items):
            raise ValueError(f"Expected eight binary grades of length two in {path}")
        grades[i] = items
    return grades


def freeze(folder):
    grades = ratings(folder)
    assert len(grades) == 12
    safe_write(HERE/"ratings.json", json.dumps(grades, indent=2)+"\n")
    print("Frozen",sum(map(len,grades.values())),"grades")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--make", nargs=2, type=Path, metavar=("GPU_ROOT", "MODELS"))
    ap.add_argument("--check", choices=REVIEWERS)
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    if args.make:
        make(raw(*args.make)[0], args.folder)
    if args.check:
        print(sum(map(len, ratings(args.folder, args.check).values())), "grades checked")
    if args.freeze:
        freeze(args.folder)
