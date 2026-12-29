"""Generate and validate the S27 masked review packets before signal scoring."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from wassermark.qwen25 import chat_text
from .workload import ARMS, HERE, MODELS, TASKS, cast, jobs

DIGEST = "bf31fbe95571e53b06358f9a5bf5a3f4a5edac6c900333d0b12e28ef725d7c26"
ORDER = [(m, a) for m in MODELS for a in ARMS]
REVIEWERS = ("methods", "diffusion", "coord")
WEIGHTS = {"ar":"Qwen2.5-7B-Instruct", "fast":"Fast_dLLM_v2_7B"}


def permutation(i):
    return [ORDER[j] for j in np.random.default_rng([737836,i]).permutation(len(ORDER))]


def raw(root, models):
    data = (HERE / "gpu_input.jsonl").read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Fixed packet changed")
    batch = [json.loads(line) for line in data.splitlines()]
    assert batch == jobs() and len(batch) == 36
    run = json.loads((root / "run.json").read_bytes())
    assert run["experiment"] == "S27" and run["data"] == DIGEST
    assert (run["limit"],run["temp"],run["top"]) == (224,.6,64)
    assert run["counts"] == dict.fromkeys(ARMS,12)
    rows = {}
    for family in MODELS:
        tok = Tokenizer.from_file(str(models / WEIGHTS[family] / "tokenizer.json"))
        for job, line in zip(batch, (root / f"{family}.jsonl").read_bytes().splitlines(), strict=True):
            r = json.loads(line)
            i, a = r["source"], r["arm"]
            assert all(r[k] == v for k,v in job.items() if k not in ("system","prompt"))
            assert r["model"] == family and (i,family,a) not in rows
            assert 0 <= r["tokens"] == len(r["ids"]) <= 224
            assert r["seconds"] > 0 and r["capped"] == (r["tokens"] == 224)
            assert tok.decode(r["ids"]).strip().rstrip("\ufffd") == r["text"]
            prefix = chat_text(job["prompt"], job["system"])
            assert r["prompt_tokens"] == len(tok.encode(prefix,add_special_tokens=False).ids)
            rows[i,family,a] = r
    assert len(rows) == 72
    return rows, run


def question(rows, i):
    task, beats = TASKS[i]
    out = [task]
    for slot, (m,a) in enumerate(permutation(i), start=1):
        roles = [" / ".join((*who, beat)) for who,beat in zip(cast(i,a), beats, strict=True)]
        out.append(f"{slot}. Имя / город / вещь / действие\n"+"\n".join(roles)
                   +"\n\nТекст\n"+rows[i,m,a]["text"]+"\n\nКонец текста.")
    return "\n\n".join(out)+"\n"


def safe_write(path, text):
    if path.exists() and path.read_text() != text:
        raise ValueError(f"Different content at {path}")
    path.write_text(text)


def make(rows, folder):
    files = []
    for i in range(len(TASKS)):
        base = folder / REVIEWERS[i//4]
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
        reviewer = REVIEWERS[i//4]
        if group is not None and group != reviewer:
            continue
        path = folder / reviewer / f"r{i+1:02}.txt"
        items = path.read_text().split()
        if len(items) != 6 or not all(re.fullmatch(r"[01]{5}", x) for x in items):
            raise ValueError(f"Expected six binary grades of length five in {path}")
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
