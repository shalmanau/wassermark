"""Balanced S13 audit assignment. Contains no detector calls."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np

from .gpu_data import PROMPTS, make

HERE = Path(__file__).parent
ARMS = ("plain", "marked")
MODELS = ("ar", "fast")
READERS = ("methods", "diffusion")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def dump(path: Path, obj) -> str:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    return digest(path)


def load(path: Path) -> list:
    return [json.loads(row) for row in path.read_text().splitlines() if row.strip()]


def inputs(paths: tuple[Path, Path]) -> tuple[dict, list[dict]]:
    prompts, truth = make()
    expected = {(r["source"], r["arm"]): r for r in prompts}
    outputs = {}
    seen = set()
    for model, path in zip(MODELS, paths, strict=True):
        records = load(path)
        if len(records) != len(expected):
            raise ValueError(f"{model} missing generations")
        for r in records:
            key = (r["source"], r["arm"])
            if key not in expected or (model, key) in seen:
                raise ValueError("unrecognized or duplicate task")
            if not isinstance(r["text"], str):
                raise ValueError("missing text")
            if "seed" in r and r["seed"] != expected[key]["seed"]:
                raise ValueError("seed mismatch")
            seen.add((model, key))
            outputs["/".join((model, *key))] = r
    return outputs, truth


def assignment() -> dict:
    rng = np.random.default_rng(1651331)
    diagonal = rng.permutation([0, 0, 0, 1, 1, 1])
    tasks = {}
    for member, name in enumerate(READERS):
        keys = []
        for d in range(len(PROMPTS)):
            for m, model in enumerate(MODELS):
                arm = ARMS[(member + int(diagonal[d]) + m) % 2]
                keys.append(f"{model}/s13-{d:02d}/{arm}")
        tasks[name] = list(map(str, rng.permutation(keys)))
    return tasks


def prepare(ar: Path, fast: Path, folder: Path):
    groups = assignment()
    outputs, truth = inputs((ar, fast))
    questions = {r["source"]: r["question"] for r in truth}
    if set(outputs) != {k for g in groups.values() for k in g}:
        raise ValueError("sample size mismatch")
    stamps = dict(ar=digest(ar), fast=digest(fast), readers={})
    for name in READERS:
        sub = folder / name
        sub.mkdir(parents=True, exist_ok=True)
        if any((sub / file).exists() for file in ("input.json", "grades.json", "ru.json")):
            raise ValueError("will not overwrite an existing blind packet")
        todo = [dict(id=i, question=questions[outputs[k]["source"]], text=outputs[k]["text"])
                for i, k in enumerate(groups[name])]
        for item in ("RUBRIC.md", "TRANSLATE.md"):
            shutil.copyfile(HERE / item, sub / item)
        stamps["readers"][name] = dump(sub / "input.json", todo)
    print(dump(folder / "audit_meta.json", stamps))


def collect(folder: Path) -> dict:
    fields = ("answers", "calculation", "natural", "complete", "repetitive")
    result = {}
    meta = json.loads((folder / "audit_meta.json").read_text())
    for name, keys in assignment().items():
        sub = folder / name
        if digest(sub / "input.json") != meta["readers"][name]:
            raise ValueError("blind packet changed")
        grades, translations = (json.loads((sub / file).read_text()) for file in ("grades.json", "ru.json"))
        for table in (grades, translations):
            if sorted(r["id"] for r in table) != list(range(len(keys))):
                raise ValueError("missing review")
            table.sort(key=lambda x: x["id"])
        for key, grade, ru in zip(keys, grades, translations, strict=True):
            if not all(type(grade[f]) is bool for f in fields) or not isinstance(ru["text"], str):
                raise ValueError("malformed review")
            score = all(grade[f] for f in fields[:-1])
            result[key] = dict(reader=name, id=grade["id"], good=score, ru=ru["text"], grade=grade)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ar", "fast", "folder"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
