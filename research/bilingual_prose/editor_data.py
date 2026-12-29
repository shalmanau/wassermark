"""Reconcile S20c editor outputs with the frozen batch and prepare blind packets."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .editor_tasks import ARMS, HERE, KEYS, PROMPTS, TOPICS, labels
from .prepare import sha

EDITS = ("translate", "paraphrase")
VIEWS = ("original",) + EDITS


def read_jsonl(path):
    return [json.loads(v) for v in path.read_bytes().splitlines()]


def read_run(root):
    run = json.loads((root / "run.json").read_bytes())
    spec = json.loads((HERE.parent / "rewriter4/source.json").read_bytes())
    plan = json.loads((HERE / "gpu.json").read_bytes())
    if (run["revision"], run["model"]) != (spec["revision"], spec["repo"]):
        raise ValueError("Unexpected editor revision")
    packet = HERE / "gpu_input.jsonl"
    if not sha(packet) == run["data"] == plan["args"][-1]:
        raise ValueError("Input digest mismatch")
    sources = read_jsonl(packet)
    outputs = read_jsonl(root / "outputs.jsonl")
    ids = {row["id"]: row for row in outputs}
    assert len(sources) == len(outputs) == len(ids) == run["n"] == len(labels())
    assert sorted(ids) == [r["id"] for r in sources] == list(range(len(ids)))
    data = {}
    for src, label in zip(sources, labels(), strict=True):
        topic, arm, seed, edit = label
        out = ids[src["id"]]
        assert out["limit"] == src["limit"]
        assert (src["instruction"], src["limit"]) == PROMPTS[topic][edit]
        assert isinstance(out["text"], str) and isinstance(out["capped"], bool)
        group = data.setdefault((topic, arm, seed), {"original": src["input"]})
        assert src["input"] == group["original"] and edit not in group
        group[edit] = out["text"]
        group[edit + "_id"] = src["id"]
        group[edit + "_capped"] = out["capped"]
    assert len(data) == 74 and all(set(VIEWS) <= set(group) for group in data.values())
    return run, data


def blind_labels(topic):
    block = [(topic, arm, seed) for seed in KEYS[:2] for arm in ARMS[:-1]]
    rng = np.random.default_rng(625121 + TOPICS.index(topic))
    return [block[i] for i in rng.permutation(len(block))]


def prepare_blind(root, data):
    rubric = (HERE / "EDITOR_AUDIT.md").read_text().split("## Задание")[1].split("## Подсчёт")[0].strip()
    for topic in TOPICS:
        out = root / topic
        out.mkdir(parents=True, exist_ok=True)
        packet = []
        for i, label in enumerate(blind_labels(topic), 1):
            packet.append(dict(id=i, **{k: data[label][k] for k in VIEWS}))
        (out / "packet.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n")
        (out / "rubric.md").write_text(rubric + "\n")
        print(topic, sha(out / "packet.json"))


def audit(root, data):
    result = []
    for topic in TOPICS:
        folder = root / topic
        grades = json.loads((folder / "grades.json").read_bytes())
        packet = json.loads((folder / "packet.json").read_bytes())
        rows = {g["id"]: g for g in grades}
        assert len(grades) == len(rows) == len(packet) == 6 and set(rows) == set(range(1, 7))
        for i, label in enumerate(blind_labels(topic), 1):
            g = rows[i]
            assert packet[i-1]["id"] == i
            assert all(packet[i-1][v] == data[label][v] for v in VIEWS)
            assert all(re.fullmatch(r"[01]{3}", g[v]) for v in VIEWS)
            if any(g[v] != "111" for v in VIEWS):
                assert g["notes"].strip()
            result.append(dict(topic=topic, arm=label[1], seed=label[2],
                               **{v:g[v] for v in VIEWS}, notes=g["notes"]))
    totals = {}
    for arm in (*ARMS[:-1], "all"):
        block = [row for row in result if row["arm"] == arm or arm == "all"]
        totals[arm] = {view: dict(axes=[sum(row[view][j] == "1" for row in block)
                                        for j in range(3)],
                                  full=sum(row[view] == "111" for row in block),
                                  joint=sum(row[view] == row["original"] == "111" for row in block))
                       for view in VIEWS}
    return dict(totals=totals, data=result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("blind", type=Path)
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    run, data = read_run(args.run)
    if args.collect:
        result = audit(args.blind, data)
        (HERE / "editor_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(result["totals"])
    else:
        prepare_blind(args.blind, data)
