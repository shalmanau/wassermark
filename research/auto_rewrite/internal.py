"""Bundle the 12 model drafts and admissible variants, without source passages."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .drafts import HERE,dump,load
from .judge import availability


def compact(path,documents):
    with path.open("w",encoding="utf-8") as out:
        for doc in documents:
            out.write(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")


def material(path):
    return [json.loads(r) for r in Path(path).read_text(encoding="utf-8").splitlines()]


def package(folder):
    report,docs = {},[]
    for stage in ("pilot","rest"):
        summary = load(folder/f"{stage}_summary.json")
        raw = load(folder/f"{stage}_paws.json")
        stats = load(folder/f"{stage}_scored.json")
        group = stats.pop("documents")
        issues = Counter()
        for row in group:
            for slot in row["slots"]:
                slot["attempted"] = len(slot.pop("generated"))
                issues.update(slot["issues"])
                issues["attempted"] += slot["attempted"]
                issues["lexical"] += len(slot["eligible"])
                issues["full"] += sum(o["keep"] for o in slot["eligible"])
        docs += group
        result = {k:v for k,v in summary.items() if k!="rows"}
        report[stage] = dict(**result,versions=raw["versions"],counts=dict(issues))
        print(stage,issues)
    docs.sort(key=lambda d:d["id"])
    assert [r["id"] for r in docs]==list(range(12))
    report["drafts"] = []
    for doc in docs:
        n = len(doc["slots"])
        kept = [1+sum(opt["keep"] for opt in slot["eligible"]) for slot in doc["slots"]]
        bare = [1+len(slot["eligible"]) for slot in doc["slots"]]
        methods = {k:availability(v) for k,v in dict(original=[1]*n,pair=[min(2,c) for c in kept],
                                                   lexical=bare,full=kept).items()}
        report["drafts"].append(dict(id=doc["id"],model=doc["model"],n=n,methods=methods))
    dump(HERE/"internal_counts.json",report)
    compact(HERE/"internal.jsonl",docs)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    package(**vars(p.parse_args()))
