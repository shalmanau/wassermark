"""Reapply published blind judgements and fragment substitutions to a fresh panel."""

import argparse
from pathlib import Path
from .report import load, save, reduce
from .study import digest


def replay(root, panel, reference, out):
    info = load(panel / "assignment.json")
    scores = {r["case"]: r for r in load(reference / "votes.json")}
    assert set(scores) == set(info["key"])
    for who in ("one", "two"):
        votes = []
        for entry in load(panel / who / "template.json"):
            q = scores[entry["case"]]
            assert all(q[k] == v for k, v in info["key"][entry["case"]].items())
            votes.append({k: q.get(k, v) for k, v in entry.items()})
        save(panel / who / "review.json", votes)
    edits = {q["case"]: q for q in load(reference / "changes.json")}
    updates = load(panel / "change" / "template.json")
    for e in updates:
        item = edits[e["case"]]
        assert item["id"] == info["edits"][e["case"]] and item["hash"] == digest(
            e["text"]
        )
        e.update(word=item["word"], phrase=item["phrase"])
    save(panel / "change" / "review.json", updates)
    reduce(root, panel, out, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "panel", "reference", "out"):
        p.add_argument(name, type=Path)
    replay(**vars(p.parse_args()))
