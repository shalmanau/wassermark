"""Exploratory retest of the already published isolate rule. Preserve all failures."""

import json
import argparse
from pathlib import Path
from .fresh import forward, verify_inputs
from random import Random
from .isolate import sample, read, prepared
from .routes import stable
from research.density221.code import TAGS, choose
from research.landmark214.check import draw
from research.landmark214.graph import separated
from research.mixtures212.probe import materialize


def wider(doc, F):
    """Same control byte as in S221. No picking a different tag."""
    view, groups = prepared(doc, F)
    rows = stable(view, groups, 24)
    payload = draw(doc, 16)
    count, take = choose(rows, 16, payload) if all(rows) else (0, None)
    result = dict(target=payload, reachable=count, present=take is not None)
    if take:
        assert separated(view, take)
        target = (payload << 8) | TAGS[16]
        rng = Random(214000 + int(doc["id"]))
        for mask in [0, -1] + [rng.getrandbits(len(take)) for _ in range(8)]:
            s = materialize(doc, take, mask)
            assert read(s, F) % (1 << 24) == target
        result["choices"] = [v.j for v in take]
    return result


def run(root, out, ready_only=False):
    data = []
    for i in range(10):
        src = root / f"{i}.json"
        if ready_only and not src.exists():
            continue
        doc = json.loads(src.read_bytes())
        F = forward(root / f"{i}.jsonl")
        verify_inputs(doc, F)
        try:
            row = sample(doc, F)
            row["checked16"] = wider(doc, F)
        except ValueError as exc:
            if str(exc) not in {
                "Possible cross-row lock",
                "Changed sentence boundary",
                "The fixed line partition must be preserved",
            }:
                raise
            row = dict(index=i, refusal=str(exc), tests=[])
        row["id"] = doc["id"]
        data.append(row)
        print(i, [(v["reachable"], v["present"]) for v in row["tests"]], flush=True)
    out.write_text(json.dumps(data) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ready-only", action="store_true")
    run(**vars(p.parse_args()))
