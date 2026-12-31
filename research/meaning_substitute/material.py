"""Reproduce the corpus edge order. No examples or evaluation articles as input."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random


def edges(graph, spans):
    rows = [
        ("L", r["a"], r["b"])
        for r in graph
        if r["n"] >= 10 and min(r["x"], r["y"]) >= 1 and r["shared"] + r["syn"] >= 2
    ]
    rows.extend(
        ("P", a, b)
        for a, b, x, y, h, q in spans
        if (" " in a or " " in b)
        and x + y >= 30
        and min(x, y) >= 1
        and h >= 4
        and q >= 0.68
    )
    random.Random(15401).shuffle(rows)
    return rows


def digest(rows):
    return sha256(
        json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("graph", type=Path)
    cli.add_argument("spans", type=Path)
    opt = cli.parse_args()
    rows = edges(json.loads(opt.graph.read_bytes()), json.loads(opt.spans.read_bytes()))
    print(len(rows), digest(rows))
    for k in range(0, len(rows), 10):
        print(f"{k:04} " + " | ".join(f"{a}~{b}" for _, a, b in rows[k : k + 10]))
