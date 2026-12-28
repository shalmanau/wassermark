"""Deterministic C4 mini-batch for compatible AR and MDLM continuations."""
from pathlib import Path
import argparse
import hashlib
import json
import random


def sample(path, n=120, seed=2831):
    rows = []
    seen = set()
    for i, line in enumerate(path.read_text().splitlines()):
        s = json.loads(line)["prompt"].strip()
        if len(s.split()) < 17 or len(s) > 250 or s in seen or "@" in s or "http" in s:
            continue
        seen.add(s)
        rows.append({"id": f"c4:{i}", "prompt": s})
    return random.Random(seed).sample(rows, n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="MarkLLM/dataset/c4/processed_c4.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=120)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text("".join(json.dumps(r)+"\n" for r in sample(args.input, args.count)))
    for p in (args.input, args.output):
        print(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
