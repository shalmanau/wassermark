"""Fresh article test of interval embedding on previously held-out utterances."""

import argparse
from pathlib import Path
import json
from collections import Counter
from research.holdout198.cache import documents, fetch
from research.holdout198.attacks import local
from wassermark.meaning_native import safe_bank, prepare
from . import send


def score(a, b):
    if b is None:
        return "miss"
    return "ok" if a == b else "wrong"


def run(root, phrases, dest, start, stop, offset):
    words = json.loads(phrases.read_bytes())
    grouped = {k: [msg for n, tid, msg in words if n == k] for k in range(1, 4)}
    with dest.open("w") as f:
        for i, did, n, t in documents(
            root / "test.jsonl", start, stop, [1000, 750, 500]
        ):
            raw, _ = fetch(root / "cache" / str(n) / (did + ".json"), t)
            bank = safe_bank(t, prepare(t, raw))
            space = send.prepare(t, bank)
            r = dict(id=did, n=n, rank=space.space.rank, trials=[])
            for size in (1, 2, 3):
                for j in range(3):
                    index = offset + (i - start) * 3 + j
                    msg = grouped[size][index]
                    a, b = space.send(msg)
                    cell = dict(size=size, index=index)
                    for key, wide, q in (("cell", False, a), ("all", True, b)):
                        if not q:
                            continue
                        attacks = local(q.text, did)
                        cell[key] = dict(
                            edits=len(q.edits),
                            word=score(msg, send.decode(attacks["word"], wide)),
                            drop=score(msg, send.decode(attacks["drop"], wide)),
                        )
                    r["trials"].append(cell)
            print(json.dumps(r), file=f, flush=True)
            print(i, n, flush=True)


def table(file):
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    for size in (1, 2, 3):
        for n in (1000, 750, 500):
            print(n, size, end=" ")
            for key in ("cell", "all"):
                c = Counter(
                    v[key]["word"]
                    for row in rows
                    if row["n"] == n
                    for v in row["trials"]
                    if v["size"] == size and key in v
                )
                print(sum(c.values()), c["ok"], c["wrong"], end=" ")
            print()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "phrases", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--start", type=int, default=80)
    p.add_argument("--stop", type=int, default=160)
    p.add_argument("--offset", type=int, default=300)
    args = p.parse_args()
    run(**vars(args))
    table(args.dest)
