"""Reproducible, text-blind RU evaluation of a frozen local writer and reader.

Use from the repository root with PYTHONPATH=src:. . Output includes local
review files with Wikimedia material. Commit only the compact measurements.
"""

from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

from wassermark.meaning_boundary import bound
from wassermark.meaning_editor import Editor
from wassermark.meaning_native import propose, prepare, write
from wassermark.meaning_literal import local_required as required
from wassermark.meaning_text import Edit, apply, words

FAMILIES = ("flex", "forms", "reference", "substitute", "legacy", "dense", "attribution", "values")


def loads(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def trials(did):
    rng = 154000 + int(did)
    yield from (("raw" + str(a), random.Random(rng + a).randbytes(4).hex()) for a in range(3))
    yield "ascii", "test"
    yield "ru", "да"
    yield "mixed", "dQ4!"
    yield "zero", "00000000"
    yield "ones", "ffffffff"


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n")


def changes(t, packet):
    if not packet:
        return []
    out = []
    for e in packet.edits:
        a, b = e.start, e.end
        item = dataclasses.asdict(e)
        item["before"] = t[a:b]
        item["window"] = (
            t[max(a - 80, 0) : a] + "[" + t[a:b] + " → " + e.text + "]" + t[b : b + 80]
        ).replace("\n", " ")
        out.append(item)
    return out


class Receiver:
    def __init__(self):
        # The working directory and environment can contain packages.
        # The receiver has no access to the data via its input protocol.
        self.process = subprocess.Popen(
            [sys.executable, "-m", "research.meaning_native.blind"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def verify(self, text, message):
        self.process.stdin.write(json.dumps(text, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        out = json.loads(self.process.stdout.readline())
        for test, data in out.items():
            value = data.pop("value", None)
            data["exact"] = value == message and data["status"] == "ok"
            data["wrong"] = value != message and data["status"] == "ok"
        return out

    def close(self):
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError("reader failed")


def propose_timed(editor, text):
    start = time.monotonic()
    pools = propose(editor, text)
    elapsed = time.monotonic() - start
    return pools, elapsed


def experiment(args, *, workload=trials, width=required, writer=None):
    editor = Editor(args.models, threads=args.threads)
    rows = loads(args.source)
    receiver = Receiver()
    dest = args.dest
    dest.mkdir(exist_ok=True, parents=True)
    save(
        dest / "options.json",
        dict(
            parameters={k: str(v) for k, v in vars(args).items()},
            sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        ),
    )
    try:
        for i, row in enumerate(rows):
            if not args.start <= i < args.stop:
                continue
            t = row["text"]
            did = row["id"]
            if args.cached:
                data = json.loads((args.cached / (did + ".bank")).read_bytes())
                pools = {k: [Edit(**e) for e in v] for k, v in data.items()}
                timer = None
            else:
                pools, timer = propose_timed(editor, t)
                save(
                    dest / (did + ".bank"),
                    {k: [dataclasses.asdict(e) for e in v] for k, v in pools.items()},
                )
            ops = [e for kind, group in pools.items() for e in group if kind not in args.drop]
            tick = time.monotonic()
            bank = prepare(t, ops, compose=not args.simple)
            prep = time.monotonic() - tick
            cap = bound(t, bank)
            stats = dict(
                index=i,
                id=did,
                words=len(words(t)),
                pools={k: len(v) for k, v in pools.items()},
                proposals=timer,
                prepare=prep,
                capacity=round(cap, 3),
                choices=len(bank),
                trials={},
            )
            for name, m in workload(did):
                if args.only and name not in args.only:
                    continue
                start = time.monotonic()
                q = (writer or write)(t, m, bank, protect=not args.compact)
                elapsed = time.monotonic() - start
                rec = dict(changes=0, required=width(m), seconds=elapsed, ok=False)
                if q:
                    assert apply(t, q.edits) == q.text
                    assert words(t) != words(q.text)
                    read = receiver.verify(q.text, m)
                    rec.update(
                        ok=read["copy"]["exact"],
                        changes=len(q.edits),
                        width=q.width,
                        cost=round(sum(e.cost for e in q.edits), 3),
                        protected=q.protected,
                        modes=Counter(e.kind for e in q.edits),
                        reading=read,
                        sha256=hashlib.sha256(q.text.encode()).hexdigest(),
                    )
                    if name == "raw0" or args.keep:
                        stem = dest / (did + "." + name)
                        stem.with_suffix("." + name + ".txt").write_text(q.text)
                        save(stem.with_suffix("." + name + ".diff"), changes(t, q))
                stats["trials"][name] = rec
            save(dest / (did + ".record"), stats)
            flags = "".join(
                ("+" if v["protected"] else "x") if v["ok"] else "-"
                for v in stats["trials"].values()
            )
            print(i, did, round(cap, 1), flags, round(timer or 0, 1), flush=True)
    finally:
        receiver.close()
    with (dest / "metrics.jsonl").open("w") as stream:
        for row in rows:
            path = dest / (row["id"] + ".record")
            if path.exists():
                stream.write(path.read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "source", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--cached", type=Path)
    p.add_argument("--only", nargs="+")
    p.add_argument("--drop", nargs="+", default=[])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=1_000_000)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--keep", action="store_true")
    p.add_argument("--compact", action="store_true")
    p.add_argument("--simple", action="store_true")
    experiment(p.parse_args())
