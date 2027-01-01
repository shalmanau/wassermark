"""Decode the discovered frame pairs. All examples remain local."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def decode(vocab, value):
    out = []
    while value:
        out.append(vocab[value & 65535])
        value >>= 16
    return tuple(reversed(out))


def pairs(folder):
    vocab = json.loads((folder / "vocab.json").read_text())
    with (folder / "frames.txt").open() as stream:
        for line in stream:
            a, b, na, nb, ca, cb, shared, mass, shell = map(int, line.split())
            left, right, context = [decode(vocab, x) for x in (a, b, shell)]
            yield dict(
                a=" ".join(left),
                b=" ".join(right),
                count=[na, nb],
                frames=[ca, cb],
                common=shared,
                mass=mass,
                overlap=shared / max(ca, cb) if a else shared / cb,
                dice=2 * shared / (ca + cb) if a else shared / cb,
                sample=" ".join(context[:2] + ("...",) + context[2:]),
            )


def report(folder, mode="common", top=75, family="all"):
    def score(p):
        return p[mode], p["common"], p["a"], p["b"]

    rows = sorted(pairs(folder), key=score, reverse=True)
    k = 0
    for p in rows:
        a, b = p["a"], p["b"]
        if family == "optional" and a:
            continue
        if family == "paired" and not a:
            continue
        if family == "phrase" and (not a or " " not in b):
            continue
        if family == "single" and (not a or " " in b):
            continue
        if family == "multi" and (a or " " not in b):
            continue
        if family == "reverse" and (not a or sorted(a.split()) != sorted(b.split())):
            continue
        print(
            a or "∅", b, p["common"], p["mass"],
            "%.4f" % p["overlap"], p["sample"], sep="\t"
        )
        k += 1
        if k >= top:
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--mode", default="common")
    cli.add_argument("--top", type=int, default=75)
    cli.add_argument("--family", default="all")
    report(**vars(cli.parse_args()))
