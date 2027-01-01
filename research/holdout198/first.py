"""Exploratory: mechanical substitution restricted to a prefix, same choice policy."""

import argparse
import json
from pathlib import Path
from random import Random

from research.holdout198.attacks import position
from research.holdout198.study import read
from wassermark.meaning_text import _pieces


def attack(text, did):
    p = _pieces(text)
    head = text[: p.ends[min(64, len(p.ends)) - 1]]
    s, j, _ = position(head, did)
    assert j < 64
    replacement = "пример" if s.tokens[j] != "пример" else "случай"
    return text[: p.starts[j]] + replacement + text[p.ends[j] :], j


def upstream(folder, checkout, bert):
    import torch
    from research.meaning_baseline106.runner import (
        MODEL_SHA,
        verify,
        upstream as load,
        read as get,
    )

    for name, digest in MODEL_SHA.items():
        verify(bert / name, digest)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ctor = load(checkout)
    model = ctor(str(bert))
    rows = json.loads((folder / "summary.json").read_text())
    out = []
    for i, r in enumerate(rows):
        if not r["clean"]:
            continue
        did = r["id"]
        bits = format(
            int.from_bytes(Random(154000 + int(did)).randbytes(4), "big"), "032b"
        )
        t = (folder / (did + ".txt")).read_text()
        damaged, j = attack(t, did)
        y = get(model, damaged, 32)["bits"]
        _, index, _ = position(t, did)
        out.append(
            dict(
                id=did,
                word=j,
                original=index,
                within=index < r["words_prefix"],
                result="ok" if y == bits else ("wrong" if len(y) == 32 else "miss"),
            )
        )
        print(i, flush=True)
    return out


def ours(folder):
    out = []
    for i in range(80):
        row = json.loads((folder / f"{i:03d}-1000.metrics").read_text())
        did = row["id"]
        msg = Random(154000 + int(did)).randbytes(4).hex()
        for method in ("new", "old", "forceG", "fixedN", "fixedP", "fixedR"):
            if row["trials"][method + "-raw0"]["clean"] != "ok":
                continue
            t = (folder / f"{did}-{method}.txt").read_text()
            damaged, j = attack(t, did)
            result = read(method, damaged, msg)[0]
            out.append(dict(id=did, method=method, word=j, result=result))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--models", nargs=2, type=Path)
    a = p.parse_args()
    o = upstream(a.folder, *a.models) if a.models else ours(a.folder)
    a.dest.write_text(json.dumps(o, indent=2) + "\n")
