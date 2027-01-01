"""Diagnostic length curve on the corresponding prefixes of a fixed article lattice."""

from pathlib import Path
import argparse
import json
from wassermark.meaning_text import words
from research.mixtures212.probe import article
from .observation import table
from .check import evaluate


def prefix(doc, n):
    ends = [row["start"] + len(row["values"][0]["text"]) for row in doc["rows"]]
    j = min(
        range(len(ends)),
        key=lambda i: (abs(len(words(doc["text"][: ends[i]])) - n), ends[i]),
    )
    return dict(doc, text=doc["text"][: ends[j]], rows=doc["rows"][: j + 1])


def run(root, archive, out, indices):
    data = []
    for i in indices:
        doc = article(root, i)
        F = table(
            [doc], [archive / f"{i // 5 * 5}.jsonl", archive / f"more{i}.jsonl"]
        ).__getitem__
        for n in (500, 750):
            part = prefix(doc, n)
            result = evaluate(part, F, "cycle", 9, True)
            data.append(
                dict(index=i, n=n, actual=len(words(part["text"])), method=result)
            )
    out.write_text(json.dumps(data) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "archive", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("indices", nargs="+", type=int)
    run(**vars(p.parse_args()))
