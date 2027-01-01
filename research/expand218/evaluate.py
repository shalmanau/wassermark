"""Measure the number of robust alternatives and actual blind deliveries, S218."""

from pathlib import Path
import argparse
import json
from math import log2, prod
from statistics import median

from research.landmark214.check import evaluate, restrict
from research.landmark214.graph import available, Multi
from research.landmark214.observation import table
from research.landmark214.short import prefix
from research.mixtures212.probe import article
from wassermark.meaning_text import Edit, apply, words
from .generate import render


def truncate(doc):
    return dict(
        doc, rows=[dict(r, values=r["values"][: r["old"]]) for r in doc["rows"]]
    )


def score(doc, F):
    reader = Multi(F, 9, "cycle")
    groups = restrict(
        doc, [[v for v in group if not v.drift] for group in available(doc, reader)]
    )
    alphabet = [len({v.original for v in group}) for group in groups]
    cap = prod(alphabet)
    metrics = evaluate(doc, F, "cycle", 9, True)
    metrics.update(
        words=len(words(doc["text"])),
        forms=sum(len(r["values"]) for r in doc["rows"]),
        bound=log2(cap) if cap else None,
        counts=alphabet,
    )
    for result in metrics["trials"]:
        if not result["present"]:
            continue
        selected = [
            r["values"][j]
            for r, j in zip(doc["rows"], result["choices"], strict=True)
            if j
        ]
        edits = [Edit(**e) for v in selected for e in v.get("ops", [v["edit"]])]
        assert apply(doc["text"], edits) == apply(
            doc["text"], [Edit(**v["edit"]) for v in selected]
        )
        result["edits_true"] = len(edits)
        result["edited_pairs"] = sum(len(v.get("ops", [])) == 2 for v in selected)
    return metrics


def run(root, archive, plus, out, indices):
    original = [article(root, i) for i in indices]
    extended = [article(plus, i) for i in indices]
    paths = [
        p
        for i in indices
        for p in (
            archive / f"{i // 5 * 5}.jsonl",
            archive / f"more{i}.jsonl",
            plus / f"{i}.jsonl",
        )
    ]
    F = table(original + extended, list(dict.fromkeys(paths))).__getitem__
    data = []
    for i, doc in zip(indices, extended, strict=True):
        for row in doc["rows"]:
            for v in row["values"][row["old"] :]:
                edits = [Edit(**s) for s in v["ops"]]
                assert (
                    render(row["values"][0]["text"], row["start"], edits) == v["text"]
                )
        for n in (1000, 750, 500):
            part = prefix(doc, n) if n < 1000 else doc
            base = score(truncate(part), F)
            extra = score(part, F)
            data.append(dict(index=i, id=doc["id"], n=n, base=base, extra=extra))
            if n == 1000:
                print(
                    i,
                    base["bound"],
                    extra["bound"],
                    base["calls"],
                    extra["calls"],
                    flush=True,
                )
    out.write_text(json.dumps(data) + "\n")
    summarize(data)


def summarize(data):
    for n in (1000, 750, 500):
        pairs = [d for d in data if d["n"] == n]
        groups = [
            d
            for d in pairs
            if all(d[s]["bound"] is not None for s in ("base", "extra"))
        ]
        print(
            n,
            "paired",
            len(groups),
            "median gain",
            median(d["extra"]["bound"] - d["base"]["bound"] for d in groups)
            if groups
            else None,
        )
        for tag in ("base", "extra"):
            print(tag, "median calls", median(d[tag]["calls"] for d in pairs))
            for v in zip(*(d[tag]["trials"] for d in pairs), strict=True):
                good = [item for item in v if item["present"]]
                print(
                    v[0]["width"],
                    v[0]["guard"],
                    len(good),
                    "edits",
                    median(q["edits_true"] for q in good) if good else None,
                    "full",
                    sum(q.get("reachable", 0) == 1 << q["width"] for q in good),
                )
        print(
            "union",
            [
                sum(a["present"] or b["present"] for a, b in g)
                for g in zip(
                    *(
                        list(zip(d["base"]["trials"], d["extra"]["trials"]))
                        for d in pairs
                    )
                )
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "archive", "plus", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("indices", type=int, nargs="+")
    run(**vars(p.parse_args()))
