"""Replay frozen S219 on complete S221 pools, using only forward pairs.

The generator closes i.jsonl before publishing i.json. No inference, reverse
lookups, precomputed choices, S214 results or S221 results are needed here.
"""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from research.landmark214.check import draw
from research.mixtures212.voices import entries
from wassermark.meaning_text import Edit, apply
from .routes import read
from .study import inspect


class MissingEdge(ValueError):
    """Missing cache data must not be recorded as an unsuccessful message."""


def forward(path):
    edges = {}
    with path.open("rb") as stream:
        for line in stream:
            s, t = json.loads(line)
            source = " ".join(s.split())
            if source in edges and edges[source] != t:
                raise ValueError(f"{path.name}: inconsistent forward edges")
            edges[source] = t

    def lookup(source):
        if source not in edges:
            raise MissingEdge(f"{path.name}: missing a required forward edge")
        return edges[source]

    return lookup


def operations(item):
    if "ops" in item:
        return [Edit(**e) for e in item["ops"]]
    return [Edit(**item["edit"])] if item["edit"] is not None else []


def verify_inputs(doc, F):
    for vs, _, _ in entries(doc):
        for v in vs:
            if F(" ".join(v["text"].split())) != v["after"]:
                raise ValueError("Initial output disagrees with the forward table")
            if "ops" in v and apply(doc["text"], operations(v)) != apply(
                doc["text"], [Edit(**v["edit"])]
            ):
                raise ValueError("The elementary edits disagree with the S221 proposal")


def refused(doc, reason):
    """No outgoing pool certified by the frozen partition test."""
    row = dict(index=doc["index"], refusal=reason, widths={})
    for width in (8, 16):
        row["widths"][width] = dict(
            tests=[
                dict(
                    guard=g,
                    target=draw(doc, width - g) << g,
                    reachable=0,
                    present=False,
                    recovered=None,
                )
                for g in ([0] if width == 8 else [0, 8])
            ]
        )
    return row


def sample(doc, F):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    verify_inputs(doc, F)
    try:
        info = inspect(doc, F)
    except ValueError as exc:
        if str(exc) not in {
            "Possible cross-row lock",
            "Changed sentence boundary",
            "The fixed line partition must be preserved",
        }:
            raise
        info = refused(doc, str(exc))
    info.update(
        id=doc["id"],
        sentences=len(doc["rows"]),
        forms=sum(len(r["values"]) for r in doc["rows"]),
    )
    for width, group in info["widths"].items():
        for test in group["tests"]:
            test["recovered"] = None
            if not test["present"]:
                continue
            ops = [
                e
                for (vs, _, _), j in zip(entries(doc), test["choices"], strict=True)
                for e in operations(vs[j])
            ]
            # A second clean read from the actual elementary edits. The
            # common study already verified all-rewritten and eight mixtures.
            raw, skipped, _ = read(apply(doc["text"], ops), F, width)
            assert raw == test["target"] and skipped == test["skipped"]
            guard = test["guard"]
            assert raw % (1 << guard) == 0
            test.update(operations=len(ops), recovered=raw >> guard)
            assert test["recovered"] == draw(doc, width - guard)
    return info


def save(out, data):
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        path.write_text(json.dumps(data, ensure_ascii=False) + "\n")
        path.replace(out)
    finally:
        path.unlink(missing_ok=True)


def run(root, out, start=0, stop=10, *, ready_only=False):
    if not 0 <= start < stop <= 10:
        raise ValueError("Expected 0 <= start < stop <= 10")
    if out.resolve() in {
        (root / f"{i}.{ext}").resolve() for i in range(10) for ext in ("json", "jsonl")
    }:
        raise ValueError("Output must not replace the input pool or edge table")
    rows = []
    for i in range(start, stop):
        path, pairs = root / f"{i}.json", root / f"{i}.jsonl"
        if ready_only and not path.is_file():
            print(i, "pending", flush=True)
            continue
        try:
            doc = json.loads(path.read_bytes())
        except json.JSONDecodeError:
            if not ready_only:
                raise
            print(i, "incomplete JSON", flush=True)
            continue
        if doc["index"] != i:
            raise ValueError(f"{path.name}: wrong article index")
        result = sample(doc, forward(pairs))
        rows.append(result)
        print(
            i,
            *[
                (t["reachable"], t["present"], t["recovered"])
                for g in result["widths"].values()
                for t in g["tests"]
            ],
            flush=True,
        )
    if not rows:
        raise RuntimeError("No complete articles yet. The output was left untouched.")
    save(out, rows)
    print("completed", len(rows), "of", stop - start, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("start", type=int, nargs="?", default=0)
    parser.add_argument("stop", type=int, nargs="?", default=10)
    parser.add_argument("--ready-only", action="store_true")
    run(**vars(parser.parse_args()))
