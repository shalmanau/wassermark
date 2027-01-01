"""Evaluate S217 on the expanded, quote-filtered pool."""

from argparse import ArgumentParser
import json
from pathlib import Path
from research.landmark214.graph import Multi
from research.landmark214.observation import table
from research.landmark214.check import draw
from research.mixtures212.probe import article
from research.density221.code import deliver, read
from research.outer217.study import trial
from research.outer217.outer import marker, decode


def run(root, out, start, stop, archive=None, earlier=None):
    rows = []
    for i in range(start, stop):
        doc = article(root, i)
        docs = [doc]
        paths = [root / f"{i}.jsonl"]
        if archive:
            docs.extend(article(earlier, j) for j in range(start, i + 1))
            for j in range(start, i + 1):
                paths.extend(
                    [
                        archive / f"{j // 5 * 5}.jsonl",
                        archive / f"more{j}.jsonl",
                        root / f"{j}.jsonl",
                    ]
                )
        F = table(docs, list(dict.fromkeys(paths))).__getitem__
        row = dict(index=i, id=doc["id"], target=draw(doc, 8))
        reader = Multi(F, 9, "cycle")
        row["s214"] = deliver(doc, reader, 8, row["target"])[0] is not None
        row["orig"] = read(doc["text"], reader, 8)
        outreader = Multi(F, 9, "cycle", emit=marker)
        raw = outreader.read(doc["text"])
        for g in (0, 8):
            row[f"orig{g}"] = decode(raw, guard=g)
            row[f"g{g}"] = trial(doc, F, g)
        rows.append(row)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    for k in ("s214", "orig", "orig0", "orig8", "g0", "g8"):
        if k.startswith("g"):
            valid = [r[k] for r in rows if r[k] is not None]
            print(
                k,
                len(valid),
                sum(v["reparsed"] for v in valid),
                sum(v["changed_boundaries"] for v in valid),
            )
        else:
            print(k, sum(r[k] if k == "s214" else r[k] is not None for r in rows))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    p.add_argument("--archive", type=Path)
    p.add_argument("--earlier", type=Path)
    run(**vars(p.parse_args()))
