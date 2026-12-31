"""Render shuffled paired clauses for a blinded, private developer review."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random


def selected(folders):
    for folder in folders:
        for path in sorted(folder.glob("*.raw0.diff")):
            for index, e in enumerate(json.loads(path.read_bytes())):
                kind = e["kind"]
                if kind.startswith("forms-") or kind in {"inside", "adjacent"}:
                    yield folder.name, path.name, index, e


def blind(folders, dest, seed):
    rows = list(selected(folders))
    rng = random.Random(seed)
    rng.shuffle(rows)
    dest.mkdir(exist_ok=False, parents=True)
    records = []
    with (dest / "cards.txt").open("w", encoding="utf-8") as file:
        for nr, (group, filename, index, e) in enumerate(rows, 1):
            a, b = e["before"], e["text"]
            marker = "[" + a + " → " + b + "]"
            left, sep, right = e["window"].partition(marker)
            if not sep:
                raise ValueError(f"unrecognised diff format in {filename}")
            new = "B"
            if rng.getrandbits(1):
                a, b, new = b, a, "A"
            print(f"{nr} {left[-48:]}⟨{a} | {b}⟩{right[:48]}", file=file)
            records.append(
                dict(
                    number=nr,
                    group=group,
                    filename=filename,
                    index=index,
                    kind=e["kind"],
                    new=new,
                    window=e["window"],
                )
            )
    (dest / "key.json").write_text(
        json.dumps(records, ensure_ascii=False), encoding="utf-8"
    )
    print(len(records), hashlib.sha256((dest / "cards.txt").read_bytes()).hexdigest())


def reveal(dest, labels, summary=None):
    key = json.loads((dest / "key.json").read_bytes())
    digest = hashlib.sha256((dest / "cards.txt").read_bytes()).hexdigest()
    marked = {}
    if labels.suffix == ".json":
        saved = json.loads(labels.read_bytes())
        if saved["cards_sha256"] != digest or saved["cards"] != len(key):
            raise ValueError("the saved ratings describe a different card deck")
        lines = [f"{r['number']} {r['flag']} {r['note']}" for r in saved["flagged"]]
    else:
        lines = labels.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        row, flag, note = line.split(" ", 2)
        n = int(row)
        if (
            n in marked
            or not (1 <= n <= len(key))
            or flag not in {"AS", "BS", "AE", "BE", "D", "U"}
        ):
            raise ValueError(f"bad rating line {line!r}")
        marked[n] = (flag, note)
    counts = {}
    seen = set()
    issues = []
    documents = defaultdict(lambda: defaultdict(set))
    for row in key:
        seen.add((row["group"], row["filename"]))
        pool = "forms" if row["kind"].startswith("forms-") else "composition"
        c = counts.setdefault((row["group"], pool), Counter())
        idx = row["number"]
        flag, note = marked.get(idx, ("OK", ""))
        if flag in {"AS", "BS", "AE", "BE"}:
            label = ("edited_" if flag[0] == row["new"] else "original_") + flag[1]
        else:
            label = flag
        c[label] += 1
        documents[(row["group"], pool)][row["filename"]].add(label)
        if flag != "OK":
            issues.append(
                {
                    "number": idx,
                    "group": row["group"],
                    "kind": row["kind"],
                    "flag": flag,
                    "label": label,
                    "note": note,
                }
            )
            if summary is None:
                print(idx, row["group"], row["kind"], label, note, row["window"])
    if summary is None:
        print({k: dict(v) for k, v in counts.items()})
    else:
        report = {
            "cards_sha256": digest,
            "cards": len(key),
            "documents_contributing_cards": dict(
                sorted(Counter(g for g, _ in seen).items())
            ),
            "document_flags": [
                {
                    "group": group,
                    "pool": pool,
                    "documents": len(entries),
                    "grammar_error_or_meaning_risk": sum(
                        bool(s & {"edited_E", "D"}) for s in entries.values()
                    ),
                    "also_including_style_loss": sum(
                        bool(s & {"edited_E", "D", "edited_S"})
                        for s in entries.values()
                    ),
                    "also_including_unclear": sum(
                        bool(s & {"edited_E", "D", "edited_S", "U"})
                        for s in entries.values()
                    ),
                }
                for (group, pool), entries in sorted(documents.items())
            ],
            "counts": [
                {
                    "group": g,
                    "pool": pool,
                    "total": sum(c.values()),
                    **dict(sorted(c.items())),
                }
                for (g, pool), c in sorted(counts.items())
            ],
            "flagged": issues,
        }
        summary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--folders", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, default=801293)
    parser.add_argument("--labels", type=Path)
    parser.add_argument(
        "--summary", type=Path, help="write ratings without source passages"
    )
    args = parser.parse_args()
    if args.labels:
        reveal(args.dest, args.labels, args.summary)
    elif args.folders:
        blind(args.folders, args.dest, args.seed)
    else:
        parser.error(
            "Pass --folders to prepare a review or --labels to reveal the results"
        )


if __name__ == "__main__":
    main()
