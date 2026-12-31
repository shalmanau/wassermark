"""Recheck previously selected direct coordinates in the opened S171 audit.

This test cannot provide an independent estimate of quality or delivery.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from research.meaning_coordination.evaluate import _group, _key
from wassermark.meaning_flex import edits
from wassermark.meaning_native import prepare


def diagnose(models, source, prior):
    for line in source.read_bytes().splitlines():
        row = json.loads(line)
        did, text = row["id"], row["text"]
        path = prior / f"{did}.raw0.diff"
        if not path.is_file():
            continue
        selected = [e for e in json.loads(path.read_text()) if e["kind"].startswith("flex-group-")]
        if not selected:
            continue
        fresh = prepare(text, [e for e in edits(text, models) if _group(e)], compose=False)
        for e in selected:
            start, end = e["start"], e["end"]
            assert text[start:end] == e["before"]
            overlap = [x for x in fresh if x.start < end and start < x.end]
            kept = any(_key(x) == (start, end, e["text"]) for x in overlap)
            yield {
                "id": did,
                "start": start,
                "end": end,
                "kind": e["kind"],
                "status": "kept" if kept else "other" if overlap else "none",
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = list(diagnose(args.models, args.source, args.prior))
    print(Counter(r["status"] for r in rows))
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
