"""Counts by article. A trial requires an actual word-level edit."""

import json
from pathlib import Path


def summarize(rows, tag, keys):
    print(
        tag,
        "original positives",
        sum(row[tag]["original"] is not None for row in rows),
        "available",
        sum(row[tag]["available"] for row in rows),
    )
    for k in keys:
        tested = [
            (r["payload"], r[tag]["results"][k]) for r in rows if k in r[tag]["results"]
        ]
        changed = [
            (t, v["actual"]) for t, v in tested if v["changed"] or k.endswith("control")
        ]
        print(
            k,
            len(tested),
            len(changed),
            sum(t == v for t, v in changed),
            sum(v is None for t, v in changed),
            sum(v is not None and v != t for t, v in changed),
        )


def run():
    for name in ("dev", "confirm"):
        rows = json.loads(Path(__file__).with_name(name + ".json").read_bytes())
        keys = sorted(
            {k for r in rows for tag in ("S214", "S217") for k in r[tag]["results"]}
        )
        print(name)
        for tag in ("S214", "S217"):
            summarize(rows, tag, keys)
            if name == "dev":
                summarize([r for r in rows if r["S217"]["available"]], tag, keys)


if __name__ == "__main__":
    run()
