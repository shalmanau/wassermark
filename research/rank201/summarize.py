"""Publish summaries from development examples, excluding all article text."""

import json
from pathlib import Path
from statistics import median, mean
import argparse

from .validate import report


def run(folder):
    full = {}
    for path in sorted(folder.glob("valid-*.json")):
        name, guard, reps = path.stem.removeprefix("valid-").rsplit("-", 2)
        assert guard == "11"
        rows = json.loads(path.read_bytes())
        assert len(rows) == 80
        cap, n, sub, drop, content, hit, exact, deleted = report(rows, int(reps))
        record = dict(
            capacity_median=cap,
            full_rank=n,
            substitution=sub,
            deletion=drop,
            content=content,
        )
        if int(reps) > 0:
            record.update(
                tries=80 * int(reps),
                sent=hit,
                substitution_exact=exact,
                deletion_exact=deleted,
                edits=median(e[1] for r in rows for e in r["y"]),
            )
        full[name] = record
    (Path(__file__).parent / "dev.json").write_text(json.dumps(full, indent=2) + "\n")
    for x in ("I", "V", "0-3-2-12", "e-7-10-8"):
        print(x, full[x])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(**vars(p.parse_args()))
