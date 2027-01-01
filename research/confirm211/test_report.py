"""Numbers and votes are auditable without private caches of article texts."""

from collections import defaultdict
from pathlib import Path
import json

from research.confirm211.report import summary
from research.holdout198.report import load
from research.meaning_native.outcomes import assess

R = Path(__file__).parent / "results"


def test_recompute():
    rows = [
        json.loads(line) for line in (R / "articles.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 3 * 80
    assert summary(rows) == load(R / "summary.json")
    grouped = defaultdict(list)
    for v in load(R / "votes.json"):
        name = {"local": "release", "comparison": "old"}[v["arm"]]
        grouped[v["id"], name].append(assess(v, v["output"], v["groups"]))
    assert len(grouped) == 93
    for row in rows:
        if row["n"] != 1000:
            continue
        for name in ("release", "old"):
            sample = grouped.get((row["id"], name))
            t = row["trials"][name]
            assert bool(sample) == (t["clean"] == "ok")
            if sample:
                for k, v in t["review"].items():
                    assert v == (
                        (all if k in ("passable", "clean") else any)(
                            s[k] for s in sample
                        )
                    )
