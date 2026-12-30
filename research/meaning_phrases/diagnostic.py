"""Corpus-level diagnostics on the training graph. Do not select by test labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from .census import dump


def diagnose(data):
    groups = {}
    for family, members in (
        ("all", data["edges"]),
        ("baseline", [r for r in data["edges"] if r["baseline"]]),
        ("multi", [r for r in data["edges"] if r["multi"]]),
        ("single", [r for r in data["edges"] if not r["multi"]]),
    ):
        total = sum(r["a"]+r["b"] for r in members)
        exact = sum(a["exact"] for r in members for a in r["evidence"])
        isolated = sum(any(a["exact"] for a in r["evidence"]) for r in members)
        two_way = sum(all(a["exact"] for a in r["evidence"]) for r in members)
        stats = dict(pairs=len(members), observations=total, exact=exact,
                     any_exact=isolated, bidirectional_exact=two_way,
                     both_top_1=sum(max(r["ranks"]) == 1 for r in members),
                     additional_sources=dict(sorted(Counter(r["sources"] for r in members).items())))
        scores = {}
        for k, v in members[0]["sim"].items():
            if isinstance(v, list):
                scores[k] = [round(median(r["sim"][k][i] for r in members), 4) for i in range(2)]
            else:
                scores[k] = round(median(r["sim"][k] for r in members), 4)
        groups[family] = dict(stats, medians=scores)
    return groups


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profile", type=Path)
    cli.add_argument("output", type=Path)
    opt = cli.parse_args()
    dump(opt.output, diagnose(json.loads(opt.profile.read_bytes())))
