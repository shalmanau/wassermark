"""Reproduce the compact, text-free S160 report from the local review files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


def load(directory, stages):
    result = {}
    for stage in stages:
        with (directory / stage / "results.tsv").open(encoding="utf-8") as file:
            for row in csv.DictReader(file, delimiter="\t"):
                key = row["split"], int(row["index"])
                if key in result:
                    raise ValueError(f"Duplicate row {key}")
                result[key] = row, stage
    return result


def summarize(directory, file):
    before = load(directory, ["tuning", "reserved"])
    after = load(directory, ["tuning2", "again"])
    paired = json.loads((directory / "paired" / "scores.json").read_text(encoding="utf-8"))
    keys = [(d["group"], d["index"]) for d in paired]
    if (
        len(keys) != 78
        or len(set(keys)) != 78
        or set(keys) != before.keys()
        or set(keys) != after.keys()
    ):
        raise ValueError("Expected the same 78 development articles")
    writer = csv.writer(file, delimiter="\t", lineterminator="\n")
    writer.writerow(
        "group index sample words original_sites original_bound initial_fresh initial_gain_sites "
        "initial_gain_bound final_fresh final_gain_sites final_gain_bound base_copy plus_copy "
        "base_retyped plus_retyped base_edits plus_edits selected_new".split()
    )
    for key, doc in zip(keys, paired, strict=True):
        init, sample = before[key]
        fin, _ = after[key]
        if any(init[k] != fin[k] for k in ("old_sites", "old_bound", "length")):
            raise ValueError(f"Base bank or filters changed for {key}")
        base, plus = doc["base"] or {}, doc["plus"] or {}
        if any(r.get("wrong") for r in (base, plus)):
            raise ValueError(f"Incorrect payload returned for {key}")
        writer.writerow(
            [
                *key,
                sample,
                fin["length"],
                fin["old_sites"],
                fin["old_bound"],
                *[r[k] for r in (init, fin) for k in ("fresh", "gain_sites", "gain_bound")],
                *[int(r.get(k, False)) for k in ("copy", "retyped") for r in (base, plus)],
                base.get("edits", ""),
                plus.get("edits", ""),
                sum(plus.get("kinds", {}).values()),
            ]
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    summarize(cli.parse_args().directory, sys.stdout)
