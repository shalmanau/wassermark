"""Combine separately pinned ratings, without publishing any third-party text."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .blind import REVIEWERS, SEED
from .news import save


def fingerprint(src):
    return hashlib.sha256(src.read_bytes()).hexdigest()


def combine(home):
    table = json.loads((home/"mapping.json").read_text())
    refs = {}
    evidence = {}
    for name in REVIEWERS:
        base = home/"blind"/name
        items = json.loads((base/"items.json").read_text())
        grades = json.loads((base/"grades.json").read_text())
        if [x["id"] for x in items]!=[x["id"] for x in grades]:
            raise ValueError("unmatched grades")
        for r in grades:
            if not re.fullmatch('[01]{4}',r["grade"]):
                raise ValueError("four binary checks required")
            refs[name,r["id"]] = r["grade"]
        evidence[name] = dict(source=fingerprint(base/"items.json"),grades=fingerprint(base/"grades.json"))
    for row in table:
        if row["item"] is not None:
            row["grade"] = refs[row["reviewer"],row["item"]]
        del row["cpu"]
        row.pop("path",None)
    assert {(r["reviewer"],r["item"]) for r in table if r["item"] is not None}==set(refs)
    print("different",len(refs),Counter(refs.values()))
    print("per criterion",[sum(t[k]=="1" for t in refs.values()) for k in range(4)])
    print("primary",[(r["index"],r["mode"],r.get("grade")) for r in table if r["verified"]])
    save(home/"reviews.json",dict(seed=SEED,payload="h",evidence=evidence,mapping=table))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('home',type=Path)
    combine(cli.parse_args().home)
