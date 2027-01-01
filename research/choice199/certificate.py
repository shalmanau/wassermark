"""Clarify the single residual document in the union, with the old exact join."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wassermark.meaning_reviewcost import ReviewCost
from wassermark.meaning_select import _edges, _join, _split
from wassermark.word_payload import _indices

from .bounds import HERE, OLD, cases, documents, measure
from .delivery import validate, weighted


def run(base):
    original = json.loads((HERE / "delivery.json").read_text())["documents"]
    bounds = json.loads((HERE / "bounds.json").read_text())["documents"]
    checks = {key: {} for key in OLD}
    for corpus, did, text, message, bank in documents(base):
        cases_here = original[corpus][did]
        todo = {(layout, mode) for layout, modes in cases_here.items()
                if all(c["result"] != "ok" for c in modes.values())
                for mode, c in modes.items() if c["result"] == "limited"}
        if not todo:
            continue
        style = ReviewCost(text)
        for p, case in cases(text, message, bank):
            if (case.layout, case.mode) not in todo:
                continue
            assert measure(p, case) == bounds[corpus][did][case.layout][case.mode]
            rows = _edges(weighted(style, case), case.width)
            paths, cut = _split(rows)
            out = dict(max_paths=paths, cut=cut, result="limited")
            if paths <= 200_000:
                match = _join(rows, cut, case.target)
                out["result"] = (
                    "impossible" if match is None else
                    validate(text, case, message, tuple(_indices(match[1])))
                )
            checks[corpus].setdefault(did, {})[case.layout + "-" + case.mode] = out
    print(json.dumps(checks))
    (HERE / "certificate.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    run(parser.parse_args().base)
