"""Brute-force every supplied observer on a different original prefix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wassermark.meaning_text import _pieces

from .bench import documents
from .project import local
from .test_project import _check


def validate(root, presets):
    cases = []
    docs = list(documents(root))
    for j, (preset, active) in enumerate(sorted(presets.items())):
        cohort, did, text = docs[j % len(docs)]
        text = text[: _pieces(text).ends[12]]
        gates = frozenset(active)
        for include in (False, True):
            _check(text, gates, include)
            s = local(text, gates, include_singletons=include)
            cases.append(
                dict(
                    preset=preset,
                    source=cohort,
                    id=did,
                    include=include,
                    total=s.total,
                    same=s.same,
                )
            )
    print(
        len(cases), "cases", sum(sum(c["total"]) for c in cases), "perturbations including repeats"
    )
    return cases


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("presets", type=Path)
    a.add_argument("dest", type=Path)
    args = a.parse_args()
    args.dest.write_text(
        json.dumps(validate(args.root, json.loads(args.presets.read_bytes()))) + "\n"
    )
