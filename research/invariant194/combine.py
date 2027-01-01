"""A small conjunction/edge supplement plus residual gates."""

import argparse
import json
from pathlib import Path

from .boost import Boost
from .pilot import data
from .search import evaluate


def write_rules(base):
    for prefix, prior in [("full", {"R", "Lи"}), ("coarse", {"T!X", "QXи"}), ("first", {"R"})]:
        for spec in ("5-2", "5-4", "3-2", "3-4", "2-2"):
            extra = set(json.loads((base / f"residual-{spec}.plus").read_text()))
            name = f"{prefix}-{spec}"
            (base / (name + ".plus")).write_text(
                json.dumps(sorted(extra | prior), ensure_ascii=False) + "\n"
            )
            yield name


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("root", type=Path)
    args.add_argument("base", type=Path)
    a = args.parse_args()

    def factory(name):
        rules = frozenset(json.loads((a.base / (name + ".plus")).read_text()))
        return lambda p: Boost(p, rules)

    rows = [row for subset in ("monitor", "test", "news") for row in data(a.root, subset, a.base)]
    evaluate(rows, list(write_rules(a.base)), a.base, 3, factory=factory)
