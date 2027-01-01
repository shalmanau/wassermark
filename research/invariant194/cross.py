"""Refit residual features away from the original three open benchmark corpora."""

import argparse
import json
from pathlib import Path

from .boost import Boost, count, learn
from .pilot import data
from .search import evaluate


def generate(rows, out):
    matrix = count(rows, 96)
    print("pairs, negatives, available features", matrix[0], matrix[1], len(matrix[2]), flush=True)
    for minimum, smooth in [(2, 8), (3, 20), (5, 30)]:
        old = set()
        targets = iter([0.02, 0.04, 0.06, 0.08, 0.10])
        target = next(targets)
        for _, _, _, b, active in learn(matrix, minimum, smooth):
            while b > target:
                key = f"inner-{minimum}-{round(target * 100)}"
                (out / (key + ".plus")).write_text(
                    json.dumps(sorted(old), ensure_ascii=False) + "\n"
                )
                yield key
                if target <= 0.04:
                    for label, extra in [("both", {"R", "Lи"}), ("start", {"R"})]:
                        name = key + "-" + label
                        (out / (name + ".plus")).write_text(
                            json.dumps(sorted(old | extra), ensure_ascii=False) + "\n"
                        )
                        yield name
                target = next(targets, 2)
            if target == 2:
                break
            old = active


def run(root, base, seeds):
    def factory(name):
        rules = frozenset(json.loads((base / (name + ".plus")).read_text()))
        return lambda p: Boost(p, rules)

    train = [x for c in ("train", "dev") for x in data(root, c, base)]
    test = [x for c in ("monitor", "test", "news") for x in data(root, c, base)]
    assert len({doc for doc, *_ in train + test}) == len(train) + len(test)
    names = list(generate(train, base))
    evaluate(test, names, base, seeds, factory=factory)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("root", type=Path)
    args.add_argument("base", type=Path)
    args.add_argument("--seeds", type=int, default=3)
    a = args.parse_args()
    run(a.root, a.base, a.seeds)
