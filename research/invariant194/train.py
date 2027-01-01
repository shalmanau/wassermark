"""Fit the I194 readout on the development corpus only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pilot import data, evaluate
from .refine import Gate, count, learn


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    examples = list(data(root, "train", out)) + list(data(root, "dev", out))
    assert len({x[0] for x in examples}) == len(examples) == 158
    matrices = count(examples, 96)
    print(
        "write, noise, tokens, features",
        matrices[:2],
        sum(matrices[2].values()),
        len(matrices[3]),
        flush=True,
    )
    for base, mindoc, compact in [(3, 3, False), (1, 5, False), (3, 3, True)]:
        label = f"{base}-{mindoc}-{int(compact)}"
        rankings = []
        sets = {}
        limits = iter([0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32])
        limit = next(limits)
        old = None
        for ratio, kind, positive, negative, flags in learn(
            matrices, base=base, minimum=mindoc, compact=compact
        ):
            rankings.append([round(ratio, 5), kind, round(positive, 6), round(negative, 6)])
            while negative > limit:
                name = f"combined-{label}-{int(round(limit * 100))}"
                assert old is not None
                if not sets or old[-1] != sets[list(sets)[-1]]:
                    sets[name] = old[-1]
                    print(name, round(old[0], 4), round(old[1], 4), len(old[-1]), flush=True)
                    (out / (name + ".rules")).write_text(
                        json.dumps(sorted(old[-1]), ensure_ascii=False) + "\n"
                    )
                limit = next(limits, 2)
            if limit == 2:
                break
            old = positive, negative, flags
        (out / f"combined-ranking-{label}.json").write_text(
            json.dumps(rankings, ensure_ascii=False)
        )
        scores = evaluate(
            examples[80:],
            {name: lambda p, flags=active: Gate(p, flags) for name, active in sets.items()},
        )
        (out / f"combined-study-{label}.json").write_text(json.dumps(scores))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    args = a.parse_args()
    run(args.root, args.out)
