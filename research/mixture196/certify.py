"""Fixed protocol, examples and lower bounds on the development bank."""

import argparse
from pathlib import Path
from statistics import median
import json
from random import Random

from research.communication194.geometry import records
from research.mixture196.pilot import profile, read
from wassermark.meaning_boundary import columns
from wassermark.meaning_certificate import certify
from wassermark.meaning_text import _pieces, apply


def check(mode, text, bank, guard, limit=64):
    p = _pieces(text)
    pr = profile(mode, p)
    control = guard + (pr.layer.r if hasattr(pr, "layer") else 0)
    choices, variants = columns(pr, bank, control + limit)
    witness = certify(choices, pr.value(), control, limit)
    if not witness or not witness.bits:
        return 0
    k = witness.bits
    for value in (0, (1 << k) - 1, Random(196035 + k).getrandbits(k)):
        take = witness.choose(value)
        out = apply(text, [variants[i] for i in take])
        assert read(out, mode, k, guard) == value
    return k


def run(source, cache, out):
    results = {}
    for row, bank in records(source, cache):
        results[row["id"]] = {
            f"{name}/{guard}": check(name, row["text"], bank, guard)
            for name in ("I", "P5", "P6", "S5", "S6")
            for guard in (0, 12)
        }
    for label in next(iter(results.values())):
        cells = [v[label] for v in results.values()]
        print(
            label,
            min(cells),
            median(cells),
            max(cells),
            *[sum(x >= k for x in cells) for k in (8, 16, 24, 32, 40)],
            flush=True,
        )
    out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for f in ("source", "cache", "out"):
        p.add_argument(f, type=Path)
    run(**vars(p.parse_args()))
