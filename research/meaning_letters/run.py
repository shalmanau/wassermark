"""Re-use the S181 measurement machinery; raw0 is four lowercase letters here."""
from __future__ import annotations

import argparse
import random
import string
from pathlib import Path

from research.meaning_native.experiment import experiment, trials
from wassermark.meaning_literal import local_required

try:
    from wassermark.meaning_literal import minimum_required
except ImportError:  # Running the frozen ddc5ad4 comparator in its own process.
    minimum_required = None


def letters(did):
    rng = random.Random(183000 + int(did))
    yield "raw0", "".join(rng.choices(string.ascii_lowercase, k=4))
    yield "pair", "да"
    yield "three", "sos"
    yield "binary", dict(trials(did))["raw0"]
    yield "fixed", "test"


def width(message):
    return minimum_required(message, 1000) if minimum_required else local_required(message)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "source", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--cached", type=Path)
    p.add_argument("--only", nargs="+")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=100000)
    p.set_defaults(threads=1, drop=(), keep=False, compact=False, simple=False)
    experiment(p.parse_args(), workload=letters, width=width)
