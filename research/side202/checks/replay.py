"""Counterfactual source-only check. No code bits are changed in the article."""

import argparse
from collections import Counter
import json
from pathlib import Path

from ..channel import Writer, read
from ..joint import Joint
from ..samples import HERE as PARENT, documents
from ..stress import targeted
from .codec import approve, check

HERE = Path(__file__).parent


def classify(got, expected):
    return "ok" if got == expected else "wrong" if got else "lost"


def run(base):
    old = json.loads((PARENT / "pair_delivery.json").read_text())["documents"]
    results = Counter()
    for row, bank, book, samples in documents(base):
        history = old[row["id"]]["joint"]
        if history[-1]["outcome"] != "ok":
            continue
        msg = samples["pair"][0]
        packet = Joint(book).options(msg)[len(history) - 1]
        marked, _ = Writer(row["text"], bank).choose(packet)
        for _, changed in targeted(marked, packet):
            before = read(changed, "joint")
            after = approve(before, check(msg))
            results[classify(before, msg) + "_to_" + classify(after, msg)] += 1
    print(results)
    (HERE / "replay.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    run(parser.parse_args().base)
