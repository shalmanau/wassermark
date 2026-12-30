"""Extract the initial, stricter subset of the later government inventory."""
import argparse
import json
from pathlib import Path

from .frames import inventory as frames


def inventory(train):
    # The initial run only computed governing verbs. The expanded later
    # inventory retains those observations and gives the identical subset.
    return {verb: counts for verb, counts in frames(train)["verbs"].items()
            if counts["x_plain"] >= 20 and counts["x_prep"] >= 20}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train", type=Path)
    cli.add_argument("output", type=Path)
    opt = cli.parse_args()
    result = inventory(opt.train)
    opt.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(len(result))
