"""S12r extended test and two matched controls on all four explanation lattices."""
from collections import Counter
import json

from .common import FOLDER, NAMES, SEEDS, dump
from .pilot import series
from .rate_capacity import system

EXTRA = (
    ("ёж","ёж",None),
    ("рука","рука",None),
    ("вода","вода",None),
    ("sunlight","sunlight",None),
    ("research","research",None),
    ("raw_парк","парк".encode(),None),
    ("five",bytes.fromhex("0001020300"),None),
    ("seven",bytes.fromhex("00010203040500"),None),
)
TASKS = ("primary","random_32","random_64")


def main():
    report,records = {},[]
    for profile in ("Ar","A","Br","B"):
        block = report[profile] = {}
        for name in NAMES:
            entries = block[name] = {seed:series(name,profile,.001,seed,codec=system,extra=EXTRA)
                                     for seed in SEEDS}
            main = {}
            for task in TASKS:
                main[task] = dict(sum((e[task]["stats"] for e in entries.values()),Counter()))
            print(profile,name,json.dumps(main),flush=True)
            for seed,e in entries.items():
                details = {task:e[task].pop("details") for task in TASKS}
                records.append(dict(profile=profile,material=name,seed=seed,**details))
    dump(FOLDER/"rate_pilot.json",report)
    path = FOLDER/"rate_cases.jsonl"
    with path.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record,ensure_ascii=False,separators=(",",":"))+"\n")


if __name__ == "__main__":
    main()
