"""Generate and score complete S185 articles. Only the marked prose reaches the reader."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import median

from research.meaning_letters.report import fractionate
from research.meaning_letters.run import letters, width
from research.meaning_native.experiment import experiment, trials
from research.meaning_native.outcomes import compare, reviewed
from research.meaning_native.panels import emit, generate, lines

RUSSIAN = "".join(map(chr, range(1072, 1104))) + "ё"


def messages(did):
    yield "raw0", dict(trials(did))["raw0"]
    yield "ru", "".join(random.Random(185000 + int(did)).choices(RUSSIAN, k=2))
    yield "latin", dict(letters(did))["raw0"]
    yield "fixed", "test"
    yield "three", "sos"


def produce(args):
    experiment(args, workload=messages, width=width)


def panels(source, local, russian, out, seed=185131):
    """Match the two payload classes, keeping each trial's full record."""
    russian.mkdir(exist_ok=False, parents=True)
    records = lines(local / "metrics.jsonl")
    assert len(records) == 40
    with (russian / "metrics.jsonl").open("w") as stream:
        for record in records:
            did = record["id"]
            trial = record["trials"]["ru"]
            record["trials"] = {"raw0": trial}
            stream.write(json.dumps(record) + "\n")
            if trial["ok"]:
                for s in ("txt", "diff"):
                    raw = (local / f"{did}.ru.{s}").read_bytes()
                    (russian / f"{did}.raw0.{s}").write_bytes(raw)
    generate(source, local, russian, out, seed=seed, peer=True)


def report(local, previous, dest, panels=None):
    rows = lines(local / "metrics.jsonl")
    original = lines(previous / "metrics.jsonl")
    assert len(rows) == len(original) == 40
    assert {r["words"] for r in rows + original} == {1000}

    def ok(inputs, key):
        return {r["id"]: r["trials"][key]["ok"] for r in inputs}

    current = ok(rows, "raw0")
    before = ok(original, "raw0")
    pair = ok(rows, "ru")
    times = [
        r["proposals"] + r["prepare"] + r["trials"]["raw0"]["seconds"] for r in rows
    ]
    info = dict(
        n=len(rows),
        local={key: fractionate(rows, key) for key in rows[0]["trials"]},
        previous=fractionate(original, "raw0"),
        paired_versions_raw32=compare(current, before),
        cases=dict(binary=current, russian=pair, previous=before),
        review_arms={"local": "raw32", "comparison": "two Russian letters"},
        median_writer_seconds_including_first=median(times),
    )
    if panels:
        reviewed(rows, [{"id": i, "clean": f} for i, f in pair.items()], panels, info)
    emit(dest, info)
    print({k: t["sent"]["k"] for k, t in info["local"].items()})
    print(info["previous"]["sent"], info["paired_versions_raw32"])
    if panels:
        for name in ("local", "comparison"):
            r = info["review"][name]
            print(name, r["passed"]["k"], r["spotless"]["k"], r["defects"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    make = commands.add_parser("produce")
    for name in ("models", "source", "dest"):
        make.add_argument(name, type=Path)
    make.add_argument("--start", type=int, default=0)
    make.add_argument("--stop", type=int, default=40)
    make.set_defaults(cached=None, only=None, threads=1, drop=(), keep=True, compact=False, simple=False)
    cards = commands.add_parser("panels")
    for name in ("source", "local", "russian", "out"):
        cards.add_argument(name, type=Path)
    cards.add_argument("--seed", type=int, default=185131)
    results = commands.add_parser("report")
    for name in ("local", "previous", "dest"):
        results.add_argument(name, type=Path)
    results.add_argument("--panels", type=Path)
    opts = p.parse_args()
    action = vars(opts).pop("action")
    if action == "produce":
        produce(opts)
    elif action == "panels":
        panels(**vars(opts))
    else:
        report(**vars(opts))
