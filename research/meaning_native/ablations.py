"""One row per ablation, compared with raw0 on the exact same documents."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from .outcomes import compare
from .panels import emit, lines

CASES = (
    "flex",
    "forms",
    "substitute",
    "dense",
    "attribution",
    "values",
    "extras",
    "simple",
    "compact",
)


def load(folder):
    data = lines(folder / "metrics.jsonl")
    return {r["id"]: (r["trials"]["raw0"], r["capacity"]) for r in data}


def flags(records):
    return {k: x[0]["ok"] for k, x in records.items()}


def reduce(local, prefix, target):
    base = load(local)
    report = {}
    for case in ("all", *CASES):
        other = base if case == "all" else load(Path(str(prefix) + case))
        success = [v for v, _ in other.values() if v["ok"]]
        rate = {k: v["ok"] for k, (v, _) in other.items()}
        delivery = compare(flags(base), rate)
        report[case] = dict(
            delivery=len(success),
            refused=sum(not yes for yes in rate.values()),
            same=delivery,
            stress_exact=sum(
                x["reading"]["word" + str(i)]["exact"] for x in success for i in range(3)
            ),
            stress_n=3 * len(success),
            median_edits=median(x["changes"] for x in success) if success else None,
            median_capacity=median(v for _, v in other.values()),
            ok=[i for i in rate if rate[i]],
        )
    emit(target, report)


if __name__ == "__main__":
    p = ArgumentParser()
    for arg in ("local", "prefix", "target"):
        p.add_argument(arg, type=Path)
    reduce(**vars(p.parse_args()))
