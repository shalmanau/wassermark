"""Estimate an editorial risk scale on historical reviews only."""

from pathlib import Path
from statistics import median, mean
from math import exp, log, log1p
import json
import argparse

from wassermark.meaning_reviewcost import ReviewCost
from wassermark.meaning_text import Edit, apply

HERE = Path(__file__).parent


def historical(root):
    for stage, report, source, dirname in [
        (185, "meaning_precision/final", "precision", "precisionFinal"),
        (193, "meaning_release193", "independent", "indFinal"),
    ]:
        panel = json.loads((HERE.parent / report / "report.json").read_text())["review"]
        for line in (root / (source + ".jsonl")).read_text().splitlines():
            item = json.loads(line)
            t = item["text"]
            scorer = ReviewCost(t)
            did = item["id"]
            for arm, x in (("local", "raw0"), ("comparison", "ru")):
                ratings = panel[arm]["decisions"]
                if did not in ratings:
                    continue
                raw = json.loads(
                    (root / dirname / (did + "." + x + ".diff")).read_text()
                )
                edits = [
                    Edit(**{k: d[k] for k in ("start", "end", "text", "kind", "cost")})
                    for d in raw
                ]
                assert (
                    apply(t, edits)
                    == (root / dirname / (did + "." + x + ".txt")).read_text()
                )
                yield dict(
                    stage=stage,
                    id=did,
                    arm=x,
                    passable=ratings[did]["passable"],
                    n=len(edits),
                    price=scorer.price(edits),
                )


def score(data, tau):
    return sum(
        r["price"] / tau if r["passable"] else -log1p(-exp(-r["price"] / tau))
        for r in data
    ) / len(data)


def fit(data):
    tau = min(range(10, 1001), key=lambda t: score(data, t))
    p = mean(r["passable"] for r in data)
    return dict(
        n=len(data),
        passed=sum(r["passable"] for r in data),
        constant=-p * log(p) - (1 - p) * log(1 - p),
        good=median(r["price"] for r in data if r["passable"]),
        bad=median(r["price"] for r in data if not r["passable"]),
        tau=tau,
        nll=score(data, tau),
    )


def main(root):
    rows = list(historical(root))
    result = dict(pooled=fit(rows))
    for stage in (185, 193):
        a = [r for r in rows if r["stage"] == stage]
        b = [r for r in rows if r["stage"] != stage]
        rec = fit(a)
        rec["nll_other_tau"] = score(a, fit(b)["tau"])
        q = mean(r["passable"] for r in b)
        rec["nll_other_constant"] = -mean(log(q if r["passable"] else 1 - q) for r in a)
        result[str(stage)] = rec
    print(result)
    (HERE / "scale.json").write_text(
        json.dumps(dict(metrics=result, observations=rows), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(**vars(p.parse_args()))
