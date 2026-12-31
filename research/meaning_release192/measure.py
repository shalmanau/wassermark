"""Reconcile frozen outcomes with a release run and review all changed primary outputs."""
from __future__ import annotations

import json
from pathlib import Path
import random
import sys

from research.meaning_letters.report import fractionate
from research.meaning_native.panels import lines, emit, render, digest
from research.meaning_native.outcomes import assess

ROOT = Path(__file__).parent


def evaluate(rows, prior):
    assert [r["index"] for r in rows] == list(range(40))
    assert [r["id"] for r in rows] == [r["id"] for r in prior]
    out = {}
    for key in rows[0]["trials"]:
        item = fractionate(rows, key)
        a, b = [{r["id"]: r["trials"][key].get("sha256") for r in rs} for rs in (rows, prior)]
        item.update(lost=[i for i in a if b[i] and not a[i]],
                    changed=[i for i in a if a[i] and b[i] != a[i]], previous=sum(map(bool, b.values())))
        print(key, item["previous"], item["sent"]["k"], len(item["changed"]), item["wrong"], item["retyped"])
        out[key] = item
    return out


def reduce():
    results = {}
    for name, old in (("wiki", "meaning_agreement/final/6eda1e1/metrics.jsonl"),
                      ("news", "meaning_control189/news.jsonl")):
        print(name)
        results[name] = evaluate(lines(ROOT/(name+".jsonl")), lines(ROOT.parent/old))
    emit(ROOT/"report.json", results)
    return results


def panels(wiki, source, folder):
    results = reduce()
    inputs = {r["id"]: r["text"] for r in lines(source)}
    cases = []
    for key in ("raw0", "ru"):
        for i in results["wiki"][key]["changed"]:
            output = (wiki/f"{i}.{key}.txt").read_text()
            cases.append((key, i, inputs[i], output))
    example = ROOT.parent/"meaning_original191"
    examples = json.loads((example/"writer188/report.json").read_bytes())
    for name, status in examples.items():
        if status["ok"]:
            cases.append((name, "new", (example/"input.txt").read_text(),
                          (example/"writer188"/(name+".txt")).read_text()))
    rng = random.Random(192191)
    rng.shuffle(cases)
    folder.mkdir(exist_ok=False, parents=True)
    deck = folder/"editor"
    deck.mkdir()
    assignment, template = {}, []
    for case, (key, i, a, b) in zip(rng.sample(range(1000, 9999), len(cases)), cases, strict=True):
        side = rng.choice(["A", "B"])
        if side == "A":
            a, b = b, a
        full, brief, n = render(a, b)
        for suffix, value in (("A", a), ("B", b), ("brief", brief), ("context", full)):
            (deck / f"{case}.{suffix}.txt").write_text(value)
        assignment[str(case)] = dict(kind=key, id=i, groups=n, output=side, shaA=digest(a), shaB=digest(b))
        template.append(dict(case=str(case), meaning=[], a_major=[], a_minor=[], b_major=[], b_minor=[],
                             notes="", reviewed=False))
    emit(folder/"assignment.json", assignment)
    emit(deck/"template.json", template)
    print("New blind pairs", len(cases))


def report():
    data = json.loads((ROOT/"report.json").read_bytes())["wiki"]
    old = json.loads((ROOT.parent/"meaning_agreement/final/report.json").read_bytes())["review"]
    key = json.loads((ROOT/"assignment.json").read_bytes())
    votes = json.loads((ROOT/"review.json").read_bytes())
    assert len(key) == len(votes) and {v["case"] for v in votes} == set(key)
    new = {}
    for v in votes:
        record = key[v["case"]]
        new.setdefault(record["kind"], {})[record["id"]] = assess(v, record["output"], record["groups"])
    overview = dict(new_votes=new, wiki={})
    for kind, orig in (("raw0", "local"), ("ru", "comparison")):
        previous = old[orig]["decisions"]
        item = data[kind]
        keep = {i: v for i, v in previous.items() if i not in item["lost"]+item["changed"]}
        assert set(item["changed"]) == set(new.get(kind, {}))
        merged = {**keep, **new.get(kind, {})}
        assert len(merged) == item["sent"]["k"]
        overview["wiki"][kind] = dict(delivered=len(merged), unchanged=len(keep),
                                       passed=sum(v["passable"] for v in merged.values()),
                                       clean=sum(v["clean"] for v in merged.values()))
    print(overview)
    emit(ROOT/"rechecked.json", overview)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        reduce()
    elif sys.argv[1] == "report":
        report()
    else:
        panels(*map(Path, sys.argv[1:]))
