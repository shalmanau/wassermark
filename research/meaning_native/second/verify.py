"""Recompute S181 and S180 summaries from public measurements, without models or text."""

import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import median

from ..ablations import CASES
from ..outcomes import compare, fraction, reviewed, summary
from ..panels import lines, split_peers

HERE = Path(__file__).resolve().parent
CURVE = HERE.parents[1] / "meaning_curve"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_edits(ids, passed):
    ratings = HERE / "ratings"
    key = read(ratings / "assignment.json")["edits"]
    proposals = read(ratings / "change/review.json")
    assert set(key.values()) == ids and len(key) == len(ids) == len(proposals)
    assert set(key) == {row["case"] for row in proposals}
    for name, sizes in [("word", {"random": 12}), ("natural", {"word": 1, "phrase": 1})]:
        data = read(HERE / f"{name}.json")
        assert data["documents"] == 40 and data["sent"] == len(ids)
        assert set(data["records"]) == ids
        counts, retained = Counter(), Counter()
        for did, edits in data["records"].items():
            assert {k: len(v) for k, v in edits.items()} == sizes
            for kind, results in edits.items():
                assert set(results) <= {"exact", "missing", "wrong"}
                counts.update(f"{kind}.{result}" for result in results)
                if did in passed:
                    retained[kind] += results.count("exact")
        assert counts == data["counts"]
        print(name, dict(counts), "exact among accepted", dict(retained))


def check_native():
    rows = lines(HERE / "local.jsonl")
    old = lines(HERE / "previous.jsonl")
    assert len(rows) == len(old) == 40
    assert {r["words"] for r in rows + old} == {1000}
    assert [r["id"] for r in rows] == [r["id"] for r in old]
    names = {"raw0", "raw1", "raw2", "ascii", "ru", "mixed", "zero", "ones"}
    assert all(set(r["trials"]) == names for r in rows)
    assert all(set(r["trials"]) == {"raw0"} for r in old)
    for row in rows + old:
        for t in row["trials"].values():
            assert t["ok"] == ("reading" in t) == ("sha256" in t)
            if t["ok"]:
                assert t["reading"]["copy"]["exact"]

    reference = read(HERE / "comparison.json")
    assert all(r["status"] == "ok" and r["sent"] == r["decoded"] == 32 for r in reference)
    report = summary(rows, reference)
    arms = {"local": rows, "comparison": old}
    copies = {
        arm: {r["id"]: r["trials"]["raw0"].get("sha256") for r in records}
        for arm, records in arms.items()
    }
    a, b = copies["local"], copies["comparison"]
    report["previous"] = dict(
        delivery=fraction(sum(map(bool, b.values())), 40), paired=compare(a, b)
    )
    report["review_arms"] = {"local": "current", "comparison": "f2081bb"}
    ratings = HERE / "ratings"
    assignment = read(ratings / "assignment.json")
    assert assignment["seed"] == 181319
    available = {arm: {k for k, v in data.items() if v} for arm, data in copies.items()}
    panels = split_peers(available, Random(assignment["seed"]))
    expected = Counter(
        (who, arm, did)
        for who, panel in zip(("one", "two"), panels, strict=True)
        for arm, did in panel
    )
    assert expected == Counter(
        (c["reviewer"], c["arm"], c["id"]) for c in assignment["key"].values()
    )
    originals = {}
    for case in assignment["key"].values():
        did, side = case["id"], case["output"]
        assert case["sha" + side] == copies[case["arm"]][did]
        source = case["shaB" if side == "A" else "shaA"]
        assert originals.setdefault(did, source) == source
    reviewed(rows, [{"id": k, "clean": bool(v)} for k, v in b.items()], ratings, report)
    assert json.loads(json.dumps(report)) == read(HERE / "report.json")
    current, previous = (report["review"][arm]["decisions"] for arm in arms)
    same = {k for k in current if a[k] == b[k]}
    print("S181 exact", {key: t["delivery"]["k"] for key, t in report["trials"].items()})
    for arm in arms:
        votes = report["review"][arm]
        print(arm, "accepted", votes["passed"]["k"], "spotless", votes["spotless"]["k"])
    print(
        "Identical outputs", len(same), "different decisions",
        sorted(k for k in same if current[k]["passable"] != previous[k]["passable"]),
    )
    check_edits(set(current), {k for k, v in current.items() if v["passable"]})

    tests = read(HERE / "ablation.json")
    assert set(tests) == {"all", *CASES}
    for name, test in tests.items():
        ids = set(test["ok"])
        assert ids <= set(a) and len(ids) == len(test["ok"]) == test["delivery"]
        assert len(ids) + test["refused"] == 40
        assert test["same"] == compare(a, {did: did in ids for did in a})
        assert 0 <= test["stress_exact"] <= test["stress_n"] == 3 * len(ids)
        if name == "all":
            assert ids == set(current)
            for field in ("median_edits", "stress_exact", "stress_n"):
                assert test[field] == report["trials"]["raw0"][field]
            assert test["median_capacity"] == report["capacity_median"]
    return set(a)


def check_curve(native_ids):
    rows = lines(CURVE / "prefixes.jsonl")
    targets = (500, 750, 1000, 1250, 1500, 2000)
    widths = dict(raw32=44, ascii=42, ru=27, three=35, raw64=85)
    ids = {r["id"] for r in rows}
    assert len(ids) == 24 and not ids & native_ids
    assert len(rows) == len(targets) * len(ids)
    assert len({(r["id"], r["index"]) for r in rows}) == len(ids)
    assert {r["index"] for r in rows} == set(range(24))
    groups, raw, earlier = {}, {}, {}
    for target in targets:
        subset = [r for r in rows if r["target"] == target]
        assert {r["id"] for r in subset} == ids
        assert all(abs(r["words"] - target) <= (0 if target == 1000 else 32) for r in subset)
        assert all({k: v["required"] for k, v in r["scores"].items()} == widths for r in subset)
        totals = {}
        for name in widths:
            flags = {r["id"]: r["scores"][name]["ok"] for r in subset}
            totals[name] = fraction(sum(flags.values()), len(flags))
            succeeded = {did for did, ok in flags.items() if ok}
            assert earlier.get(name, set()) <= succeeded
            earlier[name] = succeeded
            if name == "raw32":
                raw[target] = flags
        groups[str(target)] = dict(
            delivery=totals,
            median_words=median(r["words"] for r in subset),
            median_capacity=median(r["capacity"] for r in subset),
            median_seconds=median(r["analysis"] + r["scores"]["raw32"]["seconds"] for r in subset),
        )
        lengths = [r["words"] for r in subset]
        print(target, min(lengths), max(lengths), {k: v["k"] for k, v in totals.items()})
    scores = [s for row in rows for s in row["scores"].values()]
    assert all(s["ok"] == ("digest" in s) for s in scores)
    assert read(CURVE / "summary.json") == dict(
        groups=groups,
        paired_1500_1000=compare(raw[1500], raw[1000]),
        wrong=sum(s.get("wrong", False) for s in scores),
        lost_on_retyping=sum(s["ok"] and not s["retyped"] for s in scores),
    )
    print("S180", len(scores), "trials,", sum(s["ok"] for s in scores), "exact")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so checks are enabled.")
    check_curve(check_native())
