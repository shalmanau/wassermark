"""Aggregate blinded panel scores, exact outcomes, and paired comparisons."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
from statistics import median
from random import Random

from research.meaning_native.outcomes import fraction, compare, assess
from research.holdout198.study import schedule, read, digest

ARMS = {"local": "new", "comparison": "old", "masked": "masked"}
ATTACKS = (
    "clean",
    "word",
    "drop",
    "group",
    "undo",
    "typed",
    "front",
    "natural",
    "phrase",
)


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def paired(a, b):
    v = [int(a[k]) - int(b[k]) for k in sorted(a)]
    rng = Random(198342)
    diff = sorted(sum(rng.choices(v, k=len(v))) / len(v) for _ in range(10000))
    return dict(
        **compare(a, b),
        n=len(v),
        difference=sum(v) / len(v),
        bootstrap95=[diff[249], diff[9749]],
    )


def votes(panel, rows):
    key = load(panel / "assignment.json")["key"]
    grouped = defaultdict(list)
    archive = []
    for reviewer in ("one", "two"):
        for vote in load(panel / reviewer / "review.json"):
            row = key[vote["case"]]
            assert row["reviewer"] == reviewer
            method = ARMS[row["arm"]]
            v = assess(vote, row["output"], row["groups"])
            grouped[method, row["id"]].append(v)
            archive.append({**row, **{k: v for k, v in vote.items() if k != "notes"}})
    assert len(key) == len({r["case"] for r in archive}) == len(archive)
    out = {}
    for m in ARMS.values():
        sub = {i: vs for (arm, i), vs in grouped.items() if m == arm}
        assert set(sub) == {i for i, r in rows[m].items() if r["clean"] == "ok"}
        for i, vs in sub.items():
            rows[m][i]["review"] = {
                k: (all if k in ("passable", "clean") else any)(v[k] for v in vs)
                for k in vs[0]
            }
        shared = [v for v in sub.values() if len(v) == 2]
        out[m] = dict(
            delivered=len(sub),
            double=len(shared),
            agree=sum(v[0]["passable"] == v[1]["passable"] for v in shared),
            **{
                k: sum(rows[m][i]["review"][k] for i in sub)
                for k in ("passable", "clean", "major", "meaning", "minor")
            },
        )
    return out, archive


def natural(root, panel, rows):
    info = load(panel / "assignment.json")
    keys = info["edits"]
    changed = load(panel / "change" / "review.json")
    assert set(keys) == {v["case"] for v in changed}
    archive = []
    for v in changed:
        i = keys[v["case"]]
        msg = Random(154000 + int(i)).randbytes(4).hex()
        t = v["text"]
        archive.append(
            dict(
                id=i, case=v["case"], hash=digest(t), word=v["word"], phrase=v["phrase"]
            )
        )
        for m in ("new", "old"):
            r = rows[m][i]
            if r["clean"] != "ok":
                continue
            base = (root / "study" / f"{i}-{m}.txt").read_text()
            assert digest(base) == r["sha"] and base.count(t) == 1
            for k, a in [("natural", "word"), ("phrase", "phrase")]:
                x, y = v[a]
                if not x or not y:
                    continue
                assert t.count(x) == 1 and x != y
                result = base.replace(t, t.replace(x, y))
                r[k] = read(m, result, msg)[0]
    return archive


def describe(sub):
    ok = [v for v in sub.values() if v["clean"] == "ok"]
    counts = {a: dict(Counter(v[a] for v in sub.values() if a in v)) for a in ATTACKS}
    rec = {a: x for a, x in counts.items() if x}
    triple = Counter(v[k] for k in ("three0", "three1", "three2") for v in ok if k in v)
    if triple:
        rec["three"] = dict(triple)
    rec["n"] = len(sub)
    rec["intervals"] = {
        k: fraction(v.get("ok", 0), len(sub)) for k, v in counts.items() if v
    }
    if ok:
        rec.update(modes=dict(Counter(v.get("mode", "upstream") for v in ok)))
        for key in ("changed", "cost", "words_prefix", "write_bits", "reading"):
            if key in ok[0]:
                rec[key] = median(v[key] for v in ok)
    for k in ("writing", "seconds", "total"):
        if k in next(iter(sub.values())):
            rec[k] = median(r[k] for r in sub.values())
    if any("review" in x for x in ok):
        for k in ("passable", "clean"):
            rec["review_" + k] = {
                a: sum(v.get(a) == "ok" and v["review"][k] for v in ok)
                for a in ATTACKS
                if a in rec
            }
    return rec


def reduce(root, panel, out, edit):
    out.mkdir(exist_ok=True, parents=True)
    bysize = {}
    archive = []
    summary = {}
    for n in (1000, 750, 500):
        bysize[n] = d = defaultdict(dict)
        for i in range(80):
            r = load(root / "study" / f"{i:03d}-{n}.metrics")
            assert r["index"] == i and r["n"] == n
            assert set(r["trials"]) == {a + "-" + b for a, b in schedule(n)}
            for k, v in r["trials"].items():
                v["total"] = r["proposal"] + r["prepare"] + v["seconds"]
                d[k.removesuffix("-raw0")][r["id"]] = v
            archive.append(r)
        summary[n] = {
            "word_range": [
                min(r["words"] for r in archive if r["n"] == n),
                max(r["words"] for r in archive if r["n"] == n),
            ],
            "capacity": median(r["capacity"] for r in archive if r["n"] == n),
        }
    z = bysize[1000]
    z["masked"] = {
        v["id"]: {**v, "clean": "ok" if v["clean"] else "failed"}
        for v in load(root / "upstream" / "summary.json")
    }
    assert z["new"].keys() == z["masked"].keys()
    for file in ("frontmask", "frontlocal"):
        for v in load(root / (file + ".json")):
            z[v.get("method", "masked")][v["id"]]["front"] = v["result"]
    summary["review"], av = votes(panel, z)
    save(out / "votes.json", av)
    if edit:
        save(out / "changes.json", natural(root, panel, z))
    for n, d in bysize.items():
        summary[n]["trials"] = {k: describe(v) for k, v in d.items()}
    for m in ("new", "old"):
        summary[m + "3"] = dict(
            Counter(
                sum(z[m + s][i]["clean"] == "ok" for s in ("", "-raw1", "-raw2"))
                for i in z[m]
            )
        )
    summary["paired"] = {}
    for m in ("old", "masked", "forceG"):
        scores = {}
        for a in ATTACKS:
            if a not in summary[1000]["trials"][m]:
                continue
            for qual in ("", "passable", "clean"):
                if qual and m == "forceG":
                    continue

                def indicator(name):
                    return {
                        i: (v.get(a) == "ok" and (not qual or v["review"][qual]))
                        for i, v in z[name].items()
                    }

                name = a + ("-" + qual if qual else "")
                scores[name] = paired(indicator("new"), indicator(m))
        summary["paired"][m] = scores
    for m in ARMS.values():
        summary[m + "-resolution"] = {
            mode: describe({i: r for i, r in z[m].items() if r.get("mode") == mode})
            for mode in sorted({r["mode"] for r in z[m].values() if "mode" in r})
        }
    save(out / "stats.json", summary)
    save(out / "upstream.json", z["masked"])
    with (out / "trial.jsonl").open("w") as f:
        for r in archive:
            print(json.dumps(r, separators=(",", ":")), file=f)
    for n in bysize:
        print(n, summary[n]["word_range"], summary[n]["capacity"])
        for k, r in summary[n]["trials"].items():
            print(
                k,
                *[r[a].get("ok", 0) if a in r else "-" for a in ATTACKS],
                r.get("changed", "-"),
                r.get("modes", {}),
            )
    print(summary["review"])
    for k in ARMS.values():
        print(k, summary[1000]["trials"][k].get("review_passable"))
    print(summary["paired"]["old"]["word"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "panel", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--edit", action="store_true")
    reduce(**vars(p.parse_args()))
