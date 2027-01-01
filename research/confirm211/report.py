"""Summarize S211 with paired outcomes, technical refusals in denominators."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
from statistics import median

from research.holdout198.report import describe, load, paired, save, votes
from research.meaning_native.outcomes import fraction
from research.confirm211.study import labels, status
from research.holdout198.study import messages, digest
from wassermark.meaning_burst import receive
from wassermark.meaning_protocol import recover as legacy


def unpack(src):
    for i in range(80, 160):
        for n in (1000, 750, 500):
            row = {}
            for part in ("main", "mini", "size"):
                cases = list(labels(n, part))
                if not cases:
                    continue
                batch = load(src / f"{i}-{n}-{part}.metrics")
                assert list(batch["trials"]) == cases
                if row:
                    assert all(
                        row[k] == batch[k]
                        for k in ("index", "id", "n", "words", "sha", "choices")
                    )
                    row["trials"].update(batch["trials"])
                else:
                    row = batch
            assert row["index"] == i and row["n"] == n
            yield row


def summary(data):
    methods = defaultdict(lambda: defaultdict(dict))
    for row in data:
        for name, result in row["trials"].items():
            methods[row["n"]][name][row["id"]] = result
    numbers = {}
    for n, writers in methods.items():
        numbers[str(n)] = d = {}
        for writer, records in writers.items():
            assert len(records) == 80
            d[writer] = s = describe(records)
            for k in ("edits", "read_ms"):
                value = [r[k] for r in records.values() if k in r]
                if value:
                    s[k] = median(value)
            if writer == "bag":
                s["mix"] = dict(
                    Counter(r["mix"] for r in records.values() if "mix" in r)
                )
                s["level2"] = sum(r.get("width") == 40 for r in records.values())
        d["paired"] = {}
        for criterion in (
            "clean",
            "word",
            "drop",
            "group",
            "undo",
            "natural",
            "phrase",
            "review-passable",
            "review-clean",
            "natural-passable",
            "phrase-passable",
            "undo-passable",
        ):
            kind, _, quality = criterion.partition("-")
            if not any(
                (kind == "review" and "review" in row)
                or kind in row
                and (not quality or "review" in row)
                for row in writers["release"].values()
            ):
                continue

            def values(name):
                return {
                    did: (kind == "review" or row.get(kind) == "ok")
                    and (not quality or row.get("review", {}).get(quality, False))
                    for did, row in writers[name].items()
                }

            d["paired"][criterion] = paired(values("release"), values("old"))
    main = methods[1000]["release"]
    numbers["expanded"] = {}
    for label, fn in [
        ("all", lambda r: True),
        ("p", lambda r: r.get("mode") == "P"),
        ("eligible", lambda r: r.get("bonus")),
    ]:
        taken = [r for r in main.values() if fn(r)]
        cell = numbers["expanded"][label] = dict(n=len(taken))
        for kind in ("burst", "split"):
            for count in (2, 3, 4):
                k = kind + str(count)
                exists = [r for r in taken if k in r]
                cell[k] = dict(
                    observed=len(exists),
                    skipped=len(taken) - len(exists),
                    new=dict(Counter(r[k] for r in exists)),
                    before=dict(Counter(r[k + "-base"] for r in exists)),
                    exact=fraction(sum(r[k] == "ok" for r in exists), len(taken)),
                )
    return numbers


def review(src, panel, out, data):
    common = {
        arm: {r["id"]: r["trials"][name] for r in data if r["n"] == 1000}
        for arm, name in (("new", "release"), ("old", "old"))
    }
    q, records = votes(panel, dict(**common, masked={}))
    del q["masked"]
    save(out / "votes.json", records)
    keys = load(panel / "assignment.json")["edits"]
    changes = load(panel / "change" / "review.json")
    assert set(keys) == {v["case"] for v in changes} and len(keys) == len(changes)
    archive = []
    for v in changes:
        did = keys[v["case"]]
        msg = messages(0, did, [None])["raw0"]
        t = v["text"]
        archive.append(
            dict(
                id=did,
                case=v["case"],
                hash=digest(t),
                word=v["word"],
                phrase=v["phrase"],
            )
        )
        for name, arm, reader in (("release", "new", receive), ("old", "old", legacy)):
            trial = common[arm][did]
            if trial["clean"] != "ok":
                continue
            base = (src / f"{did}-1000-{name}.txt").read_text()
            assert digest(base) == trial["sha"] and base.count(t) == 1
            for k, what in (("natural", "word"), ("phrase", "phrase")):
                x, y = v[what]
                if not x or not y:
                    continue
                assert t.count(x) == 1 and x != y
                result = base.replace(t, t.replace(x, y))
                trial[k] = status(reader(result), msg)
    save(out / "edits.json", archive)
    save(out / "quality.json", q)


def run(src, out, panel=None):
    out.mkdir(exist_ok=True, parents=True)
    data = list(unpack(src))
    if panel:
        review(src, panel, out, data)
    result = summary(data)
    save(out / "summary.json", result)
    (out / "articles.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in data)
    )
    for n in ("1000", "750", "500"):
        for name, x in result[n].items():
            if name == "paired":
                continue
            keys = (
                "clean",
                "word",
                "drop",
                "group",
                "undo",
                "typed",
                "mix",
                "natural",
                "phrase",
            )
            print(
                n,
                name,
                *[x[k].get("ok", 0) if k in x else "-" for k in keys],
                x.get("level2", ""),
                x.get("edits", ""),
            )
    print(
        "P",
        result["expanded"]["p"]["n"],
        "eligible",
        result["expanded"]["eligible"]["n"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--panel", type=Path)
    run(**vars(p.parse_args()))
