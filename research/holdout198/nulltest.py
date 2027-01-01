"""Blind false reads on unmarked text with independent, untouched IDs."""

from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
import argparse
from time import perf_counter

from research.meaning_native.outcomes import fraction
from wassermark.meaning_channel import recover, Found
from wassermark.meaning_protocol import recover as old_read
from wassermark.meaning_text import WORD_RE


def eligible(dump, exclude, sample, extra):
    import pyarrow.parquet as pq

    kept = full = 0
    for batch in pq.ParquetFile(dump).iter_batches(
        batch_size=512, columns=["id", "text"]
    ):
        for row in batch.to_pylist():
            if row["id"] in exclude or len(row["text"]) < 100:
                continue
            t = row["text"][:18000]
            tokens = list(WORD_RE.finditer(t))
            n = min(len(tokens), 1000)
            if n < 100 or (n != 1000 and kept >= sample):
                continue
            yield row["id"], n, t[: tokens[n - 1].end()]
            full += int(n == 1000)
            kept += 1
            if kept >= sample and full >= extra:
                return


def label(res):
    if not res:
        return "empty"
    if not isinstance(res, Found):
        return "ambiguous"
    return ("weak-" if res.tentative else "") + res.method


def score(rows, method):
    tags = Counter(r[method] for r in rows)
    solid = sum(
        n
        for k, n in tags.items()
        if not k.startswith("weak-") and k not in ("ambiguous", "empty")
    )
    return dict(
        modes=tags,
        confirmed=fraction(solid, len(rows)),
        weak=sum(v for k, v in tags.items() if k.startswith("weak-")),
    )


def run(dump, source, out, sample, extra):
    ids = {json.loads(r)["id"] for r in source.read_text().splitlines()}
    assert len(ids) == 160
    logs = out.with_suffix(".jsonl")
    rows = (
        [json.loads(r) for r in logs.read_text().splitlines()] if logs.exists() else []
    )
    sig = sha256()
    with logs.open("a") as f:
        for i, (did, n, t) in enumerate(eligible(dump, ids, sample, extra)):
            sig.update((did + "\n").encode())
            if i < len(rows):
                assert rows[i]["id"] == did and rows[i]["n"] == n
                continue
            then = perf_counter()
            result = recover(t)
            sec = perf_counter() - then
            old = label(old_read(t))
            row = dict(id=did, n=n, new=label(result), old=old, ms=round(1000 * sec, 4))
            print(json.dumps(row), file=f, flush=True)
            rows.append(row)
            if len(rows) % 1000 == 0:
                print(len(rows), flush=True)
    assert len(rows) >= sample
    long = [r for r in rows if r["n"] == 1000][:extra]
    sets = {"main": rows[:sample], "long": long}
    summary = {"ids_sha256": sig.hexdigest(), "n": len(rows)}
    for k, data in sets.items():
        summary[k] = {
            "new": score(data, "new"),
            "old": score(data, "old"),
            "ms": median(r["ms"] for r in data),
            "words": sum(r["n"] for r in data) / len(data),
            "overlap_with_main": sum(r["n"] == 1000 for r in rows[:sample])
            if k == "long"
            else None,
            "nonempty": [
                [r["id"], r["new"], r["old"]]
                for r in data
                if r["new"] != "empty" or r["old"] != "empty"
            ],
        }
    out.write_text(json.dumps(summary, indent=2) + "\n")
    for k in sets:
        print(k, summary[k]["new"]["confirmed"], summary[k]["old"]["confirmed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("dump", "source", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--sample", type=int, default=20000)
    p.add_argument("--extra", type=int, default=10000)
    run(**vars(p.parse_args()))
