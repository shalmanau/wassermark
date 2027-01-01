"""Shortest complete checked byte among all clean sentence prefixes."""

from pathlib import Path
import json
import argparse

from research.landmark214.graph import Multi, available
from research.landmark214.observation import table
from research.landmark214.walks import next_parts
from research.density221.code import legal, reachable, deliver
from research.expand218.evaluate import truncate
from research.mixtures212.probe import article, materialize, Variant
from wassermark.meaning_text import words


def keep(doc, n):
    r = doc["rows"][n - 1]
    end = r["start"] + len(r["values"][0]["text"])
    return dict(doc, rows=doc["rows"][:n], text=doc["text"][:end])


def curve(doc, F):
    reader = Multi(F, 9, "cycle")
    rows = available(doc, reader)
    rows_last = []
    for r in doc["rows"]:
        one = dict(
            rows=[r], text=doc["text"][: r["start"] + len(r["values"][0]["text"])]
        )
        rows_last.append(available(one, reader)[0])
    data = []
    for j in range(len(rows)):
        part = keep(doc, j + 1)
        full = rows[:j] + [rows_last[j]]
        record = dict(n=j + 1, words=len(words(part["text"])))
        for k in (8, 16):
            groups = legal(part, full, k)
            if all(groups):
                count, _ = reachable(groups, k)
                record[str(k)] = sum(count(i) for i in range(256))
                if k == 16:
                    record["checked"] = count(0)
            else:
                record[str(k)] = None
                if k == 16:
                    record["checked"] = None
        data.append(record)
    return data


def run(root, archive, plus, out, examples):
    data = []
    for start in [0, 10]:
        indices = range(start, start + 10)
        docs = [article(root, i) for i in indices] + [article(plus, i) for i in indices]
        paths = list(
            dict.fromkeys(
                p
                for i in indices
                for p in (
                    archive / f"{i // 5 * 5}.jsonl",
                    archive / f"more{i}.jsonl",
                    plus / f"{i}.jsonl",
                )
            )
        )
        F = table(docs, paths).__getitem__
        for i in indices:
            doc = article(plus, i)
            record = dict(index=i, id=doc["id"])
            for name, d in [("base", truncate(doc)), ("extra", doc)]:
                cases = curve(d, F)
                record[name] = dict(cases=cases)
                for k, goal in [("checked", 256), ("8", 256), ("16", 65536)]:
                    a = min(
                        (v for v in cases if v[k] == goal),
                        key=lambda v: v["words"],
                        default=None,
                    )
                    record[name][k] = None if not a else a["words"]
            print(i, record["base"]["checked"], record["extra"]["checked"], flush=True)
            data.append(record)
    out.write_text(json.dumps(data) + "\n")
    best = min(
        (r["extra"]["checked"], r["index"]) for r in data if r["extra"]["checked"]
    )
    i = best[1]
    r = data[i]
    n = next(v["n"] for v in r["extra"]["cases"] if v["checked"] == 256)
    doc = article(plus, i)
    d = keep(doc, n)
    F = table(
        [article(root, i), doc],
        [
            archive / f"{i // 5 * 5}.jsonl",
            archive / f"more{i}.jsonl",
            plus / f"{i}.jsonl",
        ],
    ).__getitem__
    t, log = deliver(d, Multi(F, 9, "cycle"), 8, 0x68)
    assert log["count"] == 256
    v = [Variant(j, 0, 0, 0) for j in log["choices"]]
    forwarded = materialize(d, v, -1)
    assert [F(s) for s in next_parts(t)] == [
        a["values"][b.j]["after"] for a, b in zip(d["rows"], v, strict=True)
    ]
    examples.mkdir(exist_ok=True)
    for name, value in [("source", d["text"]), ("marked", t), ("retold", forwarded)]:
        (examples / f"short-{name}.txt").write_text(value)
    print(
        best, doc["id"], log["edits"], len(words(t)), len(words(forwarded)), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "archive", "plus", "out", "examples"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
