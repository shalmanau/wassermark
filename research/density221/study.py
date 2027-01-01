"""Fresh natural-text study. Replay saved forward edges and inspect every checked bit count."""

from argparse import ArgumentParser
import json
from pathlib import Path
from random import Random

from research.landmark214.graph import Multi, available
from research.landmark214.check import measure, draw
from research.landmark214.short import prefix
from research.landmark214.observation import table
from research.mixtures212.probe import article, materialize, Variant
from research.expand218.evaluate import truncate
from wassermark.meaning_text import words
from .code import deliver, read


def sample(doc, F, raw):
    reader = Multi(F, 9, "cycle")
    groups = available(doc, reader)
    result = dict(
        actual=len(words(doc["text"])),
        n=len(doc["rows"]),
        forms=sum(len(r["values"]) for r in doc["rows"]),
    )
    if raw:
        result["raw"] = [measure(doc, groups, reader, F, k, 0) for k in (8, 16, 24, 32)]
        for record in result["raw"]:
            if record["present"]:
                record["phrases"] = record.pop("edits")
                record["edits"] = sum(
                    len(r["values"][j].get("ops", [0]))
                    for r, j in zip(doc["rows"], record["choices"], strict=True)
                    if j
                )
    for bits in (8, 16):
        payload = draw(doc, bits)
        marked, log = deliver(doc, reader, bits, payload, groups=groups)
        log.update(
            payload=payload,
            original=read(doc["text"], reader, bits),
            present=marked is not None,
        )
        if marked is not None:
            v = [Variant(j, 0, 0, 0) for j in log["choices"]]
            rng = Random(214000 + int(doc["id"]))
            for mask in [0, -1] + [rng.getrandbits(len(v)) for _ in range(8)]:
                t = materialize(doc, v, mask)
                fresh = Multi(F, 9, "cycle")
                assert read(t, fresh, bits) == payload
            log["phrases"] = sum(j > 0 for j in log["choices"])
            log.pop("changes")
        result[str(bits)] = log
    result.update(calls=reader.calls)
    return result


def run(root, out, start, stop):
    rows = []
    for i in range(start, stop):
        doc = article(root, i)
        F = table([doc], [root / f"{i}.jsonl"]).__getitem__
        for n in (1000, 750, 500):
            part = prefix(doc, n) if n < 1000 else doc
            row = dict(index=i, id=doc["id"], n=n)
            for tag, group in [("base", truncate(part)), ("extra", part)]:
                row[tag] = sample(group, F, tag == "extra")
            rows.append(row)
        print(i, flush=True)
    out.write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    run(**vars(p.parse_args()))
