"""Old-article smoke run for the decision function and end-to-end bounds."""

from pathlib import Path
from statistics import median, mean
from collections import Counter
import json, argparse
from random import Random

from research.communication194.geometry import records
from wassermark.meaning_transport import write
from wassermark.meaning_channel import recover, Found
from wassermark.meaning_text import apply
from wassermark.meaning_witness import certify
from research.holdout198.attacks import local


def test(source, cache, result):
    with result.open("w") as stream:
        for i, (item, bank) in enumerate(records(source, cache)):
            did = item["id"]
            msg = Random(154000 + int(did)).randbytes(4).hex()
            for k, content in [
                ("bits", msg),
                ("phrase", "встретимся завтра"),
                ("word", "спасибо"),
            ]:
                t = item["text"]
                q = write(t, content, bank)
                row = dict(id=did, label=k)
                if q:
                    y = recover(q.text)
                    assert isinstance(y, Found) and y.message == content
                    row.update(mode=y.method, n=len(q.edits))
                    attacks = local(q.text, did)
                    edits = list(q.edits)
                    del edits[Random(198781 + int(did)).randrange(len(edits))]
                    attacks["undo"] = apply(t, edits)
                    for a, damaged in attacks.items():
                        z = recover(damaged)
                        row[a] = isinstance(z, Found) and z.message == content
                    if y.method == "N":
                        row["proof"] = certify(q.text).__dict__
                print(json.dumps(row), file=stream, flush=True)
            print(i, end=" ", flush=True)
    stats(result)


def stats(result):
    rows = [json.loads(line) for line in result.read_text().splitlines()]
    for k in ("bits", "phrase", "word"):
        sub = [r for r in rows if r["label"] == k and "mode" in r]
        proofs = [r["proof"] for r in sub if "proof" in r]
        print(
            k,
            len(sub),
            Counter(r["mode"] for r in sub),
            *(sum(r[a] for r in sub) for a in ("word", "drop", "group", "undo")),
            median(r["n"] for r in sub),
            *[
                round(mean(z[j] for z in proofs), 4)
                for j in ("excluded", "replace", "delete")
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("source", "cache", "result"):
        p.add_argument(arg, type=Path)
    test(**vars(p.parse_args()))
