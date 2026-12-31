"""Measure four-byte reliability per document without picking messages."""
from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from random import Random

from research.meaning_native.experiment import Receiver
from research.meaning_native.panels import lines
from wassermark.meaning_native import prepare, write
from wassermark.meaning_text import Edit, apply


def run(source, bank, out, start, stop):
    docs = lines(source)
    controls = lines(bank / "metrics.jsonl")
    assert len(controls) == len(docs) == 40
    receiver = Receiver()
    try:
        with out.open("x") as stream:
            for index in range(start, stop):
                d = docs[index]
                previous = controls[index]
                i, text = d["id"], d["text"]
                assert i == previous["id"]
                original = previous["trials"]["raw0"]
                raw = json.loads((bank / (i + ".bank")).read_bytes())
                edits = prepare(text, [Edit(**e) for es in raw.values() for e in es])
                assert len(edits) == previous["choices"]
                trials = []
                for j in range(10):
                    msg = Random(154000 + int(i) + 100000000*j).randbytes(4).hex()
                    result = write(text, msg, edits)
                    data = dict(attempt=j, sent=False)
                    if result:
                        assert apply(text, result.edits) == result.text
                        r = receiver.verify(result.text, msg)
                        data.update(sent=True, changes=len(result.edits),
                                    digest=sha256(result.text.encode()).hexdigest(),
                                    exact=r["copy"]["exact"], wrong=r["copy"]["wrong"],
                                    normalized=r["retyped"]["exact"], false_read=r["retyped"]["wrong"])
                    if j == 0:
                        assert original["ok"] == data.get("exact", False)
                        assert original.get("sha256") == data.get("digest")
                    trials.append(data)
                doc = dict(id=i, index=index, capacity=previous["capacity"], trials=trials)
                print(json.dumps(doc), file=stream, flush=True)
                print(index, i, sum(t.get("exact", False) for t in trials), flush=True)
    finally:
        receiver.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bank", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=40)
    run(**vars(p.parse_args()))
