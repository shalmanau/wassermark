"""Diagnostic reconstruction of substitution classes from collapsed tree records."""

import json
from pathlib import Path
import sys
from .baselines import dataset
from wassermark.meaning_care import Care
from wassermark.meaning_text import Edit, words
from wassermark.meaning_native import _span_key


def run(inp, base, records, out):
    docs = dict(dataset(inp))
    valid = {k: Care(s) for k, s in docs.items()}
    keys = {
        d: {_span_key(s, Edit(**r)) for r in json.loads((base / (d + ".json")).read_text())["bank"]}
        for d, s in docs.items()
    }
    with out.open("w") as stream:
        for i, r in enumerate(map(json.loads, records.read_text().splitlines())):
            d = r["doc"]
            e = Edit(r["start"], r["end"], r["new"], 1.5, "substitute")
            if (
                not r["guard"]
                or not r["safe"]
                or _span_key(docs[d], e) in keys[d]
                or not valid[d].valid(e)
            ):
                continue
            if "сегодня" in words(r["new"]) + words(r["old"]):
                continue
            r["i"] = i
            r["window"] = (
                docs[d][max(0, e.start - 36) : e.start]
                + "["
                + r["old"]
                + " → "
                + e.text
                + "]"
                + docs[d][e.end : e.end + 30]
            )
            print(json.dumps(r, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
