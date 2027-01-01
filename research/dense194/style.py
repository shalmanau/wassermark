"""Diagnostic upper ceiling if sentence-level spacing were delayed to selection."""

from pathlib import Path
import sys
import json
from statistics import median, mean
from collections import Counter

from wassermark import (
    meaning_forms as forms,
    meaning_attribution as attrib,
    meaning_dense as dense,
    meaning_substitute as sub,
)
from wassermark.meaning_native import _span_key, prepare, safe_bank
from wassermark.meaning_text import Edit
from wassermark.meaning_syntax import parse_session
from wassermark.meaning_boundary import bound
from .baselines import dataset


def run(folder, inp, base, out):
    log = Counter()
    stats = []
    with out.open("w") as stream:
        for d, text in dataset(inp):
            cache = json.loads((base / (d + ".json")).read_text())
            before = [Edit(**x) for x in cache["bank"]]
            options = [Edit(**x) for row in cache["pools"].values() for x in row]
            known = {_span_key(text, e) for e in before}
            with parse_session():
                extra = [
                    *forms._variants(text, folder),
                    *attrib._variants(text, folder),
                    *dense._variants(text, folder, sub._load(folder)),
                ]
            after = safe_bank(text, prepare(text, options + extra))
            delta = bound(text, after) - bound(text, before)
            add = [
                e
                for e in after
                if _span_key(text, e) not in known and e.kind not in ("inside", "adjacent")
            ]
            for e in add:
                log[e.kind] += 1
                row = dict(
                    doc=d,
                    a=e.kind,
                    old=text[e.start : e.end],
                    new=e.text,
                    window=text[max(0, e.start - 35) : e.start]
                    + "["
                    + text[e.start : e.end]
                    + " → "
                    + e.text
                    + "]"
                    + text[e.end : e.end + 35],
                )
                print(json.dumps(row, ensure_ascii=False), file=stream)
            stats.append(delta)
            print(d, len(add), round(delta, 2), flush=True)
            stream.flush()
    print("summary", median(stats), mean(stats), log)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
