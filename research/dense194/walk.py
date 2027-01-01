"""Upper diagnostic of re-entering a second grammar after a first accepted edit."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from statistics import median
from time import perf_counter

from wassermark import meaning_forms, meaning_flex, meaning_values, meaning_dense, meaning_substitute
from wassermark.meaning_editor import local_edit, sentences
from wassermark.meaning_native import _span_key, prepare, safe_bank, _resources
from wassermark.meaning_syntax import parse_session
from wassermark.meaning_text import Edit
from wassermark.meaning_boundary import bound
from .baselines import dataset


def second(t, folder):
    yield from meaning_forms.edits(t, folder)
    yield from meaning_flex.edits(t, folder)
    yield from meaning_values.edits(t, folder)
    yield from meaning_dense.edits(t, folder)
    if (folder / meaning_substitute.FILE).is_file():
        yield from meaning_substitute.edits(
            t, folder, models=_resources(folder), minimum=0.70, careful=True
        )


def walk(text, base, folder):
    known = {_span_key(text, e) for e in base}
    parts = list(sentences(text))
    for e in base:
        if e.kind in ("inside", "adjacent") or e.kind.startswith("flex-group"):
            continue
        frame = next(((o, s) for o, s in parts if o <= e.start < e.end <= o + len(s)), None)
        if not frame or len(frame[1]) > 750:
            continue
        o, s = frame
        a, b = e.start - o, e.end - o
        v = s[:a] + e.text + s[b:]
        end = a + len(e.text)
        if not any(z.isalpha() for z in v):
            continue
        for f in safe_bank(v, prepare(v, second(v, folder), compose=False)):
            if f.end <= a or f.start >= end:
                continue
            u = v[: f.start] + f.text + v[f.end :]
            e2 = local_edit(s, u, o, "expand-walk", 2.5)
            if not e2:
                continue
            k = _span_key(text, e2)
            if k in known:
                continue
            known.add(k)
            yield e2, e, f, v


def run(folder, inp, base, out):
    log = Counter()
    stats = []
    with out.open("w") as stream:
        for d, text in dataset(inp):
            before = [Edit(**x) for x in json.loads((base / (d + ".json")).read_text())["bank"]]
            tic = perf_counter()
            with parse_session():
                result = {z: (e, f, v) for z, e, f, v in walk(text, before, folder)}
            add = safe_bank(text, prepare(text, result.keys(), compose=False))
            delta = bound(text, before + list(add)) - bound(text, before)
            for x in add:
                z = Edit(x.start, x.end, x.text, 2.5, x.kind)
                e, f, v = result[z]
                log[(e.kind.split("-")[0], f.kind.split("-")[0])] += 1
                row = dict(
                    doc=d,
                    a=e.kind,
                    b=f.kind,
                    old=text[z.start : z.end],
                    new=z.text,
                    mid=v,
                    window=text[max(0, z.start - 35) : z.start]
                    + "["
                    + text[z.start : z.end]
                    + " → "
                    + z.text
                    + "]"
                    + text[z.end : z.end + 35],
                )
                print(json.dumps(row, ensure_ascii=False), file=stream)
            stats.append(delta)
            print(d, len(add), round(delta, 2), round(perf_counter() - tic, 2), flush=True)
            stream.flush()
    print("summary", median(stats), log)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
