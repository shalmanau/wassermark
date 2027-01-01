"""Upper diagnostic of carrying a licensed subject through an ellipsis chain."""

from pathlib import Path
import json
from statistics import median, mean
import sys
from .baselines import dataset

from wassermark.meaning_forms import _actor, _recover, _rivals, _MARKUP, _RUS
from wassermark.meaning_editor import sentences
from wassermark.meaning_syntax import _TOKEN, _load
from wassermark.meaning_native import _protected_blocks, _span_key, prepare, safe_bank
from wassermark.meaning_text import Edit
from wassermark.meaning_boundary import bound


def generate(text, parser):
    source = None
    stop = steps = 0
    blocked = _protected_blocks(text)
    for off, s in sentences(text):
        if text[stop:off].strip() or "\n\n" in text[stop:off]:
            source = None
        stop = off + len(s)
        if (
            len(s) > 750
            or not _RUS.search(s)
            or _MARKUP.search(s)
            or not s.endswith(".")
            or any(blocked[off:stop])
        ):
            source = None
            continue
        matches = tuple(_TOKEN.finditer(s))
        t = parser.parse(tuple(m[0] for m in matches))
        if not t:
            source = None
            continue
        owner = _actor(t, prior=True)
        if owner:
            source = (t, owner)
            steps = 0
            continue
        if not source or steps > 2:
            continue
        old, actor = source
        options = list(_recover(t, old, actor))
        if not options:
            source = None
            continue
        for r in options:
            a, b = matches[r.a].start() + off, matches[r.b - 1].end() + off
            v = r.output
            if r.a == 0:
                v = v[0].upper() + v[1:]
            if steps:
                yield Edit(a, b, v, 1.8, "chain")
        if _rivals(t, -1, 0, len(t), actor[-1]):
            source = None
        steps += 1


def run(folder, inp, base, out):
    log = 0
    stats = []
    parser = _load("ru", (folder / "parser").resolve())
    with out.open("w") as stream:
        for d, text in dataset(inp):
            before = [Edit(**x) for x in json.loads((base / (d + ".json")).read_text())["bank"]]
            known = {_span_key(text, x) for x in before}
            add = [
                x
                for x in safe_bank(text, prepare(text, generate(text, parser), compose=False))
                if _span_key(text, x) not in known
            ]
            delta = bound(text, before + add) - bound(text, before)
            for x in add:
                log += 1
                row = dict(
                    doc=d,
                    a=x.kind,
                    old=text[x.start : x.end],
                    new=x.text,
                    window=text[max(0, x.start - 80) : x.start]
                    + "["
                    + text[x.start : x.end]
                    + " → "
                    + x.text
                    + "]"
                    + text[x.end : x.end + 35],
                )
                print(json.dumps(row, ensure_ascii=False), file=stream)
            stats.append(delta)
    print(inp.stem, round(median(stats), 2), round(mean(stats), 2), log)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
