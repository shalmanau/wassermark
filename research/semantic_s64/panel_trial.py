"""S64b, preregistered matched comparison of tile instructions and lexicons."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import median
import time

from . import code as c
from . import panel
from . import tasks as t
from . import trial as u

LEVELS = (
    "море".encode(), "гора".encode(), "свет".encode(), "поле".encode(),
    b"maritime", b"panorama", b"sunshine", b"citywalk",
    b"\x00tiles!\x00", b"\x00\x00river\x00", bytes(range(8)), bytes.fromhex("ff2486adca820001"),
)
assert len(set(LEVELS)) == 12 and not set(LEVELS) & set(u.LEVELS) and all(len(x) == 8 for x in LEVELS)
STYLES = ("prior", "panel")
READERS = {"old": t, "extended": panel}
AUTHORS = ("semantic", "diffusion")


def grid():
    for idx, raw in enumerate(LEVELS):
        b = c.Book.demo(64101 + idx)
        for style in STYLES:
            for lang in u.LANGS:
                if style == "prior":
                    text = t.issue(b, raw, "tiles", lang)
                else:
                    text = panel.issue(b, raw, lang)
                yield f"{idx:02d}-{style}-{lang}", idx, raw, b, style, lang, text


def blind(path):
    for k, author in enumerate(AUTHORS):
        pairs = [(key, text) for key, idx, _, _, style, lang, text in grid()
                 if style == "panel" and idx // 4 == k and lang == u.LANGS[idx % 2]]
        assert len(pairs) == 4
        random.Random(64177 + k).shuffle(pairs)
        u.dump(path/author/"items.json", [dict(id=i, text=s) for i, (_, s) in enumerate(pairs, 1)])
        (path/author/"RUBRIC.md").write_text(u.RUBRIC)
        u.dump(path/(author+".json"), [k for k, _ in pairs])


def read_inputs(path, manual):
    if manual:
        for reader in AUTHORS:
            grades = json.loads((path/"blind"/reader/"grades.json").read_text())
            order = json.loads((path/"blind"/(reader+".json")).read_text())
            assert len(grades) == 4
            for i, (entry, key) in enumerate(zip(grades, order, strict=True), 1):
                g = entry["grade"]
                assert entry["id"] == i and len(g) == 3 and set(g) <= set("01")
                assert "0" not in g or entry["note"]
                yield key, entry["translation"], g
    else:
        for lang in u.LANGS:
            outputs = json.loads((path/(lang+".json")).read_text())["outputs"]
            assert len(outputs) == 24 and all(s.endswith("-"+lang) for s in outputs)
            for key, text in outputs.items():
                yield key, text, ""


def score(path, manual):
    answers = {key: (idx, raw, b, style, lang) for key, idx, raw, b, style, lang, _ in grid()}
    inputs = list(read_inputs(path, manual))
    expected = {key for key, (i, _, _, style, lang) in answers.items()
                if not manual or (i < 8 and style == "panel" and lang == u.LANGS[i%2])}
    assert len(inputs) == len(expected) and {x[0] for x in inputs} == expected
    for key, tr, grade in inputs:
        idx, raw, b, style, lang = answers[key]
        target = "en" if lang == "ru" else "ru"
        orig = b.write(raw)
        for name, reader in READERS.items():
            status, errors = {}, {}
            for edit, text in u.variants(tr, target):
                tapes = reader.extract(text)
                status[edit] = u.outcome(b, raw, tapes)
                errors[edit] = [u.distance(x, y) for x, y in zip(orig, tapes)]
                if max(errors[edit]) <= 1:
                    assert status[edit] == "correct"
            yield dict(key=key, index=idx, style=style, source=lang, reader=name, grade=grade,
                       status=status, errors=errors,
                       joint=len(status) == 3 and all(s == "correct" for s in status.values()))


def summary(path, manual):
    rows = list(score(path, manual))
    counts = {}
    for style in STYLES:
        for reader in READERS:
            for source in (*u.LANGS, "all"):
                data = [x for x in rows if x["style"] == style and x["reader"] == reader
                        and (source == "all" or x["source"] == source)]
                if not data:
                    continue
                row = dict(n=len(data), exact=sum(not any(x["errors"]["translation"]) for x in data),
                           joint=sum(x["joint"] for x in data),
                           sufficient=sum(max(x["errors"]["translation"]) <= 1 for x in data),
                           failures_by_role=[sum(x["errors"]["translation"][j] > 1 for x in data)
                                             for j in range(3)])
                for step in ("translation", "substitute", "cross_role"):
                    row[step] = Counter(x["status"].get(step, "no_target") for x in data)
                if manual:
                    row["language"] = [sum(int(x["grade"][j]) for x in data) for j in range(3)]
                    row["all_quality"] = sum(x["grade"] == "111" for x in data)
                counts[f"{style}-{reader}-{source}"] = row
    matched = {}
    if not manual:
        for source in u.LANGS:
            results = {(x["index"], x["style"], x["reader"]): x["status"]["translation"]
                       for x in rows if x["source"] == source}
            matched[source] = Counter("/".join((results[i, "prior", "old"], results[i, "panel", "extended"]))
                                      for i in range(len(LEVELS)))
    return dict(counts=counts, matched=matched, rows=rows)


def stress():
    # A single word maps to exactly one of these 13 public equivalence classes.
    probes = "двумя трем четырьмя пятью красный зелёным синюю жёлтой окружности квадратиков треугольничкам звёздочек пример".split()
    assert len({panel.LEXICON.get(w.casefold().replace("ё", "е")) for w in probes}) == 13
    totals, words, reads = Counter(), {}, []
    for key, idx, raw, b, style, lang, text in grid():
        hits = tuple(t.TOKEN.finditer(text))
        words.setdefault(style+"-"+lang, []).append(len(hits))
        for reader in READERS.values():
            assert b.read(reader.extract(text)) == raw
        if style != "panel":
            continue
        plain = " ".join(x.group() for x in hits).upper().replace("Ё", "Е")
        assert b.read(panel.extract(plain)) == raw
        totals["no_punctuation"] += 1
        for match in hits:
            for word in probes:
                if word == match.group():
                    continue
                changed = text[:match.start()]+word+text[match.end():]
                data = panel.extract(changed)
                assert b.read(data) == raw
                totals["changed"] += 1
                totals["swap"] += sorted(map(len, data)) == [15, 16, 17]
        start = time.process_time_ns()
        for _ in range(100):
            assert b.read(panel.extract(text)) == raw
        reads.append((time.process_time_ns()-start)/100000)
    return dict(totals=totals, lengths=words, median_read_us=round(median(reads), 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("blind", "ru", "en", "machine", "manual", "stress"))
    p.add_argument("folder", type=Path)
    p.add_argument("--models", type=Path)
    args = p.parse_args()
    if args.step == "blind":
        blind(args.folder)
    elif args.step in u.LANGS:
        u.translate(args.models, args.folder/(args.step+".json"), args.step, cases=grid)
    else:
        result = stress() if args.step == "stress" else summary(args.folder, args.step == "manual")
        u.dump(args.folder/(args.step+".json"), result)
        print(result.get("counts", result))

