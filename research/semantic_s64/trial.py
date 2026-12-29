"""S64 fixed set of arithmetic and reading tasks, with independent translation."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import resource
import time

from . import code as c
from . import tasks as t

LEVELS = (
    None, b"\x00", b"hu", b"\x001\x00", b"code", b"learn",
    b"routes", b"letters", "парк".encode(), b"\x00\x00plot!\x00",
    bytes(range(248, 256)), b"\xff"*8,
)
THEMES = ("tiles", "trail")
LANGS = ("ru", "en")
RUBRIC = """# Учебные задания

Только RUBRIC.md и items.json. Перед тобой четыре разных задания. Для каждого отдельно оцени бинарными цифрами в указанном порядке.

1. Язык грамматически корректен и понятен без расшифровки.
2. Это осмысленное упражнение для школьника. По описанию можно выполнить задание.
3. Текст естественен именно как учебное упражнение, без странных оборотов или навязчивых повторов.

Затем переведи текст полностью на второй язык (английский ↔ русский) по смыслу, как для школьника. Сохрани порядок указаний и все подробности, но свободно меняй порядок слов и используй естественные выражения. Разрешены цифры и слова. Можно немного поправить стилистику инструкций, но не значения. Не подбирай особые способы записи.

Рядом запиши grades.json, массив в исходном порядке [{"id":1,"grade":"111","note":"","translation":"..."}, ...]. Краткая причина обязательна при нуле, при сомнении ставь ноль. Не читай другие материалы до фиксации.
"""


def dump(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n")


def grid():
    for idx, raw in enumerate(LEVELS):
        b = c.Book.demo(64001+idx)
        for theme in THEMES:
            for lang in LANGS:
                yield f"{idx:02d}-{theme}-{lang}", idx, raw, b, theme, lang, t.issue(b, raw, theme, lang)


def blind(folder):
    for k, author in enumerate(("semantic", "diffusion")):
        data = []
        for key, idx, _, _, theme, lang, text in grid():
            if idx == 8 + (k*2 + THEMES.index(theme) + 2*LANGS.index(lang)) % 4:
                data.append((key, text))
        assert len(data) == 4
        random.Random(64077+k).shuffle(data)
        dump(folder/author/"items.json", [dict(id=i, text=text) for i, (_, text) in enumerate(data, 1)])
        (folder/author/"RUBRIC.md").write_text(RUBRIC)
        dump(folder/(author+".json"), [key for key, _ in data])


def translate(models, path, lang, *, cases=grid):
    from importlib.metadata import version
    import torch

    from wassermark.encoders import Translator
    from research.rewriting.generate import split

    torch.set_num_threads(1)
    target = {"ru": "en", "en": "ru"}[lang]
    name = lang+"-"+target
    checkpoint = models/name
    refs = json.loads((Path(__file__).parent/"weights.json").read_text())[name]
    for file, values in refs["files"].items():
        if hashlib.sha256((checkpoint/file).read_bytes()).hexdigest() != values["sha256"]:
            raise ValueError(f"Different weights file {file}")
    source = {key: split(text) for key, _, _, _, _, ll, text in cases() if lang == ll}
    text = list(dict.fromkeys(x for doc in source.values() for x in doc))
    start = time.process_time()
    model = Translator(checkpoint)
    assert max(map(len, model.tokenizer(text)["input_ids"])) <= 256
    result = model.translate(text, batch_size=8, max_new_tokens=96, beams=1)
    lookup = dict(zip(text, result, strict=True))
    output = {key: " ".join(lookup[s] for s in doc) for key, doc in source.items()}
    meta = dict(source=lang, repo=refs["repo"], revision=refs["revision"], sentences=len(text),
                versions={k: version(k) for k in ("torch", "transformers", "sentencepiece")},
                cpu=round(time.process_time()-start, 3), max_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump(path, dict(meta=meta, outputs=output))
    print(meta, flush=True)


def distance(x, y):
    row = list(range(len(x)+1))
    for j, b in enumerate(y, 1):
        prev = row
        row = [j]
        for i, a in enumerate(x, 1):
            row.append(min(row[-1]+1, prev[i]+1, prev[i-1]+int(a != b)))
    return row[-1]


def outcome(book, raw, data):
    try:
        found = book.read(data)
    except c.Refusal:
        return "refusal"
    return "correct" if found == raw else "wrong"


def variants(text, lang):
    yield "translation", text
    color = next((h for h in t.find(text) if h.role == 1), None)
    if not color:
        return
    alias = (t.COLOURS if lang == "en" else t.RU_NOM)[(color.symbol+1) % 4]
    for label, token in (("substitute", alias), ("cross_role", "two" if lang == "en" else "две")):
        yield label, text[:color.start]+token+text[color.end:]


def score(rows, folder, manual):
    answers = {key: (idx, raw, b, theme, ll, text) for key, idx, raw, b, theme, ll, text in grid()}
    for key, tr, grade in rows:
        idx, raw, b, theme, lang, source = answers[key]
        target = "en" if lang == "ru" else "ru"
        orig = b.write(raw)
        statuses, errors = {}, {}
        for name, result in variants(tr, target):
            tapes = t.extract(result)
            statuses[name] = outcome(b, raw, tapes)
            errors[name] = [distance(x, y) for x, y in zip(orig, tapes)]
            if max(errors[name]) <= 1:
                assert statuses[name] == "correct"
        yield dict(key=key, theme=theme, lang=lang, width=8*len(raw or b""),
                   statuses=statuses, errors=errors, grade=grade)


def summary(folder, manual):
    rows = []
    if manual:
        for reader in ("diffusion", "semantic"):
            grades = json.loads((folder/"blind"/reader/"grades.json").read_text())
            order = json.loads((folder/"blind"/(reader+".json")).read_text())
            for i, (entry, key) in enumerate(zip(grades, order, strict=True), 1):
                assert entry["id"] == i and len(entry["grade"]) == 3 and set(entry["grade"]) <= set("01")
                rows.append((key, entry["translation"], entry["grade"]))
    else:
        for lang in LANGS:
            reports = json.loads((folder/(lang+".json")).read_text())["outputs"]
            assert len(reports) == 24
            rows.extend((key, text, "") for key, text in reports.items())
    records = list(score(rows, folder, manual))
    counts = {}
    for theme in THEMES+("all",):
        for lang in LANGS+("all",):
            data = [r for r in records if r["theme"] in (theme, ) or theme == "all"]
            data = [r for r in data if r["lang"] == lang or lang == "all"]
            levels = ("translation", "substitute", "cross_role")
            res = dict(n=len(data), exact=sum(not any(x["errors"]["translation"]) for x in data),
                       full=sum(x["width"] == 64 for x in data),
                       full_ok=sum(x["width"] == 64 and x["statuses"]["translation"] == "correct" for x in data),
                       sufficient=sum(max(x["errors"]["translation"]) <= 1 for x in data),
                       **{q: Counter(x["statuses"].get(q, "no_target") for x in data) for q in levels})
            if manual:
                res["language"] = [sum(int(x["grade"][j]) for x in data) for j in range(3)]
            counts[theme+"-"+lang] = res
    return dict(counts=counts, rows=records)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("step", choices=("blind", "ru", "en", "machine", "manual"))
    args.add_argument("folder", type=Path)
    args.add_argument("--models", type=Path)
    opts = args.parse_args()
    if opts.step == "blind":
        blind(opts.folder)
    elif opts.step in LANGS:
        translate(opts.models, opts.folder/(opts.step+".json"), opts.step)
    else:
        result = summary(opts.folder, opts.step == "manual")
        dump(opts.folder/(opts.step+".json"), result)
        print(result["counts"]["all-all"])
