"""S64c fresh, masked translations of eight 64-bit exercises."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from . import code as c
from . import order as o
from . import panel
from . import trial as u
from .order_trial import read

READERS = {"semantic": (0, 1, 2), "diffusion": (3, 4, 5), "root": (6, 7)}


def grid():
    rng = random.Random(64300)
    for idx in range(8):
        raw = rng.randbytes(8)
        book = c.Book.demo(64301+idx)
        lang = u.LANGS[idx % 2]
        yield idx, book, raw, lang, panel.issue(book, raw, lang)


def blind(path):
    examples = {idx: text for idx, _, _, _, text in grid()}
    for k, (author, positions) in enumerate(READERS.items()):
        seq = list(positions)
        random.Random(64377+k).shuffle(seq)
        u.dump(path/author/"items.json", [dict(id=i, text=examples[j]) for i,j in enumerate(seq, 1)])
        (path/author/"RUBRIC.md").write_text(
            u.RUBRIC.replace("четыре разных задания", f"{len(seq)} разных задания"))
        u.dump(path/(author+".json"), seq)


def summary(path):
    answers = {idx: (b, raw, lang, text) for idx,b,raw,lang,text in grid()}
    tests = []
    for reviewer, positions in READERS.items():
        order = json.loads((path/(reviewer+".json")).read_text())
        qa = json.loads((path/reviewer/"items.json").read_text())
        grades = json.loads((path/reviewer/"grades.json").read_text())
        assert sorted(order) == list(positions)
        for i,(idx,q,g) in enumerate(zip(order,qa,grades,strict=True), 1):
            b, raw, lang, text = answers[idx]
            grade = g["grade"]
            assert q == dict(id=i, text=text) and g["id"] == i
            assert len(grade) == 3 and set(grade) <= {"1","0"} and ("0" not in grade or g["note"])
            errors, statuses, old, newly = {}, {}, {}, {}
            for name, tr in u.variants(g["translation"], "en" if lang == "ru" else "ru"):
                tapes = panel.extract(tr)
                errors[name] = [u.distance(x, y) for x,y in zip(b.write(raw), tapes)]
                old[name] = u.outcome(b, raw, tapes)
                statuses[name] = read(tr, b, raw)
                if old[name] != statuses[name]:
                    z = o.public(tr)
                    assert old[name] == "refusal" and z.special is not None
                    newly[name] = dict(lengths=list(map(len,tapes)), masks=z.alignments, choices=len(z.choices))
            tests.append(dict(index=idx, source=lang, grade=grade, reviewer=reviewer,
                              errors=errors, old=old, statuses=statuses, newly=newly))
    assert len(tests) == 8
    counts = dict(language=[sum(int(x["grade"][j]) for x in tests) for j in range(3)])
    for col in ("old", "statuses"):
        data = [x[col] for x in tests]
        cnt = dict(joint=sum(len(y)==3 and all(z=="correct" for z in y.values()) for y in data))
        for step in ("translation", "substitute", "cross_role"):
            cnt[step] = Counter(x.get(step, "no_target") for x in data)
        counts[col] = cnt
    return dict(counts=counts, rows=tests)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("blind", "score"))
    cli.add_argument("path", type=Path)
    opt = cli.parse_args()
    if opt.step == "blind":
        blind(opt.path)
    else:
        result = summary(opt.path)
        u.dump(opt.path.parent/"confirmation.json", result)
        print(result["counts"])
