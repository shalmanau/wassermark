"""S64c+. Verify label-order selection and route handling."""
from __future__ import annotations

import argparse
from collections import Counter
import itertools as it
import json
from pathlib import Path
import time

from . import adaptive as a
from . import code as c
from . import order
from . import order_confirm
from . import panel
from . import panel_trial as p
from . import trial as u


def orientation_tests():
    numbers = Counter()
    for perm, sign in ((a.PANEL,1), (a.PANEL,-1), (a.TRAIL_RU,1), (a.TRAIL_EN,-1)):
        line = perm*c.N
        for i,j in it.combinations(range(48), 2):
            changed = line[:i]+line[i+1:j]+line[j+1:]
            assert a.orientation(changed, sign*46) == perm
            numbers["dropped"] += 1
        for i,j in it.combinations_with_replacement(range(49), 2):
            for x,y in it.product(range(3), repeat=2):
                changed = line[:i]+(x,)+line[i:j]+(y,)+line[j:]
                assert a.orientation(changed, sign*46) == perm
                numbers["inserted"] += 1
    return numbers


def routes():
    numbers = Counter()
    for key, _, raw, book, theme, lang, text in u.grid():
        if theme != "trail":
            continue
        hits = tuple(panel.find(text))
        assert len(hits) == 48 and a.public(text).read(book) == raw
        for x,y in it.combinations(hits,2):
            changed = text[:x.start]+" "+text[x.end:y.start]+" "+text[y.end:]
            plan = a.public(changed)
            assert plan.price <= c.PRICE and plan.read(book) == raw
            numbers["dropped"] += 1
        # Both insertions use the script opposite to the instruction.
        probes = (("five","two"), ("green","blue"), ("south","east")) if lang=="ru" else (
                  ("три", "пять"), ("красным", "жёлтым"), ("север", "восток"))
        starts = [h.start for h in hits]+[len(text)]
        for i,j in it.combinations_with_replacement(starts,2):
            for x,y in probes:
                changed = text[:i]+" "+x+" "+text[i:j]+" "+y+" "+text[j:]
                plan = a.public(changed)
                assert plan.price <= c.PRICE and plan.read(book) == raw
                numbers["inserted"] += 1
        print(key, numbers, flush=True)
    return numbers


def transfer():
    root = Path(__file__).parent
    original = {key: lang for key, _, _, _, _, lang, _ in p.grid()}
    cases = []
    for manual in (False, True):
        for key,text,_ in p.read_inputs(root/"replay_b", manual):
            if "panel" in key:
                cases.append((text, original[key]))
    samples = list(order_confirm.grid())
    folder = root/"replay_c"/"blind"
    for name in order_confirm.READERS:
        ids = json.loads((folder/(name+".json")).read_text())
        grades = json.loads((folder/name/"grades.json").read_text())
        for idx, item in zip(ids, grades, strict=True):
            cases.append((item["translation"], samples[idx][3]))
    numbers = Counter()
    for text, src in cases:
        for step, result in u.variants(text, "en" if src == "ru" else "ru"):
            try:
                base = order.public(result)
            except c.Refusal:
                try:
                    a.public(result)
                except c.Refusal:
                    numbers[step] += 1
                    continue
                raise AssertionError("different pre-filter")
            assert base == a.public(result)
            numbers[step] += 1
    return numbers


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    opt = cli.parse_args()
    start = time.process_time()
    result = dict(orientation=orientation_tests(), translations=transfer(), routes=routes(),
                  cpu=round(time.process_time()-start,3))
    u.dump(opt.output, result)
    print(result)

