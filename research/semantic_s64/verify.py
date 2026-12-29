"""Independent counts, period-agnostic trials, exhaustive local word perturbations."""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
import random
from statistics import median
import time

from . import code as c
from . import tasks as t
from .trial import LANGS, LEVELS, THEMES, dump, grid, outcome


def independent():
    """Forward recurrence using the four bit coordinates, not code._dp()."""
    state = {(0, 0, 0, -1): 1}
    for i in range(16):
        # If i=(a,b,c,d) in ascending powers, x*i is (d,a+d,b,c).
        a, b, d, e = [(i >> k) % 2 for k in range(4)]
        u = e + 2*(a ^ e) + 4*b + 8*d
        points = (0, i, u, i ^ u)
        nxt = Counter()
        for (total, sub, asc, prev), paths in state.items():
            for value, at in enumerate(points):
                nxt[total ^ value, sub ^ at, (asc+i*int(prev <= value)) % 16, value] += paths
        state = nxt
    sizes = Counter()
    for (x, y, a, _), v in state.items():
        sizes[x*256+y*16+a] += v
    return tuple(sizes[k] for k in range(1024))


def classes():
    start = time.process_time()
    table = c.counts()
    first = time.process_time()-start
    assert independent() == table
    assert sum(table) == 4**16
    assert min(table)**3 >= c.M
    return dict(count=len(table), total=sum(table), minimum=min(table), maximum=max(table),
                min_volume=min(table)**3, max_volume=max(table)**3, min_log=math.log2(min(table)**3),
                max_log=math.log2(max(table)**3), n_labels=c.M, upper_bit_count=math.log2(4**48/1000/49**3),
                risk=float(c.PRICE), risk_15=float(c.M*46**3/4**45), cold_ms=first*1000)


def words_check(text, raw, book):
    probes = ("два три четыре пять красный зелёным синюю жёлтой круги квадратом "
              "треугольниками звёзд север восток югу западе пример").split()
    assert len(probes) == 17
    assert len({t.LEXICON.get(w.casefold().replace("ё", "е")) for w in probes}) == 13
    matches = tuple(t.TOKEN.finditer(text))
    plain = " ".join(match.group().upper().replace("Ё", "Е") for match in matches)
    assert book.read(t.extract(plain)) == raw
    counts, classes = Counter(), Counter()
    for match in matches:
        for replace in probes:
            if replace == match.group():
                continue
            x = text[:match.start()]+replace+text[match.end():]
            seen = t.extract(x)
            pattern = tuple(len(r)-c.N for r in seen)
            counts["changed"] += 1
            if min(pattern) == -1 and max(pattern) == 1:
                counts["role_swap"] += 1
            assert book.read(seen) == raw
        classes[match.group().lower()] += 1
    counts.update(words=sum(classes.values()), no_punctuation=1)
    return counts


def falses():
    rng = random.Random(64501)
    rows = []
    for idx, raw in enumerate(LEVELS):
        b = c.Book.demo(64001+idx)
        hits = 0
        for _ in range(8192):
            tapes = tuple(tuple(d & 3 for d in rng.randbytes(16)) for _ in range(3))
            if outcome(b, raw, tapes) != "refusal":
                hits += 1
        rows.append(hits)
    return dict(per_book=rows, hits=sum(rows), n=8192*len(LEVELS))


def timings(book, raw, text):
    clean = t.extract(text)
    mixed = (clean[0][1:], clean[1][:10]+(0,)+clean[1][10:],
             (clean[2][0]^3,)+clean[2][1:])
    assert book.read(mixed) == raw
    times = {}
    for key, f in (("tapes", lambda: book.read(clean)),
                   ("three_edits", lambda: book.read(mixed)),
                   ("read_text", lambda: book.read(t.extract(text))),
                   ("issue_text", lambda: t.issue(book, raw))):
        values = []
        for _ in range(5):
            start = time.process_time_ns()
            for _ in range(300):
                f()
            values.append((time.process_time_ns()-start)/300_000)
        times[key+"_us"] = round(median(values), 2)
    return times


def run():
    intro = classes()
    print("counts", intro, flush=True)
    data = {}
    trials = []
    for key, idx, raw, b, theme, lang, text in grid():
        row = dict(key=key, width=len(raw or b"")*8, seed=64001+idx,
                   solution=t.answer(b.write(raw), theme), **words_check(text, raw, b))
        trials.append(row)
        if idx == 8 and lang == "ru" and theme == "tiles":
            data["timing"] = timings(b, raw, text)
            data["demo"] = text
        print(row["key"], row["changed"], row["role_swap"], flush=True)
    total = {field: sum(row[field] for row in trials) for field in
             ("changed", "role_swap", "words", "no_punctuation")}
    return dict(classes=intro, **data, total=total, trials=trials, negative=falses())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    opt = p.parse_args()
    result = run()
    dump(opt.out, result)
    print(result["total"], result["timing"], result["negative"])
