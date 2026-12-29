"""S64c. Exhaustive checks on the already observed S64b panels."""
from __future__ import annotations

import argparse
from collections import Counter
import itertools as it
from pathlib import Path
import time

from . import code as c
from . import order as o
from . import panel_trial as p
from . import tasks as t
from . import trial as u


def deletion(text, raw, b):
    words = tuple(t.TOKEN.finditer(text))
    counts = Counter()
    for x, y in it.combinations(words, 2):
        changed = text[:x.start()]+" "+text[x.end():y.start()]+" "+text[y.end():]
        plan = o.public(changed)
        assert plan.price <= c.PRICE and plan.read(b) == raw
        counts["edits"] += 1
        if plan.special is not None:
            counts["new"] += 1
            assert len(plan.choices) == 16 and plan.alignments == 1
    assert counts["new"] == 360
    return counts


def insertion(tapes, raw, b):
    roles = tuple(range(3))*c.N
    counts, classes = Counter(), Counter()
    for role in range(3):
        at = [roles[:i].count(role) for i in range(len(roles)+1)]
        seq = tapes[role]
        for i, j in it.combinations_with_replacement(range(len(roles)+1), 2):
            route = roles[:i]+(role,)+roles[i:j]+(role,)+roles[j:]
            lo, hi = at[i], at[j]
            for a, d in it.product(range(4), repeat=2):
                new = seq[:lo]+(a,)+seq[lo:hi]+(d,)+seq[hi:]
                proposed = tapes[:role]+(new,)+tapes[role+1:]
                plan = o.plan(route, proposed)
                assert plan.price <= c.PRICE and plan.read(b) == raw
                assert len(plan.choices) <= 4 and plan.ambiguous == 0
                counts["edits"] += 1
                counts["multiple_masks"] += int(plan.alignments > 1)
                counts["merged_paths"] += int(plan.alignments > plan.candidates)
                classes[len(plan.choices)] += 1
    assert counts["edits"] == 3*49*50//2*16
    return counts, classes


def all_edits():
    starts = time.process_time()
    data = []
    dropped, added, options = Counter(), Counter(), Counter()
    for key, idx, raw, b, style, lang, text in p.grid():
        if style != "panel":
            continue
        d = deletion(text, raw, b)
        dropped.update(d)
        row = dict(key=key, removals=d)
        # Both language versions have identical role/value streams.
        plan = o.public(text)
        assert plan.tapes == b.write(raw) and plan.price == c.PRICE
        assert tuple(x.role for x in p.panel.find(text)) == (0, 1, 2)*c.N
        if lang == "ru":
            i, choices = insertion(plan.tapes, raw, b)
            added.update(i)
            options.update(choices)
            row.update(insertions=i, n_choices=choices)
        print(key, d, round(time.process_time()-starts, 3), flush=True)
        data.append(row)
    return dict(removals=dropped, insertions=added, n_choices=options,
                cpu=round(time.process_time()-starts, 3), cases=data)


def read(text, b, raw):
    try:
        candidate = o.public(text)
        result = candidate.read(b)
    except c.Refusal:
        return "refusal"
    return "correct" if result == raw else "wrong"


def summary(folder):
    reports = {}
    answers = {k: (raw,b,lang) for k,_,raw,b,_,lang,_ in p.grid()}
    for manual in (False, True):
        inputs = list(p.read_inputs(folder, manual))
        rows = []
        for key, tr, _ in inputs:
            if "panel" not in key:
                continue
            raw, book, src = answers[key]
            statuses, costs, recovered = {}, {}, {}
            for step, text in u.variants(tr, "en" if src == "ru" else "ru"):
                plan = o.public(text)
                old = u.outcome(book, raw, plan.tapes)
                statuses[step] = read(text, book, raw)
                costs[step] = float(plan.price)
                assert plan.price <= c.PRICE
                if plan.special is None:
                    assert statuses[step] == old
                else:
                    assert old == "refusal"
                    recovered[step] = dict(status=statuses[step], lengths=list(map(len, plan.tapes)),
                                           masks=plan.alignments, choices=len(plan.choices),
                                           ambiguous=plan.ambiguous, over=plan.over)
            rows.append(dict(key=key, statuses=statuses, recovered=recovered, prices=costs,
                             joint=len(statuses)==3 and all(x=="correct" for x in statuses.values())))
        counts = dict(n=len(rows), joint=sum(x["joint"] for x in rows))
        for step in ("translation", "substitute", "cross_role"):
            counts[step] = Counter(x["statuses"].get(step, "no_target") for x in rows)
        reports["manual" if manual else "machine"] = dict(counts=counts, rows=rows)
    return reports


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("edits", "transfer"))
    cli.add_argument("output", type=Path)
    opt = cli.parse_args()
    if opt.step == "edits":
        result = all_edits()
        print(result["removals"], result["insertions"])
    else:
        result = summary(Path(__file__).parent/"replay_b")
        print(result["machine"]["counts"], result["manual"]["counts"])
    u.dump(opt.output, result)

