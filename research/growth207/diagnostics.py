"""Development only. Measure stripped banks and emit deidentified counts."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median, mean

from wassermark.meaning_boundary import bound
from wassermark.meaning_native import _span_key
from wassermark.meaning_syntax import _load, parse_session
from wassermark.meaning_text import Edit

from . import grammar, order, pilot
from .novel import novel


def annotate(text, e):
    return (
        text[max(0, e.start - 42) : e.start]
        + "["
        + text[e.start : e.end]
        + " → "
        + e.text
        + "]"
        + text[e.end : e.end + 45]
    ).replace("\n", " ")


def diagnostic(folder, work):
    model = pilot.load(work / "model.json.gz")
    orders = pilot.load(work / "orders.json.gz")
    parser = _load("ru", (folder / "parser").resolve())
    summaries = []
    raw = []
    for doc, line in enumerate((work / "dev.jsonl").read_text().splitlines()):
        row = json.loads(line)
        text = row["text"]
        baseline = json.loads((work / "base" / f"{row['id']}.json").read_text())
        bank = [Edit(**v) for v in baseline["bank"]]
        cap = bound(text, bank)
        assert cap == baseline["capacity"]
        with parse_session():
            pools = {"raw": [], "slots": [], "orders": [], "strict": []}
            moves = []
            for off, s, matches, t in pilot.sources(text, folder, parser):
                w = tuple(z.word.lower() for z in t)
                for slot in pilot.candidates(t, model):
                    e = pilot.emit(text, off, matches, slot)
                    pools["raw"].append(e)
                    if grammar.filter_slot(t, w, slot, model):
                        pools["slots"].append(e)
                for move in order.proposals(t, matches, off, orders):
                    moves.append((move, t, matches, off))
            available = {
                _span_key(text, v) for v in novel(text, bank, (m.edit for m, *_ in moves))
            }
            for move, t, ms, off in moves:
                e = move.edit
                if _span_key(text, e) not in available:
                    continue
                if not order.matches(t, ms, off, move, parser):
                    continue
                pools["orders"].append(e)
                if min(move.coarse) >= 3:
                    pools["strict"].append(e)
                raw.append(dict(
                    kind=move.kind, anchor=move.operator, verb=t[move.v].lemma,
                    doc=doc, offset=off, role=t[move.v].rel,
                    start=move.start, stop=move.stop, root=move.v,
                    coarse=move.coarse, fine=move.fine,
                    sample=annotate(text, e), change=text[e.start:e.end] + " → " + e.text,
                ))
            pools["verified"] = list(grammar.edits(text, folder, model))
            pools["all"] = pools["verified"] + pools["orders"]
            stats = {}
            for name, options in pools.items():
                add = list(novel(text, bank, options))
                stats[name] = dict(count=len(add), delta=bound(text, bank + add) - cap)
            summaries.append(stats)
            print(doc, " ".join(
                f"{k}={v['count']}/{v['delta']:.2f}" for k, v in stats.items()
            ), flush=True)
    total = {}
    for key in summaries[0]:
        gains = [s[key]["delta"] for s in summaries]
        total[key] = dict(n=sum(s[key]["count"] for s in summaries), median=median(gains), mean=mean(gains))
    hist = Counter(r["kind"] for r in raw)
    print(total, hist)
    (work / "orders-review.json").write_text(json.dumps(raw, ensure_ascii=False))
    result = dict(total=total, articles=summaries, orders=hist)
    (work / "diagnostics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("work", type=Path)
    diagnostic(**vars(cli.parse_args()))
