"""Fourth development pilot. Compare adjunct rotations and dated passives."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median, mean

from wassermark.meaning_boundary import bound
from wassermark.meaning_syntax import _load, parse_session
from wassermark.meaning_text import Edit

from . import fourth, order, pilot
from .diagnostics import annotate
from .novel import novel


def diagnostic(folder, work):
    timing = pilot.load(work / "timing.json.gz")
    model = pilot.load(work / "model.json.gz")
    orders = pilot.load(work / "orders.json.gz")
    parser = _load("ru", (folder / "parser").resolve())
    summaries = []
    windows = []
    stages = Counter()
    for line in (work / "dev.jsonl").read_text().splitlines():
        row = json.loads(line)
        text = row["text"]
        base = json.loads((work / "base" / f"{row['id']}.json").read_text())
        bank = [Edit(**v) for v in base["bank"]]
        pools = {"historical": [], "rotations": [], "paired": []}
        with parse_session():
            for off, s, ms, t in pilot.sources(text, folder, parser):
                w = tuple(z.word.lower() for z in t)
                for slot in pilot.passive(t, w, model):
                    if reason := fourth.historical(t, w, slot, timing):
                        pools["historical"].append(pilot.emit(text, off, ms, slot))
                        stages[reason] += 1
                for move in fourth.rotations(t, ms, off, orders):
                    pools["rotations"].append(move.edit)
                    if order.matches(t, ms, off, move, parser):
                        pools["paired"].append(move.edit)
        stats = {}
        for name, candidates in pools.items():
            add = list(novel(text, bank, candidates))
            stats[name] = dict(
                proposed=len(candidates), count=len(add),
                delta=bound(text, bank + add) - base["capacity"],
            )
            if name != "rotations":
                windows.extend(annotate(text, e) for e in add)
        summaries.append(stats)
    total = {}
    for key in summaries[0]:
        gains = [s[key]["delta"] for s in summaries]
        total[key] = dict(
            proposed=sum(s[key]["proposed"] for s in summaries),
            n=sum(s[key]["count"] for s in summaries),
            median=median(gains), mean=mean(gains),
        )
    result = dict(total=total, historical_stages=stages, articles=summaries)
    print(total, stages)
    (work / "fourth_diagnostic.json").write_text(json.dumps(result, indent=2) + "\n")
    (work / "fourth-review.txt").write_text("\n".join(windows) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("work", type=Path)
    diagnostic(**vars(cli.parse_args()))
