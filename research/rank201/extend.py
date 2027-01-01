"""Refit the development-only learner on an additional corpus slice."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

from research.holdout198.cache import documents, fetch
from research.invariant194.pilot import data
from wassermark.meaning_native import safe_bank, prepare
from .fit import build, learn


def expanded(root, folder):
    corpus = list(data(root, "train", folder)) + list(data(root, "dev", folder))
    used = {str(r[0]) for r in corpus}
    for split in ("test", "monitor"):
        used.update(str(r[0]) for r in data(root, split, folder))
    assert len(used) == 158 + 80
    for i, did, n, text in documents(folder / "more.jsonl", 0, 640, [1000]):
        if did in used:
            continue
        raw, _ = fetch(folder / "cache" / str(n) / (did + ".json"), text)
        corpus.append((did, text, safe_bank(text, prepare(text, raw))))
        used.add(did)
    assert len(corpus) == 798
    return corpus


def train(root, folder):
    corpus = expanded(root, folder)
    parts = build(corpus, 96)
    print(
        "counts",
        len(corpus),
        len(parts[0]),
        sum(len(g) for g in parts[0].values()),
        parts[-1],
        flush=True,
    )
    records = {}
    for m, s in ((4, 4), (7, 10), (3, 3)):
        cutoffs = iter([0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.25, 0.30, 0.40])
        level = next(cutoffs)
        for g, rank, risk, rules in learn(parts, m, s, base=12):
            if risk >= level:
                tag = f"e-{m}-{s}-{round(100 * level)}"
                records[tag] = sorted(rules)
                print(tag, rank, round(risk, 4), len(rules), g, flush=True)
                level = next(cutoffs, 2)
                if level == 2:
                    break
    (folder / "presetse.json").write_text(json.dumps(records, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    train(**vars(p.parse_args()))
