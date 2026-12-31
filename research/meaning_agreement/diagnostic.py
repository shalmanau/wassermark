"""Diagnose grammar checks against frozen candidates. Unseen edits are not judged."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

from research.meaning_fluency.measure import records
from research.meaning_native.panels import lines, emit
from wassermark.meaning_native import prepare
from wassermark.meaning_text import Edit


def summary(root, prefix):
    def successful(path, mode):
        return {r['id'] for r in lines(root / path / 'metrics.jsonl') if r['trials'][mode]['ok']}

    old_dev = set().union(*(successful(f"precB{i}", "raw0") for i in range(3)))
    new_dev = set().union(*(successful(f"{prefix}{i}", "raw0") for i in range(3)))
    out = {"development": dict(before=len(old_dev), after=len(new_dev), lost=sorted(old_dev-new_dev),
                                gained=sorted(new_dev-old_dev))}
    for arm, older, mode in (("local", "precisionFinal", "raw0"), ("comparison", "ruFinal", "ru")):
        old, new = successful("precisionFinal", mode), successful(prefix+"3", mode)
        result = dict(before=len(old), after=len(new), lost=sorted(old-new), gained=sorted(new-old),
                      known=[0,0,0], excluded=[0,0,0], kept=[0,0,0], unseen=0, identical=0)
        for i, t, bank, flags in records(root/older, root/'precision.jsonl', root/'roundFour', arm):
            raw = json.loads((root/'precisionFinal'/(i+'.bank')).read_bytes())
            visible = {(e.start, e.end, e.text) for e in prepare(t, [
                Edit(**e) for es in raw.values() for e in es
            ])}
            selected = set()
            if i in new:
                chosen = json.loads((root/(prefix+"3")/f"{i}.{mode}.diff").read_bytes())
                selected = {(e['start'], e['end'], e['text']) for e in chosen}
                assert selected <= visible
            prior = {(e.start, e.end, e.text) for e in bank}
            result["unseen"] += len(selected - prior)
            result["identical"] += selected == prior
            for e, h in zip(bank, flags, strict=True):
                key = e.start, e.end, e.text
                result["known"][h] += 1
                result["excluded"][h] += key not in visible
                result["kept"][h] += key in selected
        out[mode] = result
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prefix")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    res = summary(a.root, a.prefix)
    emit(a.output, res)
    print(res)
