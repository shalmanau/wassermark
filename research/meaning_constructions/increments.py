"""Measure marginal sites when earlier proposals occupy some of the same words."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from research.meaning_permute.pilot import dump
from .review import labels, shape
from wassermark.meaning_editor import local_edit
from wassermark.meaning_permute import permutations
from wassermark.meaning_syntax import syntax_edits


def increments(pairs, pilot, grades):
    raw = pairs.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pilot["pairs_sha256"]:
        raise ValueError(f"Unexpected {pairs}")
    cells = defaultdict(list)
    rows = json.loads(raw)
    labels(rows, grades)
    for r in rows:
        if r["meaning"] and r["grammar"] and r["natural"]:
            cells[(r["doc"], r["sentence"])].append(r)
    earlier = {"strict": [], "strict_and_permutations": []}
    more = []
    bits = dict.fromkeys(earlier, 0.0)
    for (doc, i), added in cells.items():
        text = added[0]["original"]
        seen = {}
        more += added
        for key, writer in (("strict", syntax_edits), ("strict_and_permutations", permutations)):
            for edit in writer(text):
                e = local_edit(text, edit.text, 0, edit.kind, edit.cost)
                if e is not None:
                    seen[edit.text] = dict(doc=doc, sentence=i, start=e.start, end=e.end)
            if set(seen).intersection(r["edited"] for r in added):
                raise ValueError("An existing option was counted twice")
            earlier[key].extend(seen.values())
            bits[key] += math.log2((1+len(seen)+len(added))/(1+len(seen)))
    words = sum(d["words"] for d in pilot["docs"])
    results = dict(reviewed=shape(more), words=words)
    for key, previous in earlier.items():
        before = shape(previous)
        after = shape(previous+more)
        delta = after["positions"] - before["positions"]
        results[key] = dict(additional_positions=delta, positions_per_100=round(100*delta/words, 4),
                            additional_segments=after["segments"]-before["segments"],
                            additional_formal_bits=round(bits[key], 4))
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pairs", type=Path, help="directory with dev_pairs.json, old_pairs.json, etc.")
    cli.add_argument("output", type=Path)
    opt = cli.parse_args()
    directory = Path(__file__).parent
    report = {}
    for key in ("dev", "old", "transfer", "extra"):
        pilot = json.loads((directory / f"{key}.json").read_bytes())
        report[key] = increments(opt.pairs / f"{key}_pairs.json", pilot, directory / f"{key}_grades.json")
        print(key, report[key], flush=True)
    dump(opt.output, report)
