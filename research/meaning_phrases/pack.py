"""Prune training statistics to the frozen, context-independent approval rule."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

from wassermark.meaning_phrases import _broad, _similar, _verified
from .census import dump


def compact(data):
    headings = Counter()
    retained = []
    used = set()
    for edge in data["edges"]:
        suffix = "multi" if edge["multi"] else "single"
        if not _broad(edge):
            continue
        headings["broad_"+suffix] += 1
        if not _similar(edge):
            continue
        headings["similar_"+suffix] += 1
        if not _verified(edge):
            continue
        headings["verified_"+suffix] += 1
        retained.append(edge)
        used.update((edge["u"], edge["v"]))
    minimal = dict(data, edges=retained, forms={k: v for k,v in data["forms"].items() if k in used})
    headings["forms"] = len(used)
    return minimal, dict(sorted(headings.items()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "output", "summary"):
        cli.add_argument(key, type=Path)
    opt = cli.parse_args()
    source = opt.profile.read_bytes()
    result, summary = compact(json.loads(source))
    raw = (json.dumps(result, ensure_ascii=False, separators=(",", ":"))+"\n").encode()
    opt.output.write_bytes(raw)
    summary.update(source=hashlib.sha256(source).hexdigest(), sha256=hashlib.sha256(raw).hexdigest(),
                   bytes=len(raw))
    dump(opt.summary, summary)
    print(summary)
