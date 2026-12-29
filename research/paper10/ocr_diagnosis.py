"""Exploratory post-hoc check: which OCR changes touched in-vocabulary evidence?"""
from collections import Counter
import json
from pathlib import Path

from . import audit, align


def roles(items):
    return [v for w in items if (v := align.term(w)) is not None]


def diagnosis(source, rows):
    changes = Counter()
    affected = []
    for a,b in zip(source,rows,strict=True):
        assert (a["i"],a["case"])==(b["i"],b["case"])
        x,y = audit.words(a["source"]),audit.words(b["ocr"])
        if roles(x)!=roles(y):
            affected.append((a["i"],a["case"]))
        # For these two OCR runs every change is a single word substitution.
        # Fail visibly under a different Tesseract build with split/join errors.
        edits = [(u,v) for u,v in zip(x,y,strict=True) if u!=v]
        if len(edits)!=audit.distance(x,y):
            raise ValueError(f"Different word alignment for task {a['i']}")
        changes.update(edits)
    return changes,affected


if __name__=="__main__":
    base=Path(__file__).parent
    original=json.loads((base/"order.json").read_bytes())
    for corpus in (original,json.loads((base/"degraded.json").read_bytes())["rows"]):
        print(diagnosis(original,corpus))
